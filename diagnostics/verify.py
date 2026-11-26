"""Unit-level reproductions: drive UNMODIFIED repo code with controlled inputs and compare with
what MuZero specifies. Each check prints PASS (bug reproduced / property confirmed) or FAIL.

usage: JAX_PLATFORMS=cpu python -m diagnostics.verify
"""
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from flax import nnx  # noqa: E402

import src  # noqa: E402,F401
from src.mcts.mcts import Mcts  # noqa: E402
from src.episode.episode import Episode  # noqa: E402
from src.abstractstatemanager.neuralnetwork.flax.atari import Representation, Dynamics, Prediction  # noqa: E402
from src.abstractstatemanager.neuralnetwork.flax.scaling import scale, transform, invert_scale, invert_transform  # noqa: E402

RESULTS = []


def check(name, cond, detail):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}\n        {detail}")


# ---------------------------------------------------------------------------------------------
# mock model: hidden state = (1, depth, last_action) encoded in an array; known rewards/values
A = 3
GAMMA = 0.9
R_TABLE = {0: 1.0, 1: 0.0, 2: 5.0}   # r(s, a) depends only on action
V_LEAF = 2.0                          # value of every non-root state


def mock_prediction(h):
    h = jnp.asarray(h)
    v = 0.0 if float(h.reshape(-1)[0]) == 0 else V_LEAF
    return jnp.full((1, A), 1.0 / A), jnp.array([v])


def mock_dynamics(h, a):
    h = jnp.asarray(h).reshape(-1)
    nh = jnp.array([[float(h[0]) + 1, float(a)]])
    return nh, jnp.array([R_TABLE[int(a)]])


def fresh_tree():
    m = Mcts(A, jax.random.PRNGKey(0))
    m.init_root(jnp.array([0.0, -1.0]))
    return m


def bug_q_excludes_own_reward():
    # one expansion of the root, then back up each child once exactly as RlManager.train does
    m = fresh_tree()
    m.expand(m.root, mock_dynamics, mock_prediction)
    for a in range(A):
        child = m.state_transition[(m.root.id, a)]
        rewards = m.rollout(child, 0 - 0, mock_dynamics, mock_prediction)  # max_search_depth=0, depth=0
        m.backprop(child, m.root, rewards, GAMMA)
    got = np.array([float(m.q_value[(m.root.id, a)]) for a in range(A)])
    want = np.array([R_TABLE[a] + GAMMA * V_LEAF for a in range(A)])
    check("Q(root,a) omits r(root,a)  [mcts.py:131-147]",
          np.allclose(got, V_LEAF) and not np.allclose(got, want),
          f"repo Q(root,·)={got}  MuZero Q=r+γv={want}  -> the immediate reward of an edge never enters its own Q")

    # two-level: expand child 0, back up its child 2 -> Q(root,0) should be r0 + γ r2 + γ² v
    m = fresh_tree()
    m.expand(m.root, mock_dynamics, mock_prediction)
    c0 = m.state_transition[(m.root.id, 0)]
    m.expand(c0, mock_dynamics, mock_prediction)
    g = m.state_transition[(c0.id, 2)]
    m.backprop(g, m.root, m.rollout(g, -1, mock_dynamics, mock_prediction), GAMMA)
    got2 = float(m.q_value[(m.root.id, 0)])
    want2 = R_TABLE[0] + GAMMA * R_TABLE[2] + GAMMA ** 2 * V_LEAF
    shifted = R_TABLE[2] + GAMMA * V_LEAF
    check("rewards are shifted one edge up the path",
          np.isclose(got2, shifted),
          f"repo Q(root,0)={got2:.3f} == r(c0,2)+γv={shifted:.3f};  MuZero wants r(root,0)+γr(c0,2)+γ²v={want2:.3f}")


def bug_rng_never_split():
    m = fresh_tree()
    m.expand(m.root, mock_dynamics, mock_prediction)
    picks = {m.get_random_child(m.root).id for _ in range(200)}
    check("get_random_child returns the same child every call  [mcts.py:110-112]",
          len(picks) == 1, f"200 calls -> distinct children: {len(picks)}")

    noises = []
    for _ in range(3):
        t = fresh_tree()
        t.expand(t.root, mock_dynamics, mock_prediction)
        before = np.array([float(t.proba[(t.root.id, a)]) for a in range(A)])
        t.add_root_dirichlet_noise(0.3, 0.25)
        after = np.array([float(t.proba[(t.root.id, a)]) for a in range(A)])
        noises.append((after - 0.75 * before) / 0.25)
    check("Dirichlet noise identical in every tree  [mcts.py:184-188]",
          all(np.allclose(noises[0], n) for n in noises), f"noise vectors: {np.round(noises, 4).tolist()}")

    key = jax.random.PRNGKey(0)  # RlManager.rngkey, reused at rlmanager.py:90 for every action
    u = float(1 - jax.random.uniform(key, ()))
    acts = [int(jax.random.choice(key, A, p=jnp.array(p))) for p in ([1/3]*3, [0.4, 0.3, 0.3], [0.1, 0.5, 0.4])]
    rng = np.random.default_rng(0)
    ps = rng.dirichlet(np.ones(A), size=300)
    det = [int(jax.random.choice(key, A, p=jnp.array(p))) == int(np.searchsorted(np.cumsum(p), u * 1.0, side="right"))
           for p in ps]
    check("action 'sampling' is a deterministic threshold of the policy  [rlmanager.py:90]",
          all(det) and acts[0] == acts[0],
          f"same uniform u≈{u:.4f} every step; action = first a with cumsum(π)>u in {np.mean(det)*100:.0f}% of 300 random π; "
          f"uniform π always -> action {acts[0]}")


def bug_minmax_leak():
    m = fresh_tree()
    m.expand(m.root, mock_dynamics, mock_prediction)
    for q in (-60.0, 14.0):
        m.update_min_max_q_value(q)
    m.init_root(jnp.array([0.0, -1.0]))  # new tree (next env step)
    stale = (float(m.min_q_value), float(m.max_q_value))
    qs = np.array([0.0, 0.5, 1.0])
    normed = np.array([float(m.normalize_q_value(q)) for q in qs])
    check("min/max Q bounds survive init_root  [mcts.py:35-56]",
          stale == (-60.0, 14.0),
          f"after init_root bounds still {stale}; Q∈{qs.tolist()} normalised to {normed.round(4).tolist()} (spread {np.ptp(normed):.4f} instead of 1)")


def bug_repr_postprocess_axes():
    rngs = nnx.Rngs(0)
    r = Representation(0, 1, A, rngs=rngs)
    frame = np.zeros((96, 96, 1), np.float32)
    frame[0:16, 32:48] = 1.0
    x = r.preprocess([frame], [None])           # acting & training path: unbatched (96,96,2)
    y = r(x)                                     # (6,6,C) – flax adds/removes the batch dim
    post = np.asarray(r.postprocess(y))
    post_b = np.asarray(r.postprocess(y[None]))[0]   # what dynamics.postprocess does for batched states
    span_hw = post.max(axis=(0, 1)) - post.min(axis=(0, 1))
    span_wc = post.max(axis=(1, 2)) - post.min(axis=(1, 2))
    check("Representation.postprocess normalises over (W,C) for unbatched input  [representation.py:74-78]",
          x.shape == (96, 96, 2) and y.shape == (6, 6, 2 * 2) and np.allclose(span_wc, 1, atol=1e-4)
          and not np.allclose(post, post_b, atol=1e-3),
          f"input {x.shape} -> {y.shape}; per-row (W,C) range={span_wc.round(3).tolist()}, per-channel (H,W) range={span_hw.round(3).tolist()}; "
          f"max |unbatched - batched normalisation| = {np.abs(post - post_b).max():.3f}")


def bug_value_target_is_search_value():
    e = Episode()
    for t in range(10):
        e.append(t, 0, jnp.ones(A) / A, 100.0 + t, 1.0)   # search value 100+t, real reward 1
    np.random.seed(0)
    *_, values, rewards = e.sample_training_data(0, 3, prioritized=False)
    check("value targets are the stored MCTS root values, rewards never enter them  [episode.py:59-61, rlmanager.py:104]",
          all(v >= 100 for v in values), f"targets={values} while every real reward = {rewards}")


def bug_last_steps_never_sampled():
    e = Episode()
    for t in range(12):
        e.append(t, 0, jnp.ones(A) / A, 0.0, 0.0)
    np.random.seed(0)
    starts = set()
    for _ in range(2000):
        sh, *_ = e.sample_training_data(0, 3, prioritized=False)
        starts.add(sh[-1])
    check("last roll_ahead positions are never a training start  [episode.py:49]",
          max(starts) == 12 - 3 - 1, f"L=12, roll_ahead=3 -> sampled start indices {sorted(starts)}")
    e2 = Episode()
    for t in range(3):
        e2.append(t, 0, jnp.ones(A) / A, 0.0, 0.0)
    try:
        e2.sample_training_data(0, 3, prioritized=False)
        crashed = False
    except ValueError:
        crashed = True
    check("episode of length == roll_ahead crashes sampling", crashed, "np.random.choice(0) -> ValueError")


def bug_unvisited_q_normalised():
    m = fresh_tree()
    m.expand(m.root, mock_dynamics, mock_prediction)
    # one visited edge with Q=30, tree bounds [25, 35] (typical late-training scale, cf. B-all-s1)
    m.visit_count[(m.root.id, 0)] = 1; m.q_value[(m.root.id, 0)] = 30.0
    m.min_q_value, m.max_q_value = 25.0, 35.0
    scores = [float(m.normalize_q_value(m.q_value[(m.root.id, a)])) for a in range(A)]
    picks = [m._tree_policy(m.root) for _ in range(1)]
    m.visit_count[(m.root.id, 0)] = 50   # even after 50 visits of a=0 the others are not tried
    pick50 = m._tree_policy(m.root)
    check("unvisited edges score normalise(0.0) -> exploration depends on the sign/scale of Q  [mcts.py:66-67,91,194-197]",
          scores[1] < -2 and picks[0] == 0 and pick50 == 0,
          f"normalised value term per action {np.round(scores, 2).tolist()} (MuZero: 0 for unvisited); "
          f"selected a={picks[0]} after 1 visit and a={pick50} after 50 visits of a=0")


def puct_is_fixed():
    m = fresh_tree()
    m.expand(m.root, mock_dynamics, mock_prediction)
    for a, (n, q) in enumerate([(3, 0.0), (1, 0.0), (0, 0.0)]):
        m.visit_count[(m.root.id, a)] = n
        m.q_value[(m.root.id, a)] = q
    m.proba[(m.root.id, 0)], m.proba[(m.root.id, 1)], m.proba[(m.root.id, 2)] = 0.2, 0.3, 0.5
    N = 4
    ref = [p * np.sqrt(N) / (1 + n) * (1.25 + np.log((N + 19652 + 1) / 19652)) for p, n in [(0.2, 3), (0.3, 1), (0.5, 0)]]
    check("pUCT formula matches the paper (fixed in 97310f1)  [mcts.py:91-93]",
          m._tree_policy(m.root) == int(np.argmax(ref)), f"reference scores {np.round(ref, 4).tolist()} -> argmax {int(np.argmax(ref))}")


def loss_scale_and_init_magnitude():
    # value/reward CE is averaged over 601 bins: loss = CE/601
    t = transform(scale(1.0))
    p = jnp.full(601, 1 / 601)
    ce = float(-jnp.sum(t * jnp.log(p + 1e-8)))
    repo = float(-jnp.mean(t * jnp.log(p + 1e-8)))
    # initial prediction magnitudes of an untrained Prediction / Dynamics head
    rngs = nnx.Rngs(0)
    r = Representation(0, 1, A, rngs=rngs)
    d, pr = Dynamics(r, rngs=rngs), Prediction(r, rngs=rngs)
    vals, rews = [], []
    for s in range(20):
        h = jax.random.uniform(jax.random.PRNGKey(s), (1, 6, 6, 4))
        vals.append(float(pr.postprocess(pr(h))[1][0]))
        rews.append(float(d.postprocess(d(d.preprocess(h, s % A)))[1][0]))
    check("value/reward CE averaged over 601 support bins  [neuralnetworkmanager.py:41-43]",
          np.isclose(repo * 601, ce, rtol=1e-4), f"true CE={ce:.3f}, repo loss={repo:.5f} (=CE/601); policy CE is /|A|={A}")
    check("untrained heads output rewards/values of magnitude ≫ env rewards  [scaling.py + prediction/dynamics heads]",
          np.mean(np.abs(rews)) > 5, f"mean|r̂|={np.mean(np.abs(rews)):.1f}, mean|v̂|={np.mean(np.abs(vals)):.1f}, "
          f"ranges r̂∈[{min(rews):.1f},{max(rews):.1f}] v̂∈[{min(vals):.1f},{max(vals):.1f}] (true rewards are in [-1,1])")


if __name__ == "__main__":
    for f in (bug_q_excludes_own_reward, bug_rng_never_split, bug_minmax_leak, bug_repr_postprocess_axes,
              bug_value_target_is_search_value, bug_last_steps_never_sampled, bug_unvisited_q_normalised, puct_is_fixed,
              loss_scale_and_init_magnitude):
        f()
    print(f"\n{sum(ok for _, ok in RESULTS)}/{len(RESULTS)} reproduced/confirmed")
    sys.exit(0 if all(ok for _, ok in RESULTS) else 1)
