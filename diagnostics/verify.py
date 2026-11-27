"""Regression tests for the fixed MuZero in src/.

Every check drives repo code with controlled inputs and asserts the behaviour MuZero specifies.
Each one guards a bug that was found and fixed (see REPORT.md).

usage: JAX_PLATFORMS=cpu python -m diagnostics.verify [--quick]
  --quick  skips the integration check (a short training run through the Program path, ~40 s)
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
import optax  # noqa: E402
from flax import nnx  # noqa: E402

import src  # noqa: E402,F401
from src.mcts.mcts import Mcts  # noqa: E402
from src.episode.episode import Episode  # noqa: E402
from src.rlmanager import RlManager  # noqa: E402
from src.config import NNManagerConfig  # noqa: E402
from src.abstractstatemanager.neuralnetwork import neuralnetworkmanager as nm  # noqa: E402
from src.abstractstatemanager.neuralnetwork.flax.atari import Representation, Dynamics, Prediction  # noqa: E402
from src.abstractstatemanager.neuralnetwork.flax.scaling import scale, transform  # noqa: E402

RESULTS = []


def check(name, cond, detail):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}\n        {detail}")


# ---------------------------------------------------------------------------------------------
# mock model: known rewards r(a) and leaf value v; uniform prior
A = 3
GAMMA = 0.9
R_TABLE = [1.0, 0.0, 5.0]
V_LEAF = 2.0


def mock_prediction(h):
    return jnp.full((1, A), 1.0 / A), jnp.array([V_LEAF])


def mock_dynamics(h, a):
    return jnp.zeros((1, 2)), jnp.array([R_TABLE[int(a)]])


def fresh_tree():
    m = Mcts(A)
    m.init_root(jnp.zeros(2))
    m.expand(m.root, mock_dynamics, mock_prediction)
    return m


def q_root(m):
    return np.array([float(m.q_value[(m.root.id, a)]) for a in range(A)])


# ---------------------------------------------------------------------------------------------
def test_backup_includes_edge_reward():
    m = fresh_tree()
    for a in range(A):
        child = m.state_transition[(0, a)]
        m.backprop(child, deque([m.expand(child, mock_dynamics, mock_prediction)]), GAMMA)
    q1 = q_root(m)
    want1 = np.array([r + GAMMA * V_LEAF for r in R_TABLE])
    c0 = m.state_transition[(0, 0)]
    g2 = m.state_transition[(c0.id, 2)]
    m.backprop(g2, deque([m.expand(g2, mock_dynamics, mock_prediction)]), GAMMA)
    q2 = float(m.q_value[(0, 0)])
    want2 = (want1[0] + (R_TABLE[0] + GAMMA * R_TABLE[2] + GAMMA ** 2 * V_LEAF)) / 2
    m3 = fresh_tree()
    c2 = m3.state_transition[(0, 2)]
    m3.expand(c2, mock_dynamics, mock_prediction)
    m3.backprop(c2, deque([3.0, V_LEAF]), GAMMA)  # one rollout step with reward 3
    q3, want3 = float(m3.q_value[(0, 2)]), R_TABLE[2] + GAMMA * 3.0 + GAMMA ** 2 * V_LEAF
    check("backup: Q(s,a) = r(s,a) + γ·(value below)   [mcts.py backprop]",
          np.allclose(q1, want1) and np.isclose(q2, want2) and np.isclose(q3, want3),
          f"1 level {q1.round(3).tolist()} (want {want1.round(3).tolist()}); 2 levels Q(root,0)={q2:.3f} (want {want2:.3f}); "
          f"with a rollout step {q3:.3f} (want {want3:.3f})")


def test_fresh_minmax_per_tree():
    m = fresh_tree()
    m.update_min_max_q_value(-60.0)
    m.update_min_max_q_value(14.0)
    m.init_root(jnp.zeros(2))
    check("min/max Q bounds reset with every tree   [mcts.py init_root]",
          m.min_q_value == np.inf and m.max_q_value == -np.inf, f"after init_root: [{m.min_q_value}, {m.max_q_value}]")


def test_untried_actions_score_zero():
    m = fresh_tree()
    m.q_value[(0, 0)] = 30.0
    m.min_q_value, m.max_q_value = 25.0, 35.0
    picks = []
    for N in range(1, 6):
        m.visit_count[(0, 0)] = N
        picks.append(m._tree_policy(m.root))
    check("untried actions get value term 0 (not normalize(0.0))   [mcts.py _tree_policy]",
          any(p != 0 for p in picks),
          f"Q bounds [25,35], only a=0 visited N times: selections for N=1..5 = {picks} (an untried action gets chosen)")


def test_puct_formula():
    m = fresh_tree()
    for a, n in enumerate([3, 1, 0]):
        m.visit_count[(0, a)] = n
    for a, p in enumerate([0.2, 0.3, 0.5]):
        m.proba[(0, a)] = p
    N = 4
    ref = [p * np.sqrt(N) / (1 + n) * (1.25 + np.log((N + 19652 + 1) / 19652)) for p, n in [(0.2, 3), (0.3, 1), (0.5, 0)]]
    check("pUCT exploration term matches the paper", m._tree_policy(m.root) == int(np.argmax(ref)),
          f"reference scores {np.round(ref, 4).tolist()}")


def test_search_visits_selected_edges():
    m = fresh_tree()  # uniform prior, no noise: an untried edge (value term 0) is tried once P·√N·1.25 > 1
    n = 30
    for _ in range(n):
        leaf, depth = m.search_leaf()
        v = m.expand(leaf, mock_dynamics, mock_prediction)
        m.backprop(leaf, deque([v]), GAMMA)
    visits = [m.visit_count[(0, a)] for a in range(A)]
    check("every simulation adds exactly one root visit along the pUCT path; the best action dominates",
          sum(visits) == n and int(np.argmax(visits)) == 2, f"root visits after {n} simulations: {visits} (r = {R_TABLE})")


def test_noise_and_sampling_keys():
    noises = []
    for k in range(3):
        m = fresh_tree()
        before = np.array([m.proba[(0, a)] for a in range(A)], dtype=float)
        m.add_root_dirichlet_noise(0.3, 0.25, jax.random.key(k))
        after = np.array([float(m.proba[(0, a)]) for a in range(A)])
        noises.append((after - 0.75 * before) / 0.25)
    distinct = len({tuple(np.round(n, 6)) for n in noises})
    acts = [RlManager.select_action([1 / 3] * 3, 1.0, u) for u in np.random.default_rng(0).uniform(size=60)]
    check("different keys -> different Dirichlet noise; actions sampled ∝ visits",
          distinct == 3 and len(set(acts)) == A,
          f"{distinct}/3 distinct noise vectors; actions over 60 keys: {np.bincount(acts, minlength=A).tolist()}")
    greedy = RlManager.select_action([0.2, 0.5, 0.3], 0, 0.99)
    check("temperature 0 picks the most visited action; temperature schedule lookup",
          greedy == 1 and RlManager.temperature_at([[0.5, 1.0], [1.0, 0.25]], 0.7) == 0.25
          and RlManager.temperature_at(None, 0.3) == 1.0, f"argmax -> {greedy}")


def test_representation_normalisation():
    rngs = nnx.Rngs(0)
    r = Representation(0, 1, A, rngs=rngs)
    frame = np.zeros((96, 96, 1), np.float32)
    frame[0:16, 32:48] = 1.0
    y = r(r.preprocess([frame], [None]))
    post, post_b = np.asarray(r.postprocess(y)), np.asarray(r.postprocess(y[None]))[0]
    span = post.max(axis=(0, 1)) - post.min(axis=(0, 1))
    check("representation output normalised per channel over (H,W); batched == unbatched   [representation.py postprocess]",
          np.allclose(span, 1, atol=1e-4) and np.allclose(post, post_b), f"per-channel ranges {span.round(4).tolist()}")


def test_value_targets_and_padding():
    e = Episode()
    R = [1., 0., 2., 0., 3., 0.]
    V = [10., 20., 30., 40., 50., 60.]
    for t in range(6):
        e.append(np.full((2, 2), t), t % 3, jnp.array([.2, .3, .5]), jnp.float32(V[t]), R[t])
    g, n = 0.5, 2
    hand = [8.5, 11.0, 14.5, 16.5, 3.0, 0.0]
    got = [e._n_step_return(t, n, g) for t in range(6)]
    check("n-step value targets z = Σγ^i r + γ^n v (0 past the end)   [episode.py _n_step_return]",
          np.allclose(got, hand), f"{got} vs hand {hand}")
    orig = np.random.choice
    np.random.choice = lambda k, p=None: 5
    try:
        _, _, fa, pol, val, rew = e.sample_training_data(0, 3, n, g, prioritized=False)
    finally:
        np.random.choice = orig
    padded_ok = val == [0.0, 0.0, 0.0] and rew == [0.0, 0.0, 0.0] and float(np.sum(pol[1])) == 0 and float(np.sum(pol[2])) == 0
    np.random.seed(0)
    starts = {int(e.sample_training_data(0, 3, n, g, prioritized=False)[0][-1][0, 0]) for _ in range(500)}
    e1 = Episode()
    e1.append(np.zeros((2, 2)), 0, jnp.array([1., 0, 0]), jnp.float32(0), 0.0)
    short_ok = len(e1.sample_training_data(0, 5, n, g, prioritized=False)[2]) == 5
    check("every state can start a sample; steps past the end are absorbing (v=r=0, no policy loss)   [episode.py]",
          padded_ok and starts == set(range(6)) and short_ok,
          f"start=5: values {val}, rewards {rew}; sampled starts {sorted(starts)}; 1-step episode with roll_ahead 5 ok={short_ok}")


def _fresh_container():
    rngs = nnx.Rngs(0)
    r = Representation(0, 1, A, rngs=rngs)
    c = nm._ModelContainer(r, Dynamics(r, rngs=rngs), Prediction(r, rngs=rngs))
    return c, nnx.Optimizer(c, optax.adamw(3e-4, weight_decay=1e-4), wrt=nnx.Param)


def test_loss_and_heads():
    K = 3
    rng = np.random.default_rng(0)
    fr = rng.uniform(size=(96, 96, 1)).astype(np.float32)
    sample = ([fr], [None], [2, 0, 1], [np.array([.6, .2, .2], np.float32)] * K, [1.5, 0.7, 0.3], [1.0, 0.0, 0.0])

    c, _ = _fresh_container()
    c.train()
    s = c.r.postprocess(c.r(c.r.preprocess([fr], [None])))
    P = V = Rr = 0.0
    for k in range(K):
        s = c.p.preprocess(s)
        pol, vp = c.p(s)
        P += -jnp.sum(sample[3][k] * jnp.log(nnx.softmax(pol)[0] + 1e-8)) / K
        V += -jnp.sum(transform(scale(sample[4][k])) * jnp.log(vp[0] + 1e-8)) / K
        if k < K - 1:
            s, rp = c.d(c.d.preprocess(s, sample[2][k]))
            s, _ = c.d.postprocess((s, rp))
            Rr += -jnp.sum(transform(scale(sample[5][k])) * jnp.log(rp[0] + 1e-8)) / K

    def metrics(batch):
        c2, o2 = _fresh_container()
        mgr = nm.NeuralNetworkManager(c2.r, c2.d, c2.p, o2, c2)
        return {k: float(v) for k, v in mgr.train_step(*[list(z) for z in zip(*batch)], K, False).items()}
    m1, m4 = metrics([sample]), metrics([sample] * 4)
    same4 = all(abs(m4[k] - m1[k]) < 1e-4 for k in m1)
    ok = (np.isclose(m1["loss/policy"], float(P), rtol=1e-4) and np.isclose(m1["loss/value"], float(V), rtol=1e-4)
          and np.isclose(m1["loss/reward"], float(Rr), rtol=1e-4) and same4)
    check("loss = batch mean of summed cross-entropies   [neuralnetworkmanager.py _train_step]", ok,
          f"policy {m1['loss/policy']:.4f} vs {float(P):.4f}, value {m1['loss/value']:.4f} vs {float(V):.4f}, "
          f"reward {m1['loss/reward']:.4f} vs {float(Rr):.4f}; batch of 4 copies identical: {same4}")

    c, _ = _fresh_container()
    vals, rews = [], []
    for i in range(16):
        h = jax.random.uniform(jax.random.key(i), (1, 6, 6, 4))
        vals.append(float(c.p.postprocess(c.p(h))[1][0]))
        rews.append(float(c.d.postprocess(c.d(c.d.preprocess(h, i % A)))[1][0]))
    check("untrained value/reward heads predict ~0   [zero-initialised final layers]",
          max(map(abs, vals + rews)) < 1e-3, f"max |v̂| {max(map(abs, vals)):.1e}, max |r̂| {max(map(abs, rews)):.1e}")


def test_batchnorm_modes():
    mgr = nm.NeuralNetworkManager.from_config(NNManagerConfig(look_back=0, bn_momentum=0.9), A, True, "atari")
    bns = lambda c: [m for _, m in nnx.iter_graph(c) if isinstance(m, nnx.BatchNorm)]
    modes = lambda c: sorted({m.use_running_average for m in bns(c)})
    seen = []
    orig = nm._train_step

    def spy(c, *a, **k):
        seen.append(modes(c))
        return orig(c, *a, **k)
    nm._train_step = spy
    try:
        fr = np.zeros((96, 96, 1), np.float32)
        before = modes(mgr._container)
        mgr.train_step([[fr], [fr]], [[None], [None]], [[0, 1], [1, 2]], [[np.ones(A) / A] * 2] * 2,
                       [[0., 0.]] * 2, [[0., 0.]] * 2, 2, False)
    finally:
        nm._train_step = orig
    after = modes(mgr._container)
    moms = sorted({m.momentum for m in bns(mgr._container)})
    r = mgr.representation
    xs = jnp.stack([r.preprocess([np.full((96, 96, 1), i / 4, np.float32)], [None]) for i in range(4)])
    alone, inbatch = np.asarray(r(xs[:1])), np.asarray(r(xs))[:1]
    indep = np.allclose(alone, inbatch, atol=1e-5)
    check("BatchNorm: running averages for acting/search, batch statistics inside train_step; momentum from config",
          before == [True] and seen == [[False]] and after == [True] and moms == [0.9] and indep,
          f"use_running_average before/inside/after = {before}/{seen}/{after}, momentum {moms}, eval output batch-independent: {indep}")


def _asm_with_random_heads(look_back=0, seed=1):
    from src.abstractstatemanager.abstractstatemanager import AbstractStateManager
    asm = AbstractStateManager("atari", A, True, NNManagerConfig(look_back=look_back, rng_seed=seed))
    nn_ = asm.nnmanager
    for i, lin in enumerate((nn_.prediction.fc2, nn_.dynamics.fc1)):  # non-zero value/reward heads -> non-trivial Q
        lin.kernel.value = jax.random.normal(jax.random.key(10 + i), lin.kernel.value.shape) * 0.5
    nn_.version += 1
    return asm


def test_compiled_inference():
    asm = _asm_with_random_heads(look_back=2)
    nn_ = asm.nnmanager
    r, d, p = nn_.representation, nn_.dynamics, nn_.prediction
    rng = np.random.default_rng(0)
    hists = [[rng.uniform(size=(96, 96, 1)).astype(np.float32) if rng.uniform() > .3 else None for _ in range(3)] for _ in range(5)]
    acts = [[None if rng.uniform() > .5 else int(rng.integers(A)) for _ in range(3)] for _ in range(5)]
    same_pre = np.array_equal(np.stack([np.asarray(r._preprocess_one(h, a)) for h, a in zip(hists, acts)]), r.preprocess_batch(hists, acts))
    x = r.preprocess_batch(hists, acts)
    h_e = np.asarray(r.postprocess(r(x)))
    pol_e, v_e = p.postprocess(p(p.preprocess(h_e)))
    h_c, pol_c, v_c = asm.initial_inference(hists, acts)
    a = np.array([0, 2, 1, 1, 0])
    s_e, r_e = d.postprocess(d(d.preprocess(jnp.asarray(h_c), jnp.asarray(a))))
    pol2_e, v2_e = p.postprocess(p(p.preprocess(s_e)))
    s_c, r_c, pol2_c, v2_c = asm.recurrent_inference(h_c, a)
    rel = lambda x, y: float(np.max(np.abs(np.asarray(x) - np.asarray(y))) / max(1.0, float(np.max(np.abs(np.asarray(x))))))
    errs = [rel(h_e, h_c), rel(pol_e, pol_c), rel(v_e, v_c), rel(s_e, s_c), rel(r_e, r_c), rel(pol2_e, pol2_c), rel(v2_e, v2_c)]
    check("compiled batched inference == eager modules; vectorised preprocessing == _preprocess_one",
          same_pre and max(errs) < 1e-4, f"differences relative to max(1,|x|) [hidden, policy, value, next hidden, reward, policy', value'] = {[f'{e:.0e}' for e in errs]}; "
          f"value range {v_c.min():.1f}..{v_c.max():.1f}")


def test_batched_search_parity():
    """search_batch (lazy, batched) vs the frozen eager reference Mcts, tree by tree, same roots and noise."""
    from diagnostics.reference_mcts import Mcts as RefMcts
    asm = _asm_with_random_heads()
    rl = RlManager(None, asm)
    rng = np.random.default_rng(0)
    B, n_sims = 8, 25
    hists = [([rng.uniform(size=(96, 96, 1)).astype(np.float32)], [None]) for _ in range(B)]
    key = jax.random.key(3)
    trees = [Mcts(A) for _ in range(B)]
    out = rl.search_batch(trees, hists, n_sims, 0, 0.97, key, add_noise=True)
    noise = np.asarray(jax.random.dirichlet(jax.random.split(key)[0], jnp.full(A, 0.3), shape=(B,)))
    same, details = 0, []
    for i in range(B):
        ref = RefMcts(A)
        ref.init_root(asm.do_representation(*hists[i]))
        ref.expand(ref.root, asm.do_dynamics, asm.do_prediction)
        for a in range(A):
            ref.proba[(0, a)] = 0.75 * ref.proba[(0, a)] + 0.25 * float(noise[i][a])
        for _ in range(n_sims):
            leaf, depth = ref.search_leaf()
            v = ref.expand(leaf, asm.do_dynamics, asm.do_prediction)
            ref.backprop(leaf, deque([v]), 0.97)
        v_ref = [ref.visit_count[(0, a)] for a in range(A)]
        q_ref = np.array([float(ref.q_value[(0, a)]) for a in range(A)])
        v_new = [trees[i].visit_count[(0, a)] for a in range(A)]
        q_new = np.array([trees[i].q_value[(0, a)] for a in range(A)])
        ok = v_ref == v_new and np.allclose(q_ref, q_new, rtol=1e-3, atol=1e-3)
        same += ok
        details.append(f"{v_new}" + ("" if ok else f"≠{v_ref}"))
    qspread = float(np.ptp([trees[i].q_value[(0, a)] for i in range(B) for a in range(A)]))
    check("batched lazy search == eager reference search (per tree: root visits and Q)",
          same == B, f"{same}/{B} trees identical after {n_sims} simulations; visits {details}; Q spread {qspread:.2f}")


def test_compiled_gradients_finite():
    """A wider Atari network (look_back=7: 16/32 channels) on Catch frames: before spatial_min_max, the first jitted
    update turned every parameter into NaN (jnp.max/min gradient = g·[x==max]/count, count=0 after XLA re-fusion)."""
    from src.abstractstatemanager.abstractstatemanager import AbstractStateManager
    from diagnostics.inspect_catch import frame
    lb, B = 7, 64
    asm = AbstractStateManager("atari", A, True, NNManagerConfig(look_back=lb, rng_seed=0))
    nn_ = asm.nnmanager
    rng = np.random.default_rng(0)
    sh, fa = [], []
    for _ in range(B):
        sh.append([None] * lb + [frame(int(rng.integers(6)), int(rng.integers(5)), int(rng.integers(6)))])
        fa.append([int(rng.integers(A)), 0])
    m = nn_.train_step(sh, [[None] * (lb + 1)] * B, fa, [[np.ones(A) / A] * 2] * B, [[0.0, 0.0]] * B,
                       [[float(rng.choice([-1, 0, 1])), 0.0]] * B, 2, False)
    leaves = jax.tree.leaves(nnx.state(nnx.List([nn_.representation, nn_.dynamics, nn_.prediction])))
    n_bad = sum(not np.isfinite(np.asarray(l)).all() for l in leaves)
    check("compiled training step keeps all parameters finite (hidden-state min/max gradient)   [scaling.spatial_min_max]",
          n_bad == 0 and all(np.isfinite(float(v)) for v in m.values()), f"non-finite parameter tensors after one update: {n_bad}/{len(leaves)}")


def test_scanned_updates_equal_sequential():
    """NeuralNetworkManager.train_steps (M updates in one lax.scan call) == M train_step calls on the same batches.

    Compared with plain SGD: with Adam, any parameter whose true gradient is ~0 (e.g. conv biases cancelled by the
    following BatchNorm) gets float noise of order 1e-9 normalised into a step of order lr, in either run."""
    from src.abstractstatemanager.abstractstatemanager import AbstractStateManager
    rng = np.random.default_rng(0)
    K, B, M = 3, 8, 3
    batches = []
    for _ in range(M):
        sh = [[rng.uniform(size=(10, 10, 4)).round().astype(np.float32)] for _ in range(B)]
        batches.append((sh, [[None]] * B, [[int(a) for a in rng.integers(3, size=K)] for _ in range(B)],
                        [[np.array([.5, .3, .2], np.float32)] * K] * B, [[float(v) for v in rng.uniform(-1, 3, K)] for _ in range(B)],
                        [[float(r) for r in rng.integers(0, 2, K)] for _ in range(B)]))
    probe = [[rng.uniform(size=(10, 10, 4)).round().astype(np.float32)] for _ in range(16)]
    out = []
    for mode in ("sequential", "scan"):
        asm = AbstractStateManager("minatar", 3, True, NNManagerConfig(look_back=0, rng_seed=0, channels=16, blocks=1))
        nn_ = asm.nnmanager
        nn_.optimizer = nnx.Optimizer(nn_._container, optax.sgd(1e-2), wrt=nnx.Param)  # SGD: no amplification of float noise
        if mode == "sequential":
            m = [{k: float(v) for k, v in nn_.train_step(*b, K, False).items()} for b in batches]
        else:
            m = nn_.train_steps(batches, K)
        flat = {jax.tree_util.keystr(p): np.asarray(v) for p, v in
                jax.tree_util.tree_flatten_with_path(nnx.state(nnx.List([nn_.representation, nn_.dynamics, nn_.prediction])))[0]}
        h, pol, v = asm.initial_inference(probe, [[None]] * 16)
        _, r, pol2, v2 = asm.recurrent_inference(h, np.arange(16) % 3)
        out.append((m, flat, (pol, v, r, pol2, v2)))
    (m1, f1, o1), (m2, f2, o2) = out
    ranked = sorted(((float(np.abs(f1[k] - f2[k]).max()), k) for k in f1), reverse=True)
    dp = ranked[0][0]
    dl = max(abs(a[k] - b[k]) for a, b in zip(m1, m2) for k in a)
    do = max(float(np.abs(a - b).max()) for a, b in zip(o1, o2))
    check("M updates in one scanned call == M sequential updates (losses, parameters, network outputs)",
          dp < 1e-5 and dl < 1e-5 and do < 1e-4,
          f"over {M} SGD updates: max |Δloss| {dl:.1e}, max |Δparam| {dp:.1e}, "
          f"max |Δ policy/value/reward output| {do:.1e}; largest: {[(f'{d:.0e}', k) for d, k in ranked[:3]]}")


def test_integration():
    """Short training run through the real Program path, with probes and evaluation."""
    import pickle
    import tempfile
    from diagnostics import run
    out = tempfile.mkdtemp(prefix="verify-")
    cfg = Path(out) / "cfg.yaml"
    cfg.write_text("episodes: 3\nepisode_steps: 12\nroll_ahead: 3\nmcts_searches: 10\nmax_search_depth: 0\n"
                   "discount: 0.97\nbatch_size: 4\neval_interval: 3\neval_episodes: 1\n")
    run_root = run.main(["--env", "RepeatBandit", "--config", str(cfg), "--seed", "0", "--tag", "verify", "--out", out])
    d = pickle.load(open(run_root / "probe.pkl", "rb"))
    S = d["steps"]
    visit_sums = sorted({int(np.sum(s["visits"])) for s in S})
    n_noise = len({tuple(np.round(s["noise"], 5)) for s in S})
    starts = [f["actions"] for f in d["first_step_inputs"]]
    n_eval = sum(1 for line in open(run_root / "metrics.jsonl") if '"type": "eval"' in line)
    check("integration: 10 root visits per step, fresh noise every step, history reset at episode starts, evals logged",
          visit_sums == [10] and n_noise == len(S) == 36 and starts == [[None]] * 3 and n_eval == 2,
          f"{len(S)} steps, visit sums {visit_sums}, {n_noise} distinct noise vectors, episode-start actions {starts}, eval records {n_eval}")


if __name__ == "__main__":
    tests = [test_backup_includes_edge_reward, test_fresh_minmax_per_tree, test_untried_actions_score_zero, test_puct_formula,
             test_search_visits_selected_edges, test_noise_and_sampling_keys, test_representation_normalisation,
             test_value_targets_and_padding, test_loss_and_heads, test_batchnorm_modes, test_compiled_inference,
             test_batched_search_parity, test_compiled_gradients_finite, test_scanned_updates_equal_sequential]
    if "--quick" not in sys.argv:
        tests.append(test_integration)
    for f in tests:
        f()
    print(f"\n{sum(ok for _, ok in RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(ok for _, ok in RESULTS) else 1)
