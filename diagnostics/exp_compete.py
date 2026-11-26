"""Isolation experiment: does the repo's loss scaling let the policy loss drown the reward signal
in the shared dynamics trunk?

Unmodified repo Dynamics + Prediction. One single-sample update at a time (as the repo does).
Loss = reward CE on r(h,a)=[a==2]  +  policy CE of prediction(dynamics_state(h,a)) towards a fixed
action-independent target π*=(0.6,0.2,0.2)  (in RepeatBandit the next-state targets do not depend
on the action, exactly like here).

  mean : repo scaling  -> jnp.mean over 601 bins (reward) and over |A| (policy)
  sum  : true cross-entropies (jnp.sum)
  reward_only_mean : control, repo scaling without the policy term

usage: JAX_PLATFORMS=cpu python -m diagnostics.exp_compete <probe.pkl>
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402
from flax import nnx  # noqa: E402

import src  # noqa: E402,F401
from src.abstractstatemanager.neuralnetwork.flax.atari import Representation, Dynamics, Prediction  # noqa: E402
from src.abstractstatemanager.neuralnetwork.flax.scaling import scale, transform, invert_scale, invert_transform  # noqa: E402

A = 3
PI_STAR = jnp.array([0.6, 0.2, 0.2])


class Box(nnx.Module):
    def __init__(self, d, p):
        self.d, self.p = d, p


def make_step(mode):
    red = jnp.sum if mode == "sum" else jnp.mean
    use_pol = mode != "reward_only_mean"

    def loss_fn(m, x, tr):
        s, rp = m.d(x)
        s, _ = m.d.postprocess((s, rp))
        pol, _ = m.p(s)
        pol = nnx.softmax(pol).squeeze()
        r_loss = -red(transform(scale(tr)) * jnp.log(rp.squeeze() + 1e-8))
        p_loss = -red(PI_STAR * jnp.log(pol + 1e-8))
        return r_loss + (p_loss if use_pol else 0.0)

    @nnx.jit
    def step(m, opt, x, tr):
        loss, g = nnx.value_and_grad(loss_fn)(m, x, tr)
        opt.update(m, g)
        return loss
    return step


def run(mode, H, seed, rounds=150, bs=16):
    rngs = nnx.Rngs(seed)
    r = Representation(0, 1, A, rngs=rngs)
    m = Box(Dynamics(r, rngs=rngs), Prediction(r, rngs=rngs))
    opt = nnx.Optimizer(m, optax.adamw(3e-4, weight_decay=1e-4), wrt=nnx.Param)
    step = make_step(mode)
    rng = np.random.default_rng(seed)
    for _ in range(rounds * bs):
        i, a = rng.integers(len(H)), rng.integers(A)
        x = m.d.preprocess(jnp.asarray(H[i])[None], jnp.array([a]))
        step(m, opt, x, jnp.float32(a == 2))
    P = np.zeros((64, A))
    for i in range(64):
        for a in range(A):
            _, p = m.d(m.d.preprocess(jnp.asarray(H[i])[None], jnp.array([a])))
            P[i, a] = float(invert_scale(invert_transform(p))[0])
    return P


if __name__ == "__main__":
    S = pickle.load(open(sys.argv[1], "rb"))["steps"]
    H = np.array([s["child_hidden"][0] for s in S[::max(1, len(S) // 256)]], dtype=np.float32)
    res = {}
    for mode in ("reward_only_mean", "mean", "sum"):
        res[mode] = []
        for seed in range(3):
            m = run(mode, H, seed).mean(0)
            gap = float(m[2] - m[:2].mean())
            res[mode].append(dict(seed=seed, mean_pred=m.round(3).tolist(), gap=gap))
            print(f"{mode:17s} seed={seed}  mean r̂(a=0,1,2)={m.round(3)}  gap={gap:+.3f}", flush=True)
    Path("diagnostics/plots/exp_compete.json").write_text(json.dumps(res, indent=1))
