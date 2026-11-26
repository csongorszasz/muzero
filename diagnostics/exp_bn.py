"""Isolation experiment for the dynamics/reward pathway (unmodified repo Dynamics module).

Task: r(h, a) = 1 if a == 2 else 0, for hidden states h drawn from real root states of a run
(or random [0,1] states). Loss and optimiser exactly as in neuralnetworkmanager._train_step
(-mean over 601 bins of target*log p; adamw 3e-4, wd 1e-4).

Variants
  repo      : one sample per update (what RlManager.train_step does: batch_size single-sample steps)
  batch16   : the same 16 samples as ONE batched update (BatchNorm sees a real batch)
  no_bn     : one sample per update, every BatchNorm in Dynamics replaced by identity

usage: JAX_PLATFORMS=cpu python -m diagnostics.exp_bn [probe.pkl]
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
from src.abstractstatemanager.neuralnetwork.flax.atari import Representation, Dynamics  # noqa: E402
from src.abstractstatemanager.neuralnetwork.flax.scaling import scale, transform, invert_scale, invert_transform  # noqa: E402

A = 3


def make(seed):
    rngs = nnx.Rngs(seed)
    r = Representation(0, 1, A, rngs=rngs)
    return Dynamics(r, rngs=rngs)


def reward_loss(d, x, target):
    _, p = d(x)
    t = jax.vmap(lambda v: transform(scale(v)))(target)
    return -jnp.mean(t * jnp.log(p + 1e-8)) * 1.0  # repo: mean over bins (and batch)


@nnx.jit
def step(d, opt, x, target):
    loss, g = nnx.value_and_grad(reward_loss)(d, x, target)
    opt.update(d, g)
    return loss


def predict(d, H):
    out = np.zeros((len(H), A))
    for i, h in enumerate(H):
        for a in range(A):
            _, p = d(d.preprocess(jnp.asarray(h)[None], jnp.array([a])))
            out[i, a] = float(invert_scale(invert_transform(p))[0])
    return out


def run(variant, H, seed, rounds=150, bs=16):
    import flax.nnx as fnnx
    orig_bn = fnnx.BatchNorm.__call__
    if variant == "no_bn":
        fnnx.BatchNorm.__call__ = lambda self, x, **k: x
    try:
        d = make(seed)
        opt = nnx.Optimizer(d, optax.adamw(3e-4, weight_decay=1e-4), wrt=nnx.Param)
        rng = np.random.default_rng(seed)
        for _ in range(rounds):  # one "training round" = bs samples, like RlManager.train_step
            idx = rng.integers(len(H), size=bs)
            acts = rng.integers(A, size=bs)
            xs = jnp.concatenate([d.preprocess(jnp.asarray(H[i])[None], jnp.array([a])) for i, a in zip(idx, acts)])
            tg = jnp.asarray((acts == 2).astype(np.float32))
            if variant == "batch16":
                step(d, opt, xs, tg)
            else:
                for j in range(bs):
                    step(d, opt, xs[j:j + 1], tg[j:j + 1])
        P = predict(d, H[:64])
    finally:
        fnnx.BatchNorm.__call__ = orig_bn
    return P


if __name__ == "__main__":
    if len(sys.argv) > 1:
        S = pickle.load(open(sys.argv[1], "rb"))["steps"]
        H = np.array([s["child_hidden"][0] for s in S[::max(1, len(S) // 256)]], dtype=np.float32)
        src_desc = f"{len(H)} real dynamics-output hidden states from {sys.argv[1]}"
    else:
        H = np.random.default_rng(0).uniform(size=(256, 6, 6, 4)).astype(np.float32)
        src_desc = "256 random [0,1] hidden states"
    print("hidden states:", src_desc)
    res = {}
    for variant in ("repo", "batch16", "no_bn"):
        rows = []
        for seed in range(3):
            P = run(variant, H, seed)
            m = P.mean(0)
            rows.append(dict(seed=seed, mean_pred=m.round(3).tolist(), gap=float(m[2] - m[:2].mean()),
                             mae=float(np.abs(P - np.array([0, 0, 1])).mean())))
            print(f"{variant:8s} seed={seed}  mean r̂(a=0,1,2)={m.round(3)}  gap r̂(2)-r̂(0,1)={rows[-1]['gap']:+.3f}  MAE={rows[-1]['mae']:.3f}", flush=True)
        res[variant] = rows
    Path("diagnostics/plots").mkdir(parents=True, exist_ok=True)
    Path("diagnostics/plots/exp_bn.json").write_text(json.dumps(dict(states=src_desc, results=res), indent=1))
