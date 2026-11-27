"""Isolation experiment: can the repo's Atari networks learn Catch's one-step rewards at the width that
look_back=0 implies (2-channel first layers, 4-channel hidden state), compared with look_back=7 (16/32 channels)?

Supervised, on the repo's own modules and _train_step (batched, summed CE, BatchNorm train/eval as in training):
input = a Catch frame (ball one row above the paddle row, or elsewhere); unroll 1 step with a random action;
reward target = true r(s,a) (+1 catch, -1 miss, 0 if the ball is not about to land); policy target uniform; value 0.
Afterwards: does argmax_a r̂(s,a) pick a catching move on landing states, and how far apart are r̂(catch) and r̂(miss)?

usage: JAX_PLATFORMS=cpu python -m diagnostics.exp_catch_width
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.abstractstatemanager.abstractstatemanager import AbstractStateManager  # noqa: E402
from src.config import NNManagerConfig  # noqa: E402
from diagnostics.inspect_catch import frame  # noqa: E402

G = 6


def true_r(bx, by, px, a):
    if by != G - 2:
        return 0.0
    return 1.0 if int(np.clip(px + a - 1, 0, G - 1)) == bx else -1.0


def run(look_back, seed, updates=600, B=64):
    asm = AbstractStateManager("atari", 3, True, NNManagerConfig(look_back=look_back, rng_seed=seed, learning_rate=1e-3, bn_momentum=0.9))
    nn = asm.nnmanager
    rng = np.random.default_rng(seed)
    blank = [None] * look_back
    for _ in range(updates):
        sh, ah, fa, tp, tv, tr = [], [], [], [], [], []
        for _ in range(B):
            bx, px = rng.integers(G), rng.integers(G)
            by = G - 2 if rng.uniform() < 0.5 else int(rng.integers(G - 1))
            a = int(rng.integers(3))
            sh.append(blank + [frame(bx, by, px)])
            ah.append([None] * (look_back + 1))
            fa.append([a, 0])
            tp.append([np.ones(3) / 3] * 2)
            tv.append([0.0, 0.0])
            tr.append([true_r(bx, by, px, a), 0.0])
        nn.train_step(sh, ah, fa, tp, tv, tr, 2, False)
    rows = [(bx, G - 2, px) for bx in range(G) for px in range(G)]
    h, _, _ = asm.initial_inference([blank + [frame(*r)] for r in rows], [[None] * (look_back + 1)] * len(rows))
    Rh = np.stack([asm.recurrent_inference(h, np.full(len(rows), a))[1] for a in range(3)], 1)
    R = np.array([[true_r(*r, a) for a in range(3)] for r in rows])
    picks_catch = np.mean([R[i][np.argmax(Rh[i])] == R[i].max() for i in range(len(rows))])
    return dict(look_back=look_back, seed=seed, first_layer_channels=nn.representation.n_input_planes,
                hidden_channels=nn.representation.n_output_planes, picks_catch=float(picks_catch),
                r_hat_catch=float(Rh[R > 0].mean()), r_hat_miss=float(Rh[R < 0].mean()), mae=float(np.abs(Rh - R).mean()))


if __name__ == "__main__":
    res = []
    for lb in (0, 7):
        for seed in range(3):
            r = run(lb, seed)
            res.append(r)
            print(f"look_back={lb} (first layers {r['first_layer_channels']} ch, hidden {r['hidden_channels']} ch) seed={seed}: "
                  f"argmax r̂ catches in {r['picks_catch']:.0%} of landing states; r̂ catch {r['r_hat_catch']:+.2f} vs miss {r['r_hat_miss']:+.2f}; "
                  f"|r̂-r| {r['mae']:.2f}", flush=True)
    Path("diagnostics/plots").mkdir(exist_ok=True)
    Path("diagnostics/plots/exp_catch_width.json").write_text(json.dumps(res, indent=1))
