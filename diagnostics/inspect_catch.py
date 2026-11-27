"""Probe a Catch checkpoint on constructed states: one-step reward predictions r̂(s,a) and values v̂(s).

usage: JAX_PLATFORMS=cpu python -m diagnostics.inspect_catch <weights_dir>
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from diagnostics.inspect_bandit import load_asm  # noqa: E402
from diagnostics.envs import _CatchCore  # noqa: E402


def frame(bx, by, px):
    c = _CatchCore()
    c.bx, c.by, c.px = bx, by, px
    return c._obs()


def probe(asm):
    G = _CatchCore.G
    lb = asm.look_back
    rows = []
    for by in range(G - 1):
        for bx in range(G):
            for px in range(G):
                rows.append((bx, by, px))
    frames = [[None] * lb + [frame(*r)] for r in rows]
    h, prior, v = asm.initial_inference(frames, [[None] * (lb + 1)] * len(frames))
    out = {}
    for a in range(3):
        _, r_hat, _, _ = asm.recurrent_inference(h, np.full(len(rows), a))
        out[a] = r_hat
    R = np.array([[(1.0 if int(np.clip(px + a - 1, 0, G - 1)) == bx else -1.0) if by == G - 2 else 0.0 for a in range(3)]
                  for bx, by, px in rows])
    Rh = np.stack([out[a] for a in range(3)], 1)
    land = np.array([by == G - 2 for _, by, _ in rows])
    best = np.array([np.argmax(R[i]) == np.argmax(Rh[i]) or R[i][np.argmax(Rh[i])] == R[i].max() for i in range(len(rows))])
    print(f"landing states (ball one step above paddle row): mean |r̂-r| {np.abs(Rh - R)[land].mean():.3f}; "
          f"r̂ for catching moves {Rh[land][R[land] > 0].mean():+.3f}, for missing moves {Rh[land][R[land] < 0].mean():+.3f}; "
          f"argmax r̂ picks a catching move in {best[land].mean():.0%}")
    print(f"non-landing states: mean |r̂| {np.abs(Rh[~land]).mean():.3f} (truth 0)")
    print(f"policy prior on landing states, mass on catching moves: {np.mean([(prior[i] * (R[i] > 0)).sum() for i in np.where(land)[0]]):.2f}")
    print(f"value v̂: mean {v.mean():+.3f}, range {v.min():+.2f}..{v.max():+.2f}")
    return dict(Rh=Rh, R=R, land=land, v=v)


if __name__ == "__main__":
    if (Path(sys.argv[1]) / "meta.json").exists():  # a run directory: use its final weights and config
        from diagnostics.agent import load_agent, checkpoints
        probe(load_agent(sys.argv[1], checkpoints(sys.argv[1])["final"])[0].asm)
    else:
        probe(load_asm(sys.argv[1]))
