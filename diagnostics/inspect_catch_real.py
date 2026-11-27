"""Catch: on real evaluation trajectories, at every step where the ball is one row above the paddle row, compare the
model's r̂(s_t, a) for all three actions with the true outcome of each action (decoded from the frame).

usage: JAX_PLATFORMS=cpu python -m diagnostics.inspect_catch_real <run_dir> [episodes]
"""
import sys

import numpy as np
import jax

from diagnostics.agent import load_agent, checkpoints
from diagnostics.model_accuracy import histories

G, CELL = 6, 16


def decode(obs):
    cells = obs[::CELL, ::CELL, 0]          # 6x6 grid values (ball 1.0, paddle 0.5)
    by, bx = np.argwhere(cells == 1.0)[0]
    px = int(np.argwhere(cells[G - 1] == 0.5)[0][0])
    return int(bx), int(by), px


if __name__ == "__main__":
    run = sys.argv[1]
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    rl, cfg, meta = load_agent(run, checkpoints(run)["final"])
    _, trajs = rl.evaluate(episodes, cfg.mcts_searches, cfg.episode_steps, 0, cfg.discount, jax.random.key(1), record=True)
    H, R = [], []
    for t in trajs:
        hs = histories(t, rl.asm.look_back)
        for k, obs in enumerate(t["observations"]):
            bx, by, px = decode(obs)
            if by == G - 2:
                H.append(hs[k])
                R.append([1.0 if int(np.clip(px + a - 1, 0, G - 1)) == bx else -1.0 for a in range(3)])
    R = np.array(R)
    h, prior, v = rl.asm.initial_inference([x[0] for x in H], [x[1] for x in H])
    Rh = np.stack([rl.asm.recurrent_inference(h, np.full(len(H), a))[1] for a in range(3)], 1)
    picks = np.mean([R[i][np.argmax(Rh[i])] == R[i].max() for i in range(len(R))])
    print(f"{len(R)} real landing states: r̂ for catching actions {Rh[R > 0].mean():+.3f}, for missing actions {Rh[R < 0].mean():+.3f}; "
          f"argmax_a r̂ catches in {picks:.0%} (chance: {np.mean((R > 0).sum(1) / 3):.0%}); prior mass on catching actions {np.mean((prior * (R > 0)).sum(1)):.2f}")
