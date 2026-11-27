"""Load a RepeatBandit checkpoint and show what its model predicts per action and what a greedy search does.

usage: JAX_PLATFORMS=cpu python -m diagnostics.inspect_bandit <weights_dir> [bn_momentum]
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
from src.abstractstatemanager.abstractstatemanager import AbstractStateManager  # noqa: E402
from src.config import NNManagerConfig  # noqa: E402
from src.rlmanager import RlManager  # noqa: E402
from src.mcts.mcts import Mcts  # noqa: E402
from diagnostics import envs  # noqa: E402


def load_asm(w, A=3, look_back=0):
    return AbstractStateManager("atari", A, True, NNManagerConfig(
        look_back=look_back, representation=f"{w}/representation.params", dynamics=f"{w}/dynamics.params",
        prediction=f"{w}/prediction.params"))


if __name__ == "__main__":
    w = sys.argv[1]
    asm = load_asm(w)
    world = envs.RepeatBandit(False, True)
    world.generate_initial_state()
    hist = ([world.cur_state], [None])
    h, prior, v = asm.initial_inference([hist[0]], [hist[1]])
    print("root prior", prior[0].round(3), " v̂(root)", v[0].round(3))
    nh, r, pol, vv = asm.recurrent_inference(np.repeat(h, 3, 0), [0, 1, 2])
    print("r̂(a)      ", r.round(3))
    print("v̂(child a)", vv.round(3))
    print("Q = r̂+γv̂  ", (r + 0.97 * vv).round(3))
    rl = RlManager(world, asm)
    for n in (10, 50):
        t = Mcts(3)
        rl.search(t, *hist, n, 0, 0.97, jax.random.key(0), add_noise=False)
        print(f"greedy search {n:2d} sims: visits {[t.visit_count[(0, a)] for a in range(3)]}  Q {[round(t.q_value[(0, a)], 3) for a in range(3)]}")
