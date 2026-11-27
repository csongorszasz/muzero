"""Animated GIF of one greedy evaluation episode: the frame, the search policy and the search value per step.

usage: JAX_PLATFORMS=cpu python -m diagnostics.episode_gif <out.gif> <run_dir> [--sims N] [--max-steps 300] [--pick best|first]
"""
import argparse

import numpy as np
import jax

from diagnostics.agent import load_agent, checkpoints

MINATAR_COLORS = np.array([[0.20, 0.60, 1.00],   # paddle
                           [1.00, 1.00, 1.00],   # ball
                           [0.55, 0.55, 0.55],   # trail
                           [1.00, 0.55, 0.20]])  # brick


def to_rgb(obs):
    obs = np.asarray(obs)
    if obs.shape[-1] == 4:  # MinAtar object channels
        img = np.zeros(obs.shape[:2] + (3,))
        for c in range(4):
            img[obs[..., c] > 0] = MINATAR_COLORS[c]
        return img
    return np.repeat(obs[..., :1], 3, axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("run")
    ap.add_argument("--sims", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--pick", default="best")
    args = ap.parse_args()
    rl, cfg, meta = load_agent(args.run, checkpoints(args.run)["final"])
    sims = args.sims if args.sims is not None else cfg.mcts_searches
    returns, trajs = rl.evaluate(args.episodes, sims, cfg.episode_steps, cfg.max_search_depth, cfg.discount, jax.random.key(2), record=True)
    i = int(np.argmax(returns)) if args.pick == "best" else 0
    t = trajs[i]
    n = min(len(t["actions"]), args.max_steps)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    A = len(t["policies"][0])
    names = ["noop", "left", "right"] if meta["env"].startswith("MinAtar") else ["left", "stay", "right"]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(6.4, 3.4), gridspec_kw=dict(width_ratios=[1.2, 1]))
    im = a0.imshow(to_rgb(t["observations"][0]), interpolation="nearest")
    a0.set_xticks([]); a0.set_yticks([])
    bars = a1.bar(range(A), t["policies"][0], color="#4C72B0")
    a1.set_ylim(0, 1); a1.set_xticks(range(A)); a1.set_xticklabels(names[:A]); a1.set_title("search policy (root visits)", fontsize=9)
    txt = fig.suptitle("", fontsize=9)
    score = np.cumsum(t["rewards"])

    def update(k):
        im.set_data(to_rgb(t["observations"][k]))
        for b, p in zip(bars, t["policies"][k]):
            b.set_height(p)
        for b in bars:
            b.set_color("#4C72B0")
        bars[t["actions"][k]].set_color("#DD8452")
        txt.set_text(f"{meta['env']}  step {k}  score {score[k]:.0f}  search value {t['values'][k]:.2f}  ({sims} simulations/move)")
        return [im, *bars, txt]

    anim = FuncAnimation(fig, update, frames=n, blit=False)
    anim.save(args.out, writer=PillowWriter(fps=8))
    print(f"wrote {args.out}: episode return {returns[i]:.1f} ({len(t['actions'])} steps, first {n} shown); all returns {returns}")


if __name__ == "__main__":
    main()
