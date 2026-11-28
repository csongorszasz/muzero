"""Demo: how well does the learned model predict rewards when it imagines k steps ahead?

Plays greedy evaluation episodes with the trained agent and records them. Then, from every real state s_t,
the representation network encodes s_t once and the dynamics network is unrolled k = 1..K steps in latent
space with the actions that were actually taken, never looking at the real observations again. The imagined
rewards r̂_{t+k} are compared with the real rewards, and v̂(s_t) with the realised discounted return.

usage: JAX_PLATFORMS=cpu python -m diagnostics.model_accuracy <out_prefix> <episodes> <run_dir> [--sims N] [--K 15]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import jax

from diagnostics.agent import load_agent, checkpoints


def histories(traj, look_back):
    """(state_history, action_history) at every step of a recorded episode, as RlManager builds them."""
    obs, acts = traj["observations"], traj["actions"]
    out = []
    for t in range(len(obs)):
        sh, ah = [None] * (look_back + 1), [None] * (look_back + 1)
        for i in range(look_back + 1):
            idx = t - look_back + i
            if idx >= 0:
                sh[i] = obs[idx]
                if idx > 0:
                    ah[i] = acts[idx - 1]
        out.append((sh, ah))
    return out


def imagine(rl, trajs, K, gamma):
    """Open-loop imagination from every real state of the recorded episodes.

    Returns ({k: [(imagined r̂, real r)]} for k = 1..K, [(v̂(s_t), realised discounted return G_t)])."""
    look_back = rl.asm.look_back
    pred = {k: [] for k in range(1, K + 1)}
    vals = []
    for traj in trajs:
        T = len(traj["actions"])
        if T == 0:
            continue
        H = histories(traj, look_back)
        hidden, _, v = rl.asm.initial_inference([h[0] for h in H], [h[1] for h in H])
        r = np.array(traj["rewards"])
        G = np.zeros(T)
        acc = 0.0
        for t in range(T - 1, -1, -1):
            acc = r[t] + gamma * acc
            G[t] = acc
        vals += list(zip(v.tolist(), G.tolist()))
        h = hidden
        starts = np.arange(T)
        for k in range(1, K + 1):
            valid = starts + k - 1 < T            # action a_{t+k-1} exists
            if not valid.any():
                break
            starts, h = starts[valid], h[valid]
            a = np.array(traj["actions"])[starts + k - 1]
            h, r_hat, _, _ = rl.asm.recurrent_inference(h, a)
            pred[k] += list(zip(r_hat.tolist(), r[starts + k - 1].tolist()))
    return pred, vals


def reward_rows(pred, K):
    """Per imagination depth k: reward error, constant baseline, and reward-event precision/recall."""
    rows = []
    all_true = np.array([p[1] for p in pred[1]])
    for k in range(1, K + 1):
        if not pred[k]:
            continue
        P = np.array(pred[k])
        err = np.abs(P[:, 0] - P[:, 1])
        const = np.abs(P[:, 1] - all_true.mean())   # baseline: always predict the average reward
        event, hit = P[:, 1] != 0, np.abs(P[:, 0]) > 0.5
        rows.append(dict(k=k, n=len(P), mae=float(err.mean()), mae_constant=float(const.mean()),
                         precision=float((hit & event).sum() / max(1, hit.sum())), recall=float((hit & event).sum() / max(1, event.sum())),
                         sign_accuracy_on_events=float((np.sign(np.round(P[event, 0])) == np.sign(P[event, 1])).mean()) if event.any() else None))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_prefix")
    ap.add_argument("episodes", type=int)
    ap.add_argument("run")
    ap.add_argument("--sims", type=int, default=None)
    ap.add_argument("--K", type=int, default=15)
    args = ap.parse_args()
    rl, cfg, meta = load_agent(args.run, checkpoints(args.run)["final"])
    sims = args.sims if args.sims is not None else cfg.mcts_searches
    returns, trajs = rl.evaluate(args.episodes, sims, cfg.episode_steps, cfg.max_search_depth, cfg.discount, jax.random.key(1), record=True)
    look_back, K, gamma = rl.asm.look_back, args.K, cfg.discount
    pred, vals = imagine(rl, trajs, K, gamma)
    rows = reward_rows(pred, K)
    V = np.array(vals)
    summary = dict(env=meta["env"], run=str(args.run), episodes=args.episodes, sims=sims, eval_mean_return=float(np.mean(returns)),
                   roll_ahead=cfg.roll_ahead, rows=rows, value_mae=float(np.abs(V[:, 0] - V[:, 1]).mean()),
                   value_corr=float(np.corrcoef(V[:, 0], V[:, 1])[0, 1]) if V[:, 1].std() > 0 else None)
    Path(args.out_prefix + ".json").write_text(json.dumps(summary, indent=1))
    for r_ in rows:
        print(f"k={r_['k']:2d}  n={r_['n']:5d}  |r̂-r| {r_['mae']:.3f} (constant baseline {r_['mae_constant']:.3f})  "
              f"precision {r_['precision']:.2f} recall {r_['recall']:.2f}")
    print(f"value: |v̂-G| {summary['value_mae']:.3f}, corr {summary['value_corr']}")
    plot(summary, trajs, rl, look_back, args.out_prefix + ".png")


def plot(summary, trajs, rl, look_back, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = summary["rows"]
    k = [r["k"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    ax[0].plot(k, [r["mae"] for r in rows], "o-", color="#4C72B0", lw=2, label="learned model |r̂ − r|")
    ax[0].plot(k, [r["mae_constant"] for r in rows], "--", color="#999", label="constant baseline (mean reward)")
    ax[0].axvline(summary["roll_ahead"] - 1, color="k", ls=":", lw=1, label=f"unroll steps seen in training ({summary['roll_ahead'] - 1})")
    ax[0].set_xlabel("imagined steps ahead k"); ax[0].set_ylabel("mean absolute reward error"); ax[0].legend(fontsize=8)
    ax[0].set_title("reward prediction error vs imagination depth")
    ax[1].plot(k, [r["precision"] for r in rows], "o-", color="#55A868", label="precision")
    ax[1].plot(k, [r["recall"] for r in rows], "s-", color="#C44E52", label="recall")
    ax[1].axvline(summary["roll_ahead"] - 1, color="k", ls=":", lw=1)
    ax[1].set_ylim(0, 1.05); ax[1].set_xlabel("imagined steps ahead k"); ax[1].legend(fontsize=8)
    ax[1].set_title("detecting reward events (|r̂| > 0.5) k steps ahead")
    # timeline: one episode, real rewards vs rewards imagined from a few start states
    traj = max(trajs, key=lambda t: sum(abs(x) for x in t["rewards"]))
    T = len(traj["actions"])
    r = np.array(traj["rewards"])
    ax[2].stem(np.arange(T), r, linefmt="k-", markerfmt="ko", basefmt=" ", label="real reward")
    H = histories(traj, look_back)
    cmap = plt.get_cmap("viridis")
    starts = list(range(0, T, max(1, T // 6)))[:6]
    for j, t0 in enumerate(starts):
        h, _, _ = rl.asm.initial_inference([H[t0][0]], [H[t0][1]])
        xs, ys = [], []
        for kk in range(min(15, T - t0)):
            h, r_hat, _, _ = rl.asm.recurrent_inference(h, [traj["actions"][t0 + kk]])
            xs.append(t0 + kk); ys.append(float(r_hat[0]))
        ax[2].plot(xs, ys, ".-", color=cmap(j / max(1, len(starts) - 1)), lw=1, alpha=0.9, label=f"imagined from t={t0}" if j < 3 else None)
    ax[2].set_xlabel("time step"); ax[2].set_ylabel("reward"); ax[2].legend(fontsize=7)
    ax[2].set_title("one episode: real vs imagined rewards (open loop)")
    fig.suptitle(f"{summary['env']}: learned model, imagined in latent space only (value: |v̂−G| = {summary['value_mae']:.2f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    print("wrote", png)


if __name__ == "__main__":
    main()
