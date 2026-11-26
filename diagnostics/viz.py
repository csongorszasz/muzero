"""Visualisations from probe.pkl files.

usage:
  python -m diagnostics.viz run  <run_dir>                 # per-run debug plots -> <run_dir>/plots/
  python -m diagnostics.viz compare <out.png> <label>=<glob> [<label>=<glob> ...]   # learning curves over seeds
"""
import glob
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ACOL = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
U_FIXED = 0.0523  # 1 - uniform(PRNGKey(0)); see verify.py


def load(run_dir):
    return pickle.load(open(Path(run_dir) / "probe.pkl", "rb"))


def episode_slices(d):
    starts = d["episodes"] + [len(d["steps"])]
    return [(starts[i], starts[i + 1]) for i in range(len(starts) - 1) if starts[i + 1] > starts[i]]


def episode_returns(d):
    return np.array([sum(d["steps"][j]["env_reward"] for j in range(a, b)) for a, b in episode_slices(d)])


def action_freqs(d):
    A = len(d["steps"][0]["visits"])
    out = []
    for a, b in episode_slices(d):
        acts = np.array([d["steps"][j]["action"] for j in range(a, b)])
        out.append(np.bincount(acts, minlength=A) / len(acts))
    return np.array(out)


def smooth(x, k=10):
    if len(x) < k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="valid")


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("wrote", path)


def plot_run(run_dir):
    run_dir = Path(run_dir)
    d = load(run_dir)
    meta = d["meta"]
    out = run_dir / "plots"
    out.mkdir(exist_ok=True)
    S = d["steps"]
    A = len(S[0]["visits"])
    title = f"{meta['env']} seed={meta['seed']} patches={meta['patches'] or 'none'}"

    # 1. learning curve + 3. action distribution
    R = episode_returns(d)
    F = action_freqs(d)
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(R, color="#999", lw=0.8, label="episode return")
    ax[0].plot(np.arange(len(smooth(R))) + 9, smooth(R), color="k", lw=2, label="10-ep mean")
    ax[0].axhline(meta["random_baseline"][0], color="#C44E52", ls="--", label="random policy")
    ax[0].axhline(meta["optimal"], color="#55A868", ls="--", label="optimal")
    ax[0].set_ylabel("return"); ax[0].legend(fontsize=8, loc="best"); ax[0].set_title(title)
    ax[1].stackplot(np.arange(len(F)), F.T, colors=ACOL[:A], labels=[f"a={a}" for a in range(A)])
    ax[1].set_ylabel("action freq"); ax[1].set_xlabel("episode"); ax[1].legend(fontsize=8, loc="upper right")
    _save(fig, out / "1_learning_curve_actions.png")

    # 2. losses + parameter change
    rounds = d["rounds"]
    if rounds:
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        n = meta["config"]["batch_size"]
        for k, c in zip(["loss/policy", "loss/value", "loss/reward"], ACOL):
            ax[0].plot([r["metrics"][k] / n for r in rounds], label=k, color=c)
        ax[0].set_yscale("log"); ax[0].set_xlabel("training round"); ax[0].set_title("mean loss per sample (repo definition)")
        ax[0].legend(fontsize=8)
        for k, c in zip("rdp", ACOL):
            ax[1].plot([r["param_delta"][k] for r in rounds], label={"r": "representation", "d": "dynamics", "p": "prediction"}[k], color=c)
        ax[1].set_yscale("log"); ax[1].set_xlabel("training round"); ax[1].set_title("‖Δθ‖ per round (updates reach MCTS nets)")
        ax[1].legend(fontsize=8)
        _save(fig, out / "2_losses_params.png")

    # 4. root search statistics over time
    t = np.arange(len(S))
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    for a in range(A):
        ax[0].plot(t, [s["root_prior"][a] for s in S], color=ACOL[a], lw=0.7, label=f"a={a}")
        ax[1].plot(t, [s["visits"][a] for s in S], color=ACOL[a], lw=0.7)
        ax[2].plot(t, [s["q_root"][a] for s in S], color=ACOL[a], lw=0.7)
        ax[3].plot(t, [s["r_root"][a] for s in S], color=ACOL[a], lw=0.7)
    ax[0].set_ylabel("prior P(root,a)"); ax[0].legend(fontsize=8, ncol=A)
    ax[1].set_ylabel("visits N(root,a)")
    ax[2].set_ylabel("Q(root,a)"); ax[2].set_yscale("symlog")
    ax[3].set_ylabel("predicted r(root,a)"); ax[3].set_yscale("symlog"); ax[3].set_xlabel("environment step")
    if meta["env"] == "RepeatBandit":
        ax[3].axhline(1, color=ACOL[2], ls=":", lw=1); ax[3].axhline(0, color="k", ls=":", lw=1)
    for a_ in ax:
        for s0 in d["episodes"][::10]:
            a_.axvline(s0, color="#eee", lw=0.5, zorder=0)
    ax[0].set_title("root of every search tree")
    _save(fig, out / "4_root_search.png")

    # 5. reward head vs truth; value vs realised return
    gamma = meta["config"]["discount"]
    ret = np.zeros(len(S))
    for a_, b_ in episode_slices(d):
        G = 0.0
        for j in range(b_ - 1, a_ - 1, -1):
            G = S[j]["env_reward"] + gamma * G
            ret[j] = G
    pred_r_taken = np.array([s["r_root"][s["action"]] for s in S])
    true_r = np.array([s["env_reward"] for s in S])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    sc = ax[0].scatter(true_r + np.random.uniform(-.08, .08, len(S)), pred_r_taken, c=t, s=4, cmap="viridis")
    ax[0].set_xlabel("true reward (jittered)"); ax[0].set_ylabel("predicted r(root, a_taken)"); ax[0].set_yscale("symlog")
    plt.colorbar(sc, ax=ax[0], label="step")
    ax[1].plot(t, np.abs(pred_r_taken - true_r), lw=0.5, color=ACOL[0])
    ax[1].set_yscale("log"); ax[1].set_title("|r̂ - r| over time"); ax[1].set_xlabel("step")
    ax[2].plot(t, [s["root_pred_value"] for s in S], lw=0.6, label="v̂(root) (prediction head)", color=ACOL[1])
    ax[2].plot(t, [s["root_value"] for s in S], lw=0.6, label="search value Σπ·Q (= value target)", color=ACOL[3])
    ax[2].plot(t, ret, lw=1.0, label="realised discounted return", color="k")
    ax[2].set_yscale("symlog"); ax[2].legend(fontsize=7); ax[2].set_xlabel("step")
    _save(fig, out / "5_reward_value_heads.png")

    # 6. hidden states: root (representation) vs after dynamics
    idx = [len(S) // 50, len(S) - 1]
    fig, ax = plt.subplots(len(idx) * 2, S[0]["root_hidden"].shape[-1], figsize=(9, 2.3 * len(idx) * 2))
    for row, i in enumerate(idx):
        for kind, arr in (("root (repr.)", S[i]["root_hidden"]), ("child a=0 (dyn.)", S[i]["child_hidden"][0])):
            r_ = row * 2 + (kind.startswith("child"))
            for c in range(arr.shape[-1]):
                ax[r_, c].imshow(arr[..., c], vmin=0, vmax=1, cmap="magma")
                ax[r_, c].set_xticks([]); ax[r_, c].set_yticks([])
                if c == 0:
                    ax[r_, c].set_ylabel(f"step {i}\n{kind}", fontsize=8)
                hw = arr[..., c].max() - arr[..., c].min()
                ax[r_, c].set_title(f"ch{c} range(H,W)={hw:.2f}", fontsize=7)
    fig.suptitle("hidden states (6×6 per channel): repr. output normalised over (W,C), dynamics over (H,W)", fontsize=9)
    _save(fig, out / "6_hidden_states.png")

    # 7. RNG signatures
    rc = np.concatenate([s["random_child"] for s in S])
    pi0 = np.array([s["policy"][0] for s in S])
    act = np.array([s["action"] for s in S])
    noise = np.array([s["noise"] for s in S if "noise" in s])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].bar(range(A), np.bincount(rc, minlength=A), color=ACOL[:A]); ax[0].set_title("get_random_child index (all searches)")
    ax[0].set_xlabel("child action")
    for a in range(A):
        ax[1].plot(noise[:, a], color=ACOL[a], lw=1, label=f"a={a}")
    ax[1].set_title("Dirichlet noise added at root, per step"); ax[1].set_xlabel("step"); ax[1].legend(fontsize=8)
    ax[2].scatter(pi0 + np.random.uniform(0, .01, len(pi0)), act + np.random.uniform(-.1, .1, len(act)), s=4, c=[ACOL[a] for a in act])
    ax[2].axvline(U_FIXED, color="k", ls="--", lw=1, label=f"fixed u={U_FIXED}")
    ax[2].set_xlabel("search policy π(a=0)"); ax[2].set_ylabel("action taken"); ax[2].legend(fontsize=8)
    ax[2].set_ylim(-0.5, A - 0.5); ax[2].set_yticks(range(A)); ax[2].set_xlim(0, 1)
    ax[2].set_title(f"action vs π(0): a=0 in {np.mean(act == 0):.0%} of steps; π(0)>u in {np.mean(pi0 > U_FIXED):.0%}")
    _save(fig, out / "7_rng.png")

    # 8. min/max Q leak
    mn = np.array([s["minmax_before"][0] for s in S]); mx = np.array([s["minmax_before"][1] for s in S])
    qspread = np.array([np.ptp(s["q_root"]) for s in S])
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(t, mn, label="min_q_value at tree start", color=ACOL[0]); ax.plot(t, mx, label="max_q_value at tree start", color=ACOL[3])
    ax.plot(t, qspread, label="spread of this tree's Q(root,·)", color="k", lw=0.6)
    ax.set_yscale("symlog"); ax.set_xlabel("step"); ax.legend(fontsize=8)
    ax.set_title("Q normalisation bounds carried across trees/episodes")
    _save(fig, out / "8_minmax.png")

    # 9. filmstrip of the last episode
    a_, b_ = episode_slices(d)[-1]
    n = min(b_ - a_, 12)
    fig, ax = plt.subplots(2, n, figsize=(1.3 * n, 3.2), gridspec_kw=dict(height_ratios=[3, 1.2]))
    for k in range(n):
        s = S[a_ + k]
        ax[0, k].imshow(s["obs"][..., 0], cmap="gray", vmin=0, vmax=1)
        ax[0, k].set_xticks([]); ax[0, k].set_yticks([])
        ax[0, k].set_title(f"a={s['action']} r={s['env_reward']:+.0f}", fontsize=7)
        ax[1, k].bar(range(A), s["policy"], color=ACOL[:A]); ax[1, k].set_ylim(0, 1); ax[1, k].set_xticks([]); ax[1, k].set_yticks([])
    fig.suptitle(f"last episode (first {n} steps): frame, action, reward; bars = search policy π", fontsize=9)
    _save(fig, out / "9_filmstrip.png")


def compare(out_png, groups):
    """groups: list of (label, glob) of run dirs."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    table = {}
    meta = None
    for gi, (label, pattern) in enumerate(groups):
        runs = sorted(glob.glob(pattern))
        curves, freqs = [], []
        for r in runs:
            try:
                d = load(r)
            except FileNotFoundError:
                continue
            meta = d["meta"]
            curves.append(episode_returns(d)); freqs.append(action_freqs(d))
        if not curves:
            continue
        L = min(len(c) for c in curves)
        C = np.array([smooth(c[:L]) for c in curves])
        m, s = C.mean(0), C.std(0)
        x = np.arange(len(m)) + 9
        ax[0].plot(x, m, color=ACOL[gi % 6], label=f"{label} (n={len(curves)})")
        ax[0].fill_between(x, m - s, m + s, color=ACOL[gi % 6], alpha=0.2)
        a0 = np.array([f[:L, 0] for f in freqs])
        ax[1].plot(smooth(a0.mean(0)), color=ACOL[gi % 6], label=label)
        last = np.array([c[:L][-30:].mean() for c in curves])
        first = np.array([c[:L][:30].mean() for c in curves])
        table[label] = dict(n=len(curves), first30=float(first.mean()), last30_mean=float(last.mean()),
                            last30_per_seed=[round(float(v), 2) for v in last],
                            last30_action0=float(a0[:, -30:].mean()))
    if meta:
        ax[0].axhline(meta["random_baseline"][0], color="#C44E52", ls="--", lw=1, label="random")
        ax[0].axhline(meta["optimal"], color="#55A868", ls="--", lw=1, label="optimal")
        ax[0].set_title(f"{meta['env']}: episode return (10-ep mean, ±1 sd over seeds)")
    ax[0].set_xlabel("episode"); ax[0].legend(fontsize=8)
    ax[1].set_title("fraction of steps taking action 0"); ax[1].set_xlabel("episode"); ax[1].set_ylim(0, 1.02)
    ax[1].legend(fontsize=8)
    _save(fig, out_png)
    Path(out_png).with_suffix(".json").write_text(json.dumps(table, indent=1))
    for k, v in table.items():
        print(f"{k:28s} n={v['n']}  first30={v['first30']:6.2f}  last30={v['last30_mean']:6.2f} {v['last30_per_seed']}  a0={v['last30_action0']:.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        for r in sys.argv[2:]:
            plot_run(r)
    else:
        compare(sys.argv[2], [tuple(a.split("=", 1)) for a in sys.argv[3:]])
