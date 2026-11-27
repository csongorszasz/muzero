"""Learning curves over environment frames for runs grouped by glob (uses metrics.jsonl; works for parallel games).

usage: python -m diagnostics.viz_curves <out.png> <label>=<glob> [...]
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COL = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def load(run):
    f = Path(run) / "metrics.jsonl"
    if not f.exists():
        f = sorted(Path(run).glob("training_history/*/metrics.jsonl"))[-1]
    L = [json.loads(l) for l in open(f)]
    ev = Path(run) / "eval.jsonl"  # checkpoint evaluations from diagnostics/eval_watch.py
    if ev.exists():
        L = [m for m in L if m["type"] != "eval"] + [json.loads(l) for l in open(ev)]
    return L, json.loads((Path(run) / "meta.json").read_text()) if (Path(run) / "meta.json").exists() else {}


def binned(x, y, edges):
    idx = np.digitize(x, edges) - 1
    return np.array([np.mean(y[idx == i]) if np.any(idx == i) else np.nan for i in range(len(edges) - 1)])


def main(out, groups):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    summary = {}
    random_line = None
    for gi, (label, pattern) in enumerate(groups):
        runs = sorted(r for r in glob.glob(pattern) if Path(r).is_dir())
        data = [load(r) for r in runs]
        if not data:
            continue
        c = COL[gi % len(COL)]
        max_f = min(max(m["frames"] for m in L if m["type"] == "episode") for L, _ in data)
        edges = np.linspace(0, max_f, 41)
        mids = (edges[1:] + edges[:-1]) / 2
        R, Ln, E = [], [], []
        for L, meta in data:
            ep = [m for m in L if m["type"] == "episode"]
            fr = np.array([m["frames"] for m in ep]); ret = np.array([m["return"] for m in ep]); ln = np.array([m["length"] for m in ep])
            R.append(binned(fr, ret, edges)); Ln.append(binned(fr, ln, edges))
            ev = [m for m in L if m["type"] == "eval"]
            ev = sorted((m for m in ev if m.get("frames") is not None), key=lambda m: m["frames"])
            E.append((np.array([m["frames"] for m in ev]), np.array([m["mean"] for m in ev])))
            if meta.get("random_baseline"):
                random_line = meta["random_baseline"][0]
            tr = [m for m in L if m["type"] == "train"]
            ax[1, 1].plot([m["frames"] for m in tr][::20], [m["loss/total"] for m in tr][::20], color=c, lw=0.6, alpha=0.6)
        R, Ln = np.array(R), np.array(Ln)
        ax[0, 1].plot(mids, np.nanmean(R, 0), color=c, lw=2, label=f"{label} (n={len(data)})")
        ax[0, 1].fill_between(mids, np.nanmin(R, 0), np.nanmax(R, 0), color=c, alpha=0.15)
        ax[1, 0].plot(mids, np.nanmean(Ln, 0), color=c, lw=2, label=label)
        n_ev = min(len(e[0]) for e in E)
        if n_ev == 0:
            continue
        EF, EM = E[0][0][:n_ev], np.array([e[1][:n_ev] for e in E])
        ax[0, 0].plot(EF, EM.mean(0), "o-", color=c, lw=2, label=f"{label} (n={len(data)})")
        ax[0, 0].fill_between(EF, EM.min(0), EM.max(0), color=c, alpha=0.15)
        summary[label] = dict(n=len(data), final_eval_per_seed=[round(float(v), 2) for v in EM[:, -1]],
                              final_eval_mean=float(EM[:, -1].mean()), frames=int(EF[-1]),
                              best_eval_per_seed=[round(float(v), 2) for v in EM.max(1)])
    for a in (ax[0, 0], ax[0, 1]):
        if random_line is not None:
            a.axhline(random_line, color="#C44E52", ls="--", lw=1, label="random policy")
        a.legend(fontsize=8)
    ax[0, 0].set_title("greedy evaluation return (mean; band = min-max over seeds)")
    ax[0, 1].set_title("training episode return (with exploration)")
    ax[1, 0].set_title("training episode length (steps)")
    ax[1, 1].set_title("training loss (total)"); ax[1, 1].set_yscale("log")
    for a in ax.ravel():
        a.set_xlabel("environment frames (agent steps)")
    fig.tight_layout()
    fig.savefig(out, dpi=115)
    Path(out).with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print("wrote", out)
    for k, v in summary.items():
        print(f"{k}: final eval per seed {v['final_eval_per_seed']} (mean {v['final_eval_mean']:.2f}) at {v['frames']} frames; best {v['best_eval_per_seed']}")


if __name__ == "__main__":
    main(sys.argv[1], [tuple(a.split("=", 1)) for a in sys.argv[2:]])
