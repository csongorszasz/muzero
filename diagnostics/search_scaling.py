"""Demo: the same trained network plays better with more search (no retraining).

For each run (seed) and each selected checkpoint, the greedy agent (no exploration noise, most-visited action)
is evaluated with n simulations per move, n in SIMS. n = 0 means acting on the policy network's prior alone.
All n use identical evaluation episodes (fresh, identically seeded environment copies).

usage: JAX_PLATFORMS=cpu python -m diagnostics.search_scaling <out_prefix> <episodes> <run_dir> [<run_dir> ...]
       [--sims 0,1,2,4,8,16,32,64] [--checkpoints early,final] [--final-label name]
       python -m diagnostics.search_scaling <out_prefix> 0 x --merge a.json b.json   # combine result files
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import jax

from diagnostics.agent import load_agent, checkpoints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_prefix")
    ap.add_argument("episodes", type=int)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--sims", default="0,1,2,4,8,16,32,64")
    ap.add_argument("--checkpoints", default="early,final")
    ap.add_argument("--final-label", default="final", help="label used for the run's final weights")
    ap.add_argument("--merge", nargs="*", default=None, help="instead of evaluating: merge these result .json files into one plot")
    args = ap.parse_args()
    if args.merge:
        outs = [json.loads(Path(f).read_text()) for f in args.merge]
        merged = dict(outs[0])
        merged["results"] = {}
        for o in outs:  # pool seeds: same label and n -> concatenate the per-run entries
            for label, per_n in o["results"].items():
                for n_sims, entries in per_n.items():
                    merged["results"].setdefault(label, {}).setdefault(n_sims, []).extend(entries)
        Path(args.out_prefix + ".json").write_text(json.dumps(merged, indent=1))
        plot(merged, args.out_prefix + ".png")
        return
    sims = [int(s) for s in args.sims.split(",")]
    results = {}
    for run in args.runs:
        cps = checkpoints(run)
        numbered = sorted(k for k in cps if k != "final")
        chosen = {}
        for name in args.checkpoints.split(","):
            if name == "final":
                chosen[args.final_label] = cps["final"]
            elif name == "early" and numbered:
                chosen[f"early (update {numbered[0]})"] = cps[numbered[0]]
            elif name.isdigit() and int(name) in cps:
                chosen[f"update {name}"] = cps[int(name)]
        for label, wdir in chosen.items():
            for n in sims:
                rl, cfg, meta = load_agent(run, wdir)  # fresh eval worlds -> identical episodes for every n
                t0 = time.time()
                returns = rl.evaluate(args.episodes, n, cfg.episode_steps, cfg.max_search_depth, cfg.discount, jax.random.key(0))
                results.setdefault(label.split(" (")[0] if label.startswith("early") else label, {}).setdefault(str(n), []).append(
                    dict(run=str(run), seed=meta["seed"], checkpoint=label, mean=float(np.mean(returns)), returns=returns))
                print(f"{Path(run).name:32s} {label:22s} sims={n:3d}: mean return {np.mean(returns):7.3f}  ({time.time() - t0:.0f}s)", flush=True)
    out = dict(env=meta["env"], random_baseline=meta.get("random_baseline"), optimal=meta.get("optimal"), sims=sims,
               episodes=args.episodes, results=results)
    Path(args.out_prefix + ".json").write_text(json.dumps(out, indent=1))
    plot(out, args.out_prefix + ".png")


def plot(out, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"early": "#DD8452", "final": "#4C72B0"}
    palette = ["#4C72B0", "#DD8452", "#55A868", "#8172B3"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.array(out["sims"], dtype=float)
    xp = np.where(x == 0, 0.5, x)  # place n=0 at 0.5 on the log axis
    for label, per_n in out["results"].items():
        M = np.array([[r["mean"] for r in per_n[str(n)]] for n in out["sims"]])  # (n_sims, seeds)
        c = cols.get(label, palette[list(out["results"]).index(label) % len(palette)])
        ax.plot(xp, M.mean(1), "o-", color=c, lw=2, label=f"{label} network (mean of {M.shape[1]} seeds)")
        ax.fill_between(xp, M.min(1), M.max(1), color=c, alpha=0.15)
    if out.get("random_baseline"):
        ax.axhline(out["random_baseline"][0], color="#C44E52", ls="--", lw=1, label="random policy")
    if out.get("optimal") is not None:
        ax.axhline(out["optimal"], color="#55A868", ls="--", lw=1, label="optimal")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xp)
    ax.set_xticklabels(["0\n(prior only)" if n == 0 else str(n) for n in out["sims"]])
    ax.set_xlabel("simulations per move at test time (same network, no retraining)\n"
                  "(with 1-2 simulations pUCT's exploration term √N·P is 0 at the first simulation, so ties go to action 0)", fontsize=8)
    ax.set_ylabel(f"greedy return ({out['episodes']} episodes per seed)")
    ax.set_title(f"{out['env']}: planning with the learned model")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    print("wrote", png)


if __name__ == "__main__":
    main()
