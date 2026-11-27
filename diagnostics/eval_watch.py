"""Evaluate a training run's checkpoints in a separate process, so evaluation never stalls training.

Polls <run_dir>/training_history/<n>/checkpoints/ and, for every new checkpoint, runs greedy evaluation
(RlManager.evaluate: no noise, most-visited action) and appends a record to <run_dir>/eval.jsonl:
  {"type": "eval", "update": u, "frames": f, "episodes": E, "searches": n, "mean": ..., "returns": [...], "lengths": [...]}
Stops after the run has finished (meta.json written) and every checkpoint is evaluated, or after --idle-exit seconds.

usage: JAX_PLATFORMS=cpu python -m diagnostics.eval_watch <run_dir> [--episodes 30] [--sims 16] [--max-steps 5000] [--poll 30]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import jax

from diagnostics.agent import load_agent, run_paths


def checkpoint_frames(hist):
    out = {}
    f = hist / "metrics.jsonl"
    if f.exists():
        for line in open(f):
            m = json.loads(line)
            if m.get("type") == "checkpoint":
                out[m["update"]] = m["frames"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--sims", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--poll", type=int, default=30)
    ap.add_argument("--idle-exit", type=int, default=6 * 3600)
    args = ap.parse_args()
    run_root = Path(args.run)
    out = run_root / "eval.jsonl"
    done = {json.loads(l)["update"] for l in open(out)} if out.exists() else set()
    idle_since = time.time()
    while True:
        _, hist = run_paths(run_root)
        cp_dir = hist / "checkpoints"
        pending = sorted(int(d.name) for d in cp_dir.iterdir() if d.is_dir() and int(d.name) not in done) if cp_dir.exists() else []
        # a checkpoint directory is complete once all three parameter files exist
        pending = [u for u in pending if all((cp_dir / str(u) / f"{m}.params").exists() for m in ("representation", "dynamics", "prediction"))]
        if not pending:
            if (run_root / "meta.json").exists() or time.time() - idle_since > args.idle_exit:
                break
            time.sleep(args.poll)
            continue
        u = pending[0]
        time.sleep(2)  # let the writer finish the files
        rl, cfg, meta = load_agent(run_root, cp_dir / str(u))
        sims = args.sims if args.sims is not None else cfg.mcts_searches
        max_steps = args.max_steps if args.max_steps is not None else cfg.episode_steps
        t0 = time.time()
        returns, trajs = rl.evaluate(args.episodes, sims, max_steps, cfg.max_search_depth, cfg.discount, jax.random.key(u), record=True)
        rec = dict(type="eval", update=u, frames=checkpoint_frames(hist).get(u), episodes=args.episodes, searches=sims,
                   max_steps=max_steps, mean=float(np.mean(returns)), std=float(np.std(returns)), returns=returns,
                   lengths=[len(t["actions"]) for t in trajs], capped=int(sum(len(t["actions"]) >= max_steps for t in trajs)),
                   seconds=time.time() - t0, wall=time.time())
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        done.add(u)
        idle_since = time.time()
        print(f"update {u} (frames {rec['frames']}): mean {rec['mean']:.2f} ± {rec['std']:.2f}, "
              f"mean length {np.mean(rec['lengths']):.0f}, capped {rec['capped']}, {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
