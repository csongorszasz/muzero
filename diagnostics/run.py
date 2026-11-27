"""Run the repo's MuZero, unmodified, on a trivial environment.

Same call sequence as `main.py create` + `main.py train`, with look_back/grayscale set in program.yaml.

usage: python -m diagnostics.run --env RepeatBandit --config diagnostics/configs/bandit.yaml --seed 0
       [--patch qreward rng ...] [--no-probe] [--tag name]
"""
import argparse
import contextlib
import json
import os
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import src  # noqa: E402  (repo package; imports all modules)
from src.program import Program  # noqa: E402
from src.config import TrainingConfig, ProgramConfig  # noqa: E402
from src.config.io import dump_yaml_dict  # noqa: E402

from diagnostics import envs, probes, patches, accelerate  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=["RepeatBandit", "Catch", "MinAtarBreakout"])
    ap.add_argument("--look-back", type=int, default=0)
    ap.add_argument("--init-weights", default=None, help="continue from these weights (a weights directory of an earlier run)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patch", nargs="*", default=[])
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--eager", action="store_true", help="do not jit network forward passes")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="diagnostics/runs")
    ap.add_argument("--nn", nargs="*", default=[], help="NNManagerConfig overrides, e.g. learning_rate=1e-3 bn_momentum=0.9")
    args = ap.parse_args(argv)

    np.random.seed(args.seed)  # EpisodeBuffer / Episode sampling use the global numpy RNG
    from src.simworld.simworld import SimWorld
    world_cls = getattr(envs, args.env, None) or SimWorld.registry[args.env]
    world_cls.seed = args.seed
    cfg = TrainingConfig.from_yaml(args.config)

    if not args.eager:
        accelerate.install()
    rec = None
    if not args.no_probe:
        rec = probes.Recorder()
        probes.install(rec)
        probes.install_episode_marker(rec, world_cls)
    patches.apply(args.patch, dict(seed=args.seed, discount=cfg.discount, world_cls=world_cls))

    name = args.tag or f"{args.env.lower()}-s{args.seed}" + ("-" + "+".join(args.patch) if args.patch else "")
    run_root = Path(args.out) / f"{name}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    run_root.mkdir(parents=True, exist_ok=False)

    # == `main.py create`, then edit program.yaml (look_back, grayscale, seed)
    pc = ProgramConfig.default(simulator=args.env)
    pc.metadata.grayscale = True
    pc.nnmanager.look_back = args.look_back
    pc.nnmanager.rng_seed = args.seed
    if args.init_weights:
        w = Path(args.init_weights).resolve()
        pc.nnmanager.representation = str(w / "representation.params")
        pc.nnmanager.dynamics = str(w / "dynamics.params")
        pc.nnmanager.prediction = str(w / "prediction.params")
    for kv in args.nn:
        k, v = kv.split("=", 1)
        import yaml
        setattr(pc.nnmanager, k, yaml.safe_load(v))  # yaml typing: 1e-3 -> float, 200000 -> int, null -> None
    program_path = run_root / "program.yaml"
    dump_yaml_dict(program_path, pc.to_dict())

    # == `main.py train`
    program = Program.from_yaml(program_path)
    run_dir = program.create_training_run_snapshot(program_path.parent, cfg)

    t0 = time.time()
    with open(run_root / "stdout.log", "w") as log, contextlib.redirect_stdout(log):
        program.train(cfg)
    elapsed = time.time() - t0

    import shutil
    if (Path(run_dir) / "metrics.jsonl").exists():
        shutil.copy(Path(run_dir) / "metrics.jsonl", run_root / "metrics.jsonl")
    meta = dict(env=args.env, seed=args.seed, patches=args.patch, eager=args.eager, config=cfg.to_dict(), seconds=elapsed,
                init_weights=args.init_weights,
                nn=pc.nnmanager.to_dict() if hasattr(pc.nnmanager, "to_dict") else pc.nnmanager.model_dump(),
                run_dir=str(run_dir))
    if hasattr(world_cls, "core_cls"):
        meta.update(random_baseline=envs.random_baseline(world_cls), optimal=envs.optimal_return(world_cls))
    else:
        probe_world = world_cls.load(args.env, False, True).clone(999_999)
        meta.update(random_baseline=envs.world_random_baseline(probe_world, max_steps=cfg.episode_steps), optimal=None)
    (run_root / "meta.json").write_text(json.dumps(meta, indent=2))
    if rec is not None:
        with open(run_root / "probe.pkl", "wb") as f:
            pickle.dump(dict(meta=meta, **rec.dump()), f)
    print(f"{run_root}  ({elapsed:.1f}s)")
    return run_root


if __name__ == "__main__":
    main()
