"""Load a trained agent (world + networks) from a harness run directory, for evaluation-only scripts."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src  # noqa: E402,F401
from src.config import ProgramConfig, TrainingConfig  # noqa: E402
from src.config.io import load_yaml_dict  # noqa: E402
from src.simworld.simworld import SimWorld  # noqa: E402
from src.abstractstatemanager.abstractstatemanager import AbstractStateManager  # noqa: E402
from src.rlmanager import RlManager  # noqa: E402
from diagnostics import envs  # noqa: E402


def run_paths(run_root):
    run_root = Path(run_root)
    hist = sorted((run_root / "training_history").iterdir(), key=lambda p: int(p.name))[-1]
    return run_root, hist


def checkpoints(run_root):
    """{update_number: weights_dir} for the periodic checkpoints, plus 'final'."""
    run_root, hist = run_paths(run_root)
    out = {}
    if (hist / "checkpoints").exists():
        for d in (hist / "checkpoints").iterdir():
            out[int(d.name)] = d
    out["final"] = hist / "weights"
    return out


def load_agent(run_root, weights_dir, world_seed=10_000):
    """Returns (RlManager, TrainingConfig, meta). The world is seeded independently of training."""
    run_root, hist = run_paths(run_root)
    if (run_root / "meta.json").exists():
        meta = json.loads((run_root / "meta.json").read_text())
    else:  # run still in progress: meta.json is written at the end of training
        meta = dict(env=load_yaml_dict(run_root / "program.yaml")["metadata"]["simulator"], seed=None)
    cfg = TrainingConfig.from_yaml(hist / "training.yaml")
    pc = ProgramConfig.from_dict(load_yaml_dict(run_root / "program.yaml"))
    w = Path(weights_dir)
    nn = pc.nnmanager.model_copy(update=dict(representation=str(w / "representation.params"),
                                             dynamics=str(w / "dynamics.params"), prediction=str(w / "prediction.params")))
    world_cls = getattr(envs, meta["env"], None) or SimWorld.registry[meta["env"]]
    world_cls.seed = world_seed
    world = world_cls(False, True)
    asm = AbstractStateManager(world.get_env_type(), world.get_action_space_size(), True, nn)
    return RlManager(world, asm), cfg, meta
