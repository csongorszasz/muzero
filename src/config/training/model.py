from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field

from ..base import StrictConfigModel
from ..io import dump_yaml_dict, load_yaml_dict


class TrainingConfig(StrictConfigModel):
    seed: int = 0
    episodes: int = 1
    episode_steps: int = 10
    training_interval: int = 1
    prioritized_sampling: bool = False
    roll_ahead: int = 5
    mcts_searches: int = 10
    max_search_depth: int = 10
    discount: float = 0.997
    td_steps: int = 10  # n of the n-step value target: sum of n discounted rewards + discounted bootstrap value
    updates_per_round: int = 1  # batched gradient updates per training round
    # visit-count temperature for action selection during training: list of [progress_fraction, T];
    # T applies while (episode / episodes) < progress_fraction. None = always 1.0 (sample proportional to visits)
    temperature_schedule: list[list[float]] | None = None
    eval_interval: int = 0  # greedy evaluation every this many episodes (0 = never)
    eval_episodes: int = 10
    eval_searches: int | None = None  # simulations per step during evaluation (None = mcts_searches)
    batch_size: int = 1
    n_envs: int = 1  # games played in parallel (lock-step, batched network calls in the search)
    train_every_steps: int = 0  # >0: train every this many environment steps (summed over games) instead of per episode
    replay_capacity_steps: int | None = None  # drop the oldest episodes beyond this many stored steps (None = unbounded)
    max_frames: int | None = None  # also stop after this many environment steps (summed over games)
    eval_every_frames: int = 0  # >0: greedy evaluation every this many environment steps (in addition to eval_interval)
    checkpoint_every_updates: int = 0  # >0: also keep a copy of the weights every this many updates (checkpoints/<n>/)

    @classmethod
    def default(cls) -> TrainingConfig:
        return cls()

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TrainingConfig:
        return cls.model_validate(payload)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="python")

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainingConfig:
        return cls.from_dict(load_yaml_dict(path))

    def to_yaml(self, path: str | Path) -> None:
        dump_yaml_dict(path, self.to_dict())
