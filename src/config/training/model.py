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
    batch_size: int = 1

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
