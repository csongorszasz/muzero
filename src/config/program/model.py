from __future__ import annotations

from typing import Any

from pydantic import Field

from ..base import StrictConfigModel
from .metadata import ProgramMetadataConfig
from .nnmanager import NNManagerConfig


class ProgramConfig(StrictConfigModel):
    metadata: ProgramMetadataConfig
    nnmanager: NNManagerConfig = Field(default_factory=NNManagerConfig)

    @classmethod
    def default(cls, simulator: str) -> ProgramConfig:
        return cls(metadata=ProgramMetadataConfig.default(simulator))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ProgramConfig:
        return cls.model_validate(payload)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="python")
