from __future__ import annotations

from datetime import datetime, timezone

from pydantic import Field

from ...base import StrictConfigModel
from .trained import ProgramTrainedStatsConfig


class ProgramMetadataConfig(StrictConfigModel):
    created: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    simulator: str = Field()
    full_action_space: bool = Field(default=False)
    grayscale: bool = Field(default=False)
    trained: ProgramTrainedStatsConfig = Field(default_factory=ProgramTrainedStatsConfig)

    @classmethod
    def default(cls, simulator: str) -> ProgramMetadataConfig:
        return cls(simulator=simulator)      