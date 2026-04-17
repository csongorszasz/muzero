from ...base import StrictConfigModel


class ProgramTrainedStatsConfig(StrictConfigModel):
    episodes: int = 0
    seconds: float = 0.0
