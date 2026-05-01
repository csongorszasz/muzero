from ...base import StrictConfigModel


class ProgramTrainedStatsConfig(StrictConfigModel):
    frames: int = 0
    mean_reward: float = 0.0
