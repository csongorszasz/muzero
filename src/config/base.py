from pydantic import BaseModel, ConfigDict


class StrictConfigModel(BaseModel):
    """Base model for strict config validation."""

    model_config = ConfigDict(extra="forbid")
