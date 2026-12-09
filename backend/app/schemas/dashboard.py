from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DashboardOverviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generated_at: datetime
    corpus: dict[str, Any]
    analyses: dict[str, Any]
    activity: list[dict[str, Any]] = Field(max_length=50)
    limits: dict[str, int]
