"""Inputs accepted by the API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match_id: str = Field(min_length=1)
    from_innings: Literal[1, 2] = 2
    from_over: int = Field(default=6, ge=0, le=20, description="Completed overs at the checkpoint")
    num_sims: int = Field(default=20, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=2**63 - 1)
