"""Inputs accepted by the API."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DeliveryRunsChange(Change):
    type: Literal["delivery_runs"]
    delivery_index: int = Field(ge=1, strict=True, description="One-based index including illegal deliveries")
    runs: Literal[0, 1, 2, 3, 4, 6]


class DeliveryWicketChange(Change):
    type: Literal["delivery_wicket"]
    delivery_index: int = Field(ge=1, strict=True)
    incoming_batter: str = Field(min_length=1)


class NextOverBowlerChange(Change):
    type: Literal["next_over_bowler"]
    bowler: str = Field(min_length=1)


SimulationChange = Annotated[
    DeliveryRunsChange | DeliveryWicketChange | NextOverBowlerChange,
    Field(discriminator="type"),
]


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match_id: str = Field(min_length=1)
    from_innings: Literal[1, 2] = 2
    from_over: int | None = Field(
        default=None, ge=0, le=20,
        description="Completed overs; defaults to 6. Omit for a delivery edit.",
    )
    num_sims: int = Field(default=20, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=2**63 - 1)
    change: SimulationChange | None = None

    @model_validator(mode="after")
    def check_checkpoint(self):
        if isinstance(self.change, (DeliveryRunsChange, DeliveryWicketChange)) and self.from_over is not None:
            raise ValueError("Omit from_over for delivery edits; delivery_index defines the checkpoint")
        if isinstance(self.change, NextOverBowlerChange) and self.from_over is None:
            raise ValueError("from_over is required for a next-over bowling change")
        return self
