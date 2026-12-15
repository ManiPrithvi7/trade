"""Layer A thesis contract.

A thesis is only worth logging if it can be *resolved* without judgement.
`invalidation_level` and `horizon_days` exist for that reason: they turn a
paragraph of model prose into a binary outcome, which is what makes the Brier
score in `calibration.py` computable.

A thesis with no invalidation level is not a thesis. Reject it.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Direction = Literal["long", "short", "flat"]


class Thesis(BaseModel):
    pair: str = Field(min_length=3, max_length=10)
    direction: Direction
    # Probability the thesis is correct at horizon, not "confidence in vibes".
    probability: float = Field(ge=0.0, le=1.0)
    invalidation_level: float = Field(
        gt=0, description="Price at which the thesis is wrong, irrespective of time."
    )
    target_level: float = Field(gt=0)
    horizon_days: int = Field(ge=1, le=90)
    rationale: str = Field(min_length=40)
    features: dict[str, float] = Field(default_factory=dict)
    model: str = ""
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @model_validator(mode="after")
    def _levels_are_coherent(self) -> "Thesis":
        if self.direction == "long" and self.invalidation_level >= self.target_level:
            raise ValueError("long thesis: invalidation must sit below target")
        if self.direction == "short" and self.invalidation_level <= self.target_level:
            raise ValueError("short thesis: invalidation must sit above target")
        return self

    @property
    def resolves_by(self) -> datetime:
        return self.created_at + timedelta(days=self.horizon_days)


Resolution = Literal["hit", "invalidated", "expired"]


class Outcome(BaseModel):
    thesis: Thesis
    resolved_at: datetime
    resolution: Resolution
    price_at_resolution: float
    # The event scored by the Brier calculation.
    binary_outcome: int = Field(ge=0, le=1)
