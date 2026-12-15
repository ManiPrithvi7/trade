"""Forecast logging and calibration.

The only question this answers: when the model says 70%, does it happen 70% of
the time? If it does not, no amount of agent architecture makes the signals
worth trading.

Resolution is mechanical, not editorial. Between the thesis date and its
horizon, whichever barrier the price touches FIRST decides the outcome:
invalidation -> 0, target -> 1. Neither touched -> decided on the sign of the
realised move at expiry.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fxbot.config import ROOT
from fxbot.research.thesis import Outcome, Thesis

LEDGER = ROOT / "data" / "theses.jsonl"


def log_thesis(thesis: Thesis, ledger: Path = LEDGER) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as fh:
        fh.write(json.dumps(thesis.model_dump(mode="json"), sort_keys=True) + "\n")


def load_theses(ledger: Path = LEDGER) -> list[Thesis]:
    if not ledger.exists():
        return []
    return [
        Thesis.model_validate(line)
        for line in ledger.read_text().splitlines()
        if line.strip()
    ]


def resolve(thesis: Thesis, bars: pd.DataFrame) -> Outcome | None:
    """Return None while the thesis is still inside its horizon."""
    start = thesis.created_at
    end = thesis.resolves_by
    window = bars.loc[(bars.index > start) & (bars.index <= end)]

    if bars.index.max() < start + pd.Timedelta(days=thesis.horizon_days):
        return None  # still live; do not score a forecast that has not resolved

    if thesis.direction == "long":
        first_inv = window.index[window["low"] <= thesis.invalidation_level]
        first_tgt = window.index[window["high"] >= thesis.target_level]
    else:
        first_inv = window.index[window["high"] >= thesis.invalidation_level]
        first_tgt = window.index[window["low"] <= thesis.target_level]

    if len(first_inv) and (not len(first_tgt) or first_inv[0] <= first_tgt[0]):
        return _outcome(thesis, "invalidated", 0, float(bars.loc[first_inv[0], "close"]))
    if len(first_tgt):
        return _outcome(thesis, "hit", 1, float(bars.loc[first_tgt[0], "close"]))

    last_close = float(window["close"].iloc[-1]) if not window.empty else float(
        bars.loc[bars.index[bars.index <= end][-1], "close"]
    )
    first_close = float(window["close"].iloc[0]) if not window.empty else last_close
    moved_right = last_close > first_close if thesis.direction == "long" else last_close < first_close
    return _outcome(thesis, "expired", int(moved_right), last_close)


def _outcome(thesis: Thesis, resolution: str, binary: int, price: float) -> Outcome:
    return Outcome(
        thesis=thesis,
        resolved_at=pd.Timestamp.now("UTC").to_pydatetime(),
        resolution=resolution,  # type: ignore[arg-type]
        price_at_resolution=price,
        binary_outcome=binary,
    )


def brier(outcomes: list[Outcome]) -> dict[str, float]:
    """Mean Brier score. Lower is better. 0.25 == always guessing 50/50."""
    if not outcomes:
        return {"n": 0.0, "brier": float("nan")}
    preds = np.array([o.thesis.probability for o in outcomes], dtype=float)
    actual = np.array([o.binary_outcome for o in outcomes], dtype=float)
    return {
        "n": float(len(outcomes)),
        "brier": float(np.mean((preds - actual) ** 2)),
        # Skill vs the 50/50 baseline. Negative means the model is worse than
        # not having an opinion at all.
        "vs_baseline": float(np.mean((preds - actual) ** 2) - 0.25),
        "mean_predicted": float(preds.mean()),
        "realized_rate": float(actual.mean()),
    }


def reliability_table(outcomes: list[Outcome], bins: int = 5) -> pd.DataFrame:
    """Predicted vs realised, bucketed. A model is *calibrated* when the two
    columns are close, regardless of whether it is profitable."""
    if not outcomes:
        return pd.DataFrame(columns=["bin", "n", "mean_predicted", "realized_rate"])
    preds = pd.Series([o.thesis.probability for o in outcomes])
    actual = pd.Series([o.binary_outcome for o in outcomes])
    labels = pd.cut(preds, bins, include_lowest=True)
    grouped = pd.DataFrame({"label": labels, "p": preds, "a": actual}).groupby(
        "label", observed=True
    )
    table = grouped.agg(n=("p", "size"), mean_predicted=("p", "mean"), realized_rate=("a", "mean"))
    return table.reset_index()
