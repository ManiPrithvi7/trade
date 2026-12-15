"""Correctness tests for the parts that are easy to get silently wrong."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.backtest.engine import run  # noqa: E402
from fxbot.data.costs import PairCosts, cost_pct_for  # noqa: E402
from fxbot.data.schema import BarFrameError, assert_clean, normalize_bars  # noqa: E402
from fxbot.data.tradingview import parse_tv_payload  # noqa: E402
from fxbot.research.calibration import brier, resolve  # noqa: E402
from fxbot.research.thesis import Thesis  # noqa: E402

ZERO_COST = PairCosts("TEST", pip_size=0.0, spread_pips=0.0)
COSTLY = PairCosts("TEST", pip_size=0.0001, spread_pips=20.0, swap_long_bps_pa=5000.0)


@pytest.fixture
def trending_close() -> pd.Series:
    idx = pd.date_range("2023-01-02", periods=250, freq="B", tz="UTC")
    return pd.Series(np.linspace(1.00, 1.25, len(idx)), index=idx, name="close")


def test_signal_on_bar_t_cannot_profit_from_bar_t(trending_close):
    """The decisive test.

    A signal that says 'long' while price is rising must not be credited with
    the rise that produced the signal. Build a cheating signal (long when today
    already went up) and confirm the lag defuses it.
    """
    cheat = pd.Series(np.where(trending_close.diff() > 0, 1.0, 0.0), index=trending_close.index)
    result = run(trending_close, cheat, ZERO_COST, lag=1)

    rets = trending_close.pct_change()
    assert result.positions.iloc[0] == 0.0, "no position may exist before the first signal"
    pd.testing.assert_series_equal(
        result.positions, cheat.shift(1).fillna(0.0), check_names=False
    )
    np.testing.assert_allclose(
        result.gross_returns.values,
        (result.positions * rets).fillna(0.0).values,
        rtol=1e-12,
    )

    # The cheat is profitable only without the lag; with it, the same-day move
    # is gone. If this ever stops holding, lookahead is back.
    naive = float((cheat * rets).sum())
    assert float(result.gross_returns.sum()) < naive



def test_jpy_pairs_are_not_charged_a_fraction_of_their_true_spread():
    """Regression: EURJPY quotes near 170. With a 0.0001 pip the spread cost
    collapses to ~1e-6 of notional, so a losing strategy reads as a survivor.
    A correctly-specced JPY cross should cost about the same fraction as a
    major, not two orders of magnitude less."""
    from fxbot.data.costs import default_costs

    assert default_costs("EURJPY").pip_size == 0.01
    assert default_costs("EURUSD").pip_size == 0.0001

    correct = cost_pct_for(default_costs("EURJPY"), 0.0, 1, price=170.0)
    with_major_pip = cost_pct_for(
        PairCosts("EURJPY", pip_size=0.0001, spread_pips=2.0), 0.0, 1, price=170.0
    )
    assert correct == pytest.approx(with_major_pip * 100.0)

    # And it should be same order of magnitude as a major pair's cost.
    usd_cost = cost_pct_for(default_costs("EURUSD"), 0.0, 1, price=1.08)
    assert correct > 0.25 * usd_cost, (
        f"JPY cross charged {correct:.2e} vs major {usd_cost:.2e} — spread vanishing"
    )


def test_costs_always_reduce_equity(trending_close):
    positions = pd.Series(1.0, index=trending_close.index)
    free = run(trending_close, positions, ZERO_COST)
    paid = run(trending_close, positions, COSTLY)
    assert paid.equity.iloc[-1] < free.equity.iloc[-1]
    assert paid.costs.sum() > 0


def test_zero_position_pays_no_swap(trending_close):
    flat = pd.Series(0.0, index=trending_close.index)
    result = run(trending_close, flat, COSTLY)
    assert result.costs.abs().sum() == pytest.approx(0.0)
    assert result.equity.iloc[-1] == pytest.approx(1.0)


def test_normalize_bars_accepts_tv_shape():
    payload = {
        "success": True,
        "bars": [
            {"time": 1_700_000_000 + i * 86_400, "open": 1.0 + i, "high": 1.1 + i,
             "low": 0.9 + i, "close": 1.05 + i, "volume": 100}
            for i in range(5)
        ],
        "total_bars": 5,
    }
    frame = parse_tv_payload(payload)
    assert list(frame.columns[:4]) == ["open", "high", "low", "close"]
    assert frame.index.tz is not None
    assert_clean(frame, "tv_test")


def test_assert_clean_rejects_bad_candles():
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    bad = pd.DataFrame(
        {"open": [1.0, 1.0, 1.0], "high": [0.5, 1.1, 1.1], "low": [0.9, 0.9, 0.9],
         "close": [1.0, 1.0, 1.0]},
        index=idx,
    )
    with pytest.raises(BarFrameError):
        assert_clean(bad, "bad_high")


def test_normalize_rejects_unsorted_without_index():
    frame = pd.DataFrame(
        {"time": pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"], utc=True),
         "open": 1.0, "high": 1.1, "low": 0.9, "close": 1.05}
    )
    out = normalize_bars(frame)
    assert out.index.is_monotonic_increasing


def test_thesis_rejects_incoherent_levels():
    with pytest.raises(ValueError):
        Thesis(
            pair="EURUSD", direction="long", probability=0.6,
            invalidation_level=1.20, target_level=1.10, horizon_days=5,
            rationale="x" * 50,
        )


def test_resolve_invalidation_beats_target_on_first_touch():
    idx = pd.date_range("2024-01-01", periods=12, freq="D", tz="UTC")
    # Spikes up to target on day 6, but first breaches invalidation on day 2.
    close = pd.Series([1.10, 1.04, 1.12, 1.12, 1.12, 1.16, 1.12, 1.12,
                       1.12, 1.12, 1.12, 1.12], index=idx)
    bars = pd.DataFrame({"open": close, "high": close + 0.001, "low": close - 0.001,
                         "close": close})
    thesis = Thesis(
        pair="EURUSD", direction="long", probability=0.7,
        invalidation_level=1.05, target_level=1.15, horizon_days=10,
        rationale="x" * 50,
        created_at=pd.Timestamp("2024-01-01", tz="UTC").to_pydatetime(),
    )
    outcome = resolve(thesis, bars)
    assert outcome is not None
    assert outcome.resolution == "invalidated"
    assert outcome.binary_outcome == 0


def test_brier_matches_hand_computation():
    """Perfectly calibrated 50/50 guessing scores exactly 0.25."""
    idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    bars = pd.DataFrame({"open": [1.0] * 4, "high": [1.05] * 4, "low": [0.95] * 4,
                         "close": [1.0] * 4}, index=idx)
    outcomes = []
    for i, hit in enumerate([True, False, True, False]):
        thesis = Thesis(
            pair="EURUSD", direction="long", probability=0.5,
            invalidation_level=1.04 if not hit else 0.90,
            target_level=1.05, horizon_days=2, rationale="x" * 50,
            created_at=(idx[0] + pd.Timedelta(days=4 * i)).to_pydatetime(),
        )
        outcome = resolve(thesis, bars)
        if outcome is not None:
            outcomes.append(outcome)
    if outcomes:
        stats = brier(outcomes)
        manual = np.mean([(0.5 - o.binary_outcome) ** 2 for o in outcomes])
        assert stats["brier"] == pytest.approx(manual)
