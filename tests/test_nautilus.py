"""Layer D must actually run, and must actually charge you for it.

Uses synthetic candles on purpose — the point is the plumbing and the cost
path, not market behaviour. Nothing here is evidence about any real pair.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.data.costs import DEFAULT_PAIRS, PairCosts  # noqa: E402
from fxbot.execution.nautilus_backtest import run_nautilus_backtest  # noqa: E402


@pytest.fixture
def synthetic_daily():
    rng = np.random.default_rng(11)
    idx = pd.date_range("2023-01-02", periods=250, freq="B", tz="UTC")
    close = pd.Series(1.05 + np.cumsum(rng.normal(0, 0.004, len(idx))), index=idx)
    open_ = close.shift(1).fillna(close.iloc[0])
    bars = pd.DataFrame(
        {
            "open": open_,
            "high": pd.concat([open_, close], axis=1).max(axis=1) + 0.002,
            "low": pd.concat([open_, close], axis=1).min(axis=1) - 0.002,
            "close": close,
            "volume": 1_000.0,
        },
        index=idx,
    )
    # Deliberately NOT shifted: run_nautilus_backtest applies the one-bar lag
    # itself, so the caller cannot forget it.
    positions = pd.Series(np.where(close.diff().fillna(0) > 0, 1.0, -1.0), index=idx)
    return bars, positions


def _commission_total(result):
    """Sum of per-currency commission amounts. Mixed-currency, so this is only a
    magnitude indicator, never a USD figure."""
    return sum(result["commissions_by_currency"].values())


def test_layer_d_runs_and_charges_costs(synthetic_daily):
    bars, targets = synthetic_daily
    result = run_nautilus_backtest(bars, targets, DEFAULT_PAIRS["EURUSD"])
    assert result["orders"] > 0
    assert result["fills"] > 0
    assert _commission_total(result) > 0
    assert np.isfinite(result["final_balance_usd"])


def test_flat_target_trades_nothing(synthetic_daily):
    bars, _ = synthetic_daily
    flat = pd.Series(0.0, index=bars.index)
    result = run_nautilus_backtest(bars, flat, DEFAULT_PAIRS["EURUSD"])
    assert result["orders"] == 0
    assert _commission_total(result) == 0.0
    assert result["net_pnl_usd"] == pytest.approx(0.0)


def test_desired_position_is_lagged_internally(synthetic_daily):
    """A constant 'always long' request must open exactly one position, after
    one bar of lag. If the lag is ever removed, order counts change."""
    bars, _ = synthetic_daily
    always_long = pd.Series(1.0, index=bars.index)
    result = run_nautilus_backtest(bars, always_long, PairCosts("TEST", 0.0, 0.0))
    # 2 = one entry plus the forced close in on_stop. More than 2 means the
    # target map is being rebuilt from unlagged data on every bar.
    assert result["orders"] == 2


def test_jpy_quote_does_not_rescale_pnl(synthetic_daily):
    """Guard against the bug that reported +1700%: a JPY-quoted price fed to a
    2-decimal-precision instrument reports nonsense."""
    bars, positions = synthetic_daily
    jpy_bars = bars.copy()
    jpy_bars[["open", "high", "low", "close"]] = jpy_bars[["open", "high", "low", "close"]] * 160.0
    result = run_nautilus_backtest(
        jpy_bars, positions, PairCosts("EURJPY", pip_size=0.01, spread_pips=2.0),
        base="EUR", quote="JPY",
    )
    pnl = result["final_balance_usd"] - 100_000.0
    # 1 lot of EUR at ~160 with ~0.4%/day vol over 250 days: P&L is bounded by
    # a few hundred thousand, not a multiple of the account.
    assert abs(pnl) < 1_000_000, f"EURJPY P&L of {pnl:.0f} implies a precision bug"
    assert _commission_total(result) > 0


def test_costs_reduce_final_balance(synthetic_daily):
    bars, targets = synthetic_daily
    free = run_nautilus_backtest(
        bars, targets, PairCosts("TEST", pip_size=0.0, spread_pips=0.0)
    )
    paid = run_nautilus_backtest(bars, targets, DEFAULT_PAIRS["EURUSD"])
    assert _commission_total(paid) > _commission_total(free)


def _positions(rows: list[tuple[str, str]]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-02", periods=len(rows), freq="B", tz="UTC")
    return pd.DataFrame({"realized_pnl": [pnl for pnl, _ in rows], "ts_closed": idx})


def _rate(code: str, value: float) -> pd.Series:
    idx = pd.date_range("2024-01-01", periods=10, freq="B", tz="UTC")
    return pd.Series([value] * len(idx), index=idx, name=code)


def test_converts_quote_currency_pnl_to_usd():
    from fxbot.execution.nautilus_backtest import convert_realized_pnl

    # The nautilus positions report hands realised P&L back as "<amount> <CCY>".
    pnl, by_ccy = convert_realized_pnl(_positions([("150000 JPY", "")]), _rate("JPY", 150.0))
    assert pnl == pytest.approx(1000.0)
    assert by_ccy == {"JPY": 150000.0}


def test_unconvertible_currency_is_none_not_zero():
    """The defect this exists to stop: a USD base account reports a flat balance
    for a JPY-quoted position, and 0.00 reads as 'the strategy did nothing'."""
    from fxbot.execution.nautilus_backtest import convert_realized_pnl

    pnl, by_ccy = convert_realized_pnl(_positions([("150000 JPY", "")]), None)
    assert pnl is None
    assert by_ccy == {"JPY": 150000.0}


def test_mixed_usd_and_quote_settlement_sums_correctly():
    from fxbot.execution.nautilus_backtest import convert_realized_pnl

    positions = pd.concat(
        [_positions([("500 USD", "")]), _positions([("300 CHF", "")])], ignore_index=True
    )
    pnl, by_ccy = convert_realized_pnl(positions, _rate("CHF", 0.9))
    assert pnl == pytest.approx(500.0 + 300.0 / 0.9)
    assert by_ccy == {"USD": 500.0, "CHF": 300.0}


def test_unparsable_pnl_is_flagged_not_dropped():
    from fxbot.execution.nautilus_backtest import convert_realized_pnl

    pnl, _ = convert_realized_pnl(_positions([("not-a-number JPY", "")]), _rate("JPY", 150.0))
    assert pnl is None
