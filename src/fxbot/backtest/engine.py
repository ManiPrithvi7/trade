"""Cost-aware daily backtest.

Two things this does that a naive `signal * returns` does not:

1. **Lookahead.** A signal computed from the close of bar t cannot be held at
   bar t. Positions are lagged one bar unconditionally here, so a caller
   cannot forget.
2. **Swap.** vectorbt's `fees` is a flat per-trade charge and cannot express a
   nightly rollover that depends on days held, so the cost ledger is computed
   explicitly and then handed to vectorbt as a net return series.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fxbot.data.costs import PairCosts, cost_pct_for


@dataclass
class BacktestResult:
    returns: pd.Series
    equity: pd.Series
    positions: pd.Series
    costs: pd.Series
    gross_returns: pd.Series
    stats: pd.Series | None = None

    def summary(self) -> dict[str, float]:
        r = self.returns.dropna()
        if r.empty or r.std(ddof=0) == 0:
            sharpe = float("nan")
        else:
            sharpe = float(r.mean() / r.std(ddof=0) * np.sqrt(252.0))
        curve = (1.0 + r).cumprod()
        dd = float((curve / curve.cummax() - 1.0).min())
        return {
            "n_days": int(len(r)),
            "total_return": float(curve.iloc[-1] - 1.0) if len(curve) else float("nan"),
            "sharpe_daily_annualised": sharpe,
            "max_drawdown": dd,
            "trades": int((self.positions.diff().abs() > 1e-9).sum()),
            "cost_drag_total": float(self.costs.sum()),
            "time_in_market": float((self.positions.abs() > 1e-9).mean()),
        }


def run(
    close: pd.Series,
    desired_positions: pd.Series,
    costs: PairCosts,
    *,
    leverage: pd.Series | None = None,
    lag: int = 1,
) -> BacktestResult:
    """`desired_positions` uses the convention documented in signals.library:
    +1 long, -1 short, 0 flat. `leverage` optionally scales position size."""
    aligned = desired_positions.reindex(close.index).fillna(0.0)
    held = aligned.shift(lag).fillna(0.0)
    if leverage is not None:
        held = held * leverage.reindex(close.index).fillna(1.0).shift(lag).fillna(0.0)

    gross = held * close.pct_change().fillna(0.0)

    # Entry/exit cost, charged on the size that actually changes. cost_pct_for
    # returns a full round trip, so a per-side charge is half of it.
    price = close.reindex(close.index)
    half_spread = np.array(
        [cost_pct_for(costs, 0.0, 1, p) / 2.0 for p in price]
    )
    turnover = held.diff().abs().fillna(held.abs())
    spread_cost = turnover * half_spread

    daily_swap = np.where(
        held.values >= 0,
        costs.swap_pct(1.0, +1),
        costs.swap_pct(1.0, -1),
    ) * held.abs().values

    total_cost = pd.Series(spread_cost + daily_swap, index=close.index)
    net = (gross - total_cost).rename("net_return")

    equity = (1.0 + net.fillna(0.0)).cumprod()
    return BacktestResult(
        returns=net, equity=equity, positions=held,
        costs=pd.Series(total_cost, index=close.index), gross_returns=gross,
    )
