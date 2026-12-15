"""Run baseline FX signals gross vs net of costs.

    uv run python scripts/run_baselines.py

The comparison that matters is the `gross` and `net` Sharpe next to each other.
If a strategy is positive gross and negative net, it is not a strategy, it is
a spread-payment machine.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.backtest.engine import run  # noqa: E402
from fxbot.config import REPORTS_DIR  # noqa: E402
from fxbot.data.costs import DEFAULT_PAIRS, default_costs  # noqa: E402
from fxbot.data.store import BarStore  # noqa: E402
from fxbot.data.schema import Instrument  # noqa: E402
from fxbot.signals.library import (  # noqa: E402
    carry,
    mean_reversion,
    momentum,
    vol_target,
)


def build_signals(close: pd.Series, rates: pd.Series | None) -> dict[str, pd.Series]:
    signals = {
        "momentum_90": momentum(close, 90),
        "momentum_200": momentum(close, 200),
        "meanrev_20": mean_reversion(close, 20),
    }
    if rates is not None:
        signals["carry"] = carry(rates.reindex(close.index).ffill())
    return signals


def main() -> int:
    store = BarStore()
    available = store.list()
    if not available:
        print("No cached bars. Populate data/parquet first — see README 'Get data'.")
        return 1

    rows: list[dict[str, float | str]] = []
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    curves: dict[str, pd.Series] = {}

    for name in available:
        inst = _instrument_from_key(name)
        if inst is None:
            continue
        bars = store.read(inst)
        if bars is None or len(bars) < 120:
            print(f"skip {name}: need >=120 bars, have {0 if bars is None else len(bars)}")
            continue

        close = bars["close"]
        costs = DEFAULT_PAIRS.get(inst.symbol, default_costs(inst.symbol))
        signals = build_signals(close, rates=None)

        for sig_name, positions in signals.items():
            result = run(close, positions, costs)
            gross = (result.positions * close.pct_change()).dropna()
            g_sharpe = _sharpe(gross)
            n_sharpe = result.summary()["sharpe_daily_annualised"]
            key = f"{inst.symbol}/{inst.timeframe} {sig_name}"
            curves[key] = result.equity
            rows.append(
                {
                    "pair_signal": key,
                    "days": result.summary()["n_days"],
                    "sharpe_gross": round(g_sharpe, 2),
                    "sharpe_net": round(n_sharpe, 2),
                    "max_dd_net": round(result.summary()["max_drawdown"], 3),
                    "cost_drag": round(result.summary()["cost_drag_total"], 4),
                    "trades": result.summary()["trades"],
                    "survives_costs": bool(n_sharpe > 0 and result.summary()["total_return"] > 0),
                }
            )

    if not rows:
        print("Nothing backtested — cache has no usable frames.")
        return 1

    table = pd.DataFrame(rows).sort_values("sharpe_net", ascending=False)
    pd.set_option("display.width", 160)
    print("\n=== baseline signals, gross vs net of spread+swap ===\n")
    print(table.to_string(index=False))
    survivors = table[table["survives_costs"]]
    print(
        f"\n{len(survivors)}/{len(table)} survive costs. "
        + ("Nothing does. That is the honest answer for stage 1."
           if survivors.empty else
           "Proceed to NautilusTrader event-driven check on: "
           + ", ".join(survivors["pair_signal"]))
    )
    table.to_csv(REPORTS_DIR / "baselines.csv", index=False)
    if curves:
        pd.DataFrame(curves).to_csv(REPORTS_DIR / "equity_curves.csv")
    print(f"\nwrote {REPORTS_DIR / 'baselines.csv'}")
    return 0


def _sharpe(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) < 2 or r.std(ddof=0) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=0) * (252.0 ** 0.5))


def _instrument_from_key(key: str) -> Instrument | None:
    parts = key.rsplit("_", 2)
    if len(parts) != 3:
        return None
    symbol, timeframe, source = parts
    return Instrument(symbol=symbol, timeframe=timeframe, source=source)


if __name__ == "__main__":
    raise SystemExit(main())
