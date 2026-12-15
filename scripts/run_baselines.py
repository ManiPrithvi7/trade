"""Run baseline FX signals gross vs net of costs.

    uv run python scripts/run_baselines.py

The comparison that matters is the `gross` and `net` Sharpe next to each other.
If a strategy is positive gross and negative net, it is not a strategy, it is
a spread-payment machine.

The configuration set comes from `fxbot.backtest.configs`, the same enumeration
run_null and run_walkforward use. It must stay that way: a correction for
multiple testing is only valid if the trial count it corrects is the trial count
that was actually run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.backtest.configs import iter_configs  # noqa: E402
from fxbot.backtest.stats import sharpe  # noqa: E402
from fxbot.config import REPORTS_DIR  # noqa: E402


def main() -> int:
    configs = iter_configs()
    if not configs:
        print("No cached bars. Populate data/parquet first — see README 'Get data'.")
        return 1

    rows: list[dict[str, float | str]] = []
    curves: dict[str, pd.Series] = {}
    for cfg in configs:
        s = cfg.result.summary()
        rows.append(
            {
                "pair_signal": cfg.key,
                "days": s["n_days"],
                "sharpe_gross": round(sharpe(cfg.result.gross_returns), 2),
                "sharpe_net": round(s["sharpe_daily_annualised"], 2),
                "max_dd_net": round(s["max_drawdown"], 3),
                "cost_drag": round(s["cost_drag_total"], 4),
                "trades": s["trades"],
                "survives_costs": bool(s["sharpe_daily_annualised"] > 0 and s["total_return"] > 0),
            }
        )
        curves[cfg.key] = cfg.result.equity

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
        + (
            "Nothing does. That is the honest answer for stage 1."
            if survivors.empty
            else "Proceed to NautilusTrader event-driven check on: "
            + ", ".join(survivors["pair_signal"])
        )
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "baselines.csv", index=False)
    if curves:
        pd.DataFrame(curves).to_csv(REPORTS_DIR / "equity_curves.csv")
    print(f"\nwrote {REPORTS_DIR / 'baselines.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
