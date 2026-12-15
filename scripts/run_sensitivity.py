"""How much does the winner depend on the cost assumptions?

    uv run python scripts/run_sensitivity.py

Every number in data/costs.py is a guess — ECB reference rates contain no bid/ask.
If a Sharpe of 0.21 goes negative at 1.5x the assumed spread, the strategy was
never real; it was a bet on a spread estimate. This finds the breaking point.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.backtest.configs import iter_configs  # noqa: E402
from fxbot.backtest.engine import run  # noqa: E402
from fxbot.backtest.stats import sharpe  # noqa: E402
from fxbot.config import REPORTS_DIR  # noqa: E402

SPREAD_MULTIPLES = [0.5, 1.0, 1.5, 2.0, 3.0]
SWAP_MULTIPLES = [0.0, 1.0, 2.0]


def main() -> int:
    configs = iter_configs()
    if not configs:
        print("no cached configs — run scripts/build_dataset.py first")
        return 1

    rows = []
    for cfg in configs:
        positions = cfg.result.positions  # already lagged by the engine
        for sm in SPREAD_MULTIPLES:
            for wm in SWAP_MULTIPLES:
                costs = replace(
                    cfg.costs,
                    spread_pips=cfg.costs.spread_pips * sm,
                    swap_long_bps_pa=cfg.costs.swap_long_bps_pa * wm,
                    swap_short_bps_pa=cfg.costs.swap_short_bps_pa * wm,
                )
                # Re-derive the unlagged signal so the engine applies lag once.
                res = run(cfg.close, positions.reindex(cfg.close.index), costs, lag=0)
                rows.append(
                    {
                        "config": cfg.key,
                        "spread_x": sm,
                        "swap_x": wm,
                        "sharpe_net": sharpe(res.returns),
                    }
                )

    table = pd.DataFrame(rows)
    pivot = table.pivot_table(index="config", columns=["spread_x", "swap_x"], values="sharpe_net")
    pd.set_option("display.width", 200)
    print("\n=== net Sharpe by spread/swap multiple of the assumed cost (1.0 = costs.py) ===\n")
    print(pivot.round(3).to_string())

    base = table[(table["spread_x"] == 1.0) & (table["swap_x"] == 1.0)].set_index("config")[
        "sharpe_net"
    ]
    order = base.sort_values(ascending=False).index[:6]
    spread_ladder = table[table["swap_x"] == 1.0].pivot_table(
        index="config", columns="spread_x", values="sharpe_net"
    )
    swap_ladder = table[table["spread_x"] == 1.0].pivot_table(
        index="config", columns="swap_x", values="sharpe_net"
    )

    cols = "  ".join(f"{c:>6.1f}x" for c in spread_ladder.columns)
    print(f"\n=== spread ladder, swap held at the assumed value ===\n  {'config':<26} {cols}")
    for config in order:
        row = spread_ladder.loc[config]
        negative = row[row <= 0]
        bp = f"{float(negative.index.min()):.1f}x" if len(negative) else ">3.0x"
        print(f"  {config:<26} " + "  ".join(f"{v:+6.3f}" for v in row) + f"   negative at {bp}")

    cols = "  ".join(f"{c:>6.1f}x" for c in swap_ladder.columns)
    print(f"\n=== swap ladder, spread held at the assumed value ===\n  {'config':<26} {cols}")
    for config in order:
        row = swap_ladder.loc[config]
        print(f"  {config:<26} " + "  ".join(f"{v:+6.3f}" for v in row))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "sensitivity.csv", index=False)
    print(f"\nwrote {REPORTS_DIR / 'sensitivity.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
