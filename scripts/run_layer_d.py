"""Layer D gate — re-run a Layer B survivor through NautilusTrader.

    uv run python scripts/run_layer_d.py              # all survivors
    uv run python scripts/run_layer_d.py --pair EURUSD --signal meanrev_20

Reads reports/baselines.csv produced by run_baselines.py, so the two layers are
always comparing the same survivor set.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.config import REPORTS_DIR  # noqa: E402
from fxbot.data.costs import DEFAULT_PAIRS, default_costs  # noqa: E402
from fxbot.data.schema import Instrument  # noqa: E402
from fxbot.data.store import BarStore  # noqa: E402
from fxbot.execution.nautilus_backtest import run_nautilus_backtest  # noqa: E402
from fxbot.signals.library import mean_reversion, momentum  # noqa: E402

BUILDERS = {
    "momentum_90": lambda c: momentum(c, 90),
    "momentum_200": lambda c: momentum(c, 200),
    "meanrev_20": lambda c: mean_reversion(c, 20),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair")
    parser.add_argument("--signal")
    parser.add_argument("--lots", type=int, default=1)
    args = parser.parse_args()

    csv = REPORTS_DIR / "baselines.csv"
    if not csv.exists():
        print("run scripts/run_baselines.py first — Layer D only checks survivors.")
        return 1

    table = pd.read_csv(csv)
    if args.pair and args.signal:
        table = table[table["pair_signal"].str.match(rf"^{re.escape(args.pair)}/.*/{re.escape(args.signal)}$")]
    else:
        table = table[table["survives_costs"] == True]  # noqa: E712

    if table.empty:
        print("No rows matched.")
        return 1

    store = BarStore()
    rows = []
    for _, record in table.iterrows():
        pair_part, signal = str(record["pair_signal"]).split(" ", 1)
        symbol = pair_part.split("/")[0]
        match = next(
            (k for k in store.list() if k.rsplit("_", 2)[0].upper() == symbol.upper()), None
        )
        if match is None or signal not in BUILDERS:
            continue
        inst = Instrument(*match.rsplit("_", 2))
        bars = store.read(inst)
        close = bars["close"]
        if len(symbol) != 6:
            print(f"skip {symbol}: cannot split into base/quote ISO codes")
            continue
        base, quote = symbol[:3], symbol[3:]
        # Unlagged on purpose — run_nautilus_backtest applies the one-bar lag.
        target = BUILDERS[signal](close).clip(-1, 1) * args.lots
        costs = DEFAULT_PAIRS.get(symbol, default_costs(symbol))
        result = run_nautilus_backtest(bars, target, costs, base=base, quote=quote)
        # A USD base account can only value balances it has conversion rates
        # for. Without USD/JPY, USD/CHF, USD/INR instruments registered, nautilus
        # leaves the total untouched and net_pnl_usd reads a misleading 0.00.
        # Cross-quote pairs need those rate instruments added first.
        tradable = quote == "USD"
        rows.append(
            {
                "pair_signal": record["pair_signal"],
                "vectorbt_sharpe_net": record["sharpe_net"],
                "nautilus_orders": result["orders"],
                "nautilus_fills": result["fills"],
                "net_pnl_usd": round(result["net_pnl_usd"], 2) if tradable else None,
                "pnl_pct": (
                    round(result["net_pnl_usd"] / 100_000.0 * 100.0, 2) if tradable else None
                ),
                "pnl_comparable": tradable,
                "commission": "; ".join(
                    f"{amount:.0f} {ccy}"
                    for ccy, amount in sorted(result["commissions_by_currency"].items())
                )
                or "0",
            }
        )

    if not rows:
        print("Nothing to run.")
        return 1

    out = pd.DataFrame(rows).sort_values("net_pnl_usd", ascending=False)
    pd.set_option("display.width", 200)
    print("\n=== Layer D: same signals, event-driven engine, 1 lot per unit ===\n")
    print(out.to_string(index=False))
    incomparable = out[~out["pnl_comparable"]]["pair_signal"].tolist()
    if incomparable:
        print(
            f"\nWARNING: {len(incomparable)} of {len(out)} rows have no USD P&L "
            f"({', '.join(incomparable)}).\nThose are NOT zero-profit results — the "
            "quote currency is unvalued. Do not read them as failure or success."
        )
    print(
        "\nTwo limits on what this shows:\n"
        "  * pnl_comparable=False means the quote currency is not USD, so the USD\n"
        "    base account has no conversion rate and net_pnl_usd is unavailable.\n"
        "    Register the USD/<quote> rate instrument to get a number there.\n"
        "  * ECB reference rates carry no intraday path, so stop-outs and partial\n"
        "    fills cannot occur. This is a lower bound on cost, not validation."
    )
    out.to_csv(REPORTS_DIR / "layer_d.csv", index=False)
    print(f"wrote {REPORTS_DIR / 'layer_d.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
