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


def _load_rate(store: BarStore, pair: str) -> pd.Series | None:
    """USD/<quote> daily closes, named by the quote currency so the converter can
    match it against the currency a position actually settled in."""
    match = next(
        (k for k in store.list() if k.rsplit("_", 2)[0].upper() == pair.upper()), None
    )
    if match is None:
        return None
    return store.read(Instrument(*match.rsplit("_", 2)))["close"].rename(pair[3:])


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
        rate = None
        if quote != "USD":
            rate = _load_rate(store, f"USD{quote}")
            if rate is None:
                print(f"note: no USD/{quote} series cached, {symbol} P&L stays unvalued")
        result = run_nautilus_backtest(
            bars, target, costs, base=base, quote=quote, quote_rate=rate
        )
        rows.append(
            {
                "pair_signal": record["pair_signal"],
                "vectorbt_sharpe_net": record["sharpe_net"],
                "nautilus_orders": result["orders"],
                "nautilus_fills": result["fills"],
                "net_pnl_usd": (
                    round(result["net_pnl_usd"], 2) if result["net_pnl_usd"] is not None else None
                ),
                "pnl_pct": (
                    round(result["net_pnl_usd"] / 100_000.0 * 100.0, 2)
                    if result["net_pnl_usd"] is not None
                    else None
                ),
                "pnl_source": result["pnl_source"],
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
    sources = out["pnl_source"]
    converted = out[sources == "converted_positions"]["pair_signal"].tolist()
    blocked = out[sources == "unavailable"]["pair_signal"].tolist()
    if converted:
        print(
            f"\n{len(converted)} of {len(out)} rows ({', '.join(converted)}) are P&L "
            "converted by hand, not by the\naccount: nautilus leaves a USD base "
            "account untouched for a quote it cannot\nconvert, so its own report "
            "would have read a flat 0.00."
        )
    if blocked:
        print(
            f"\nWARNING: {len(blocked)} of {len(out)} rows have no USD P&L at all "
            f"({', '.join(blocked)}).\nThose are missing a cached USD/<quote> series. "
            "They are NOT zero-profit results."
        )
    print(
        "\nThree limits on what this shows:\n"
        "  * pnl_source=converted_positions divides the position's realised P&L by\n"
        "    the USD/<quote> ECB fixing on the day it closed. Both legs are daily\n"
        "    reference rates, so this is a mark, not an executable conversion.\n"
        "  * pnl_source=unavailable means the rate series is not cached. That is a\n"
        "    missing input, never a flat result.\n"
        "  * ECB reference rates carry no intraday path, so stop-outs and partial\n"
        "    fills cannot occur. This is a lower bound on cost, not validation."
    )
    out.to_csv(REPORTS_DIR / "layer_d.csv", index=False)
    print(f"wrote {REPORTS_DIR / 'layer_d.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
