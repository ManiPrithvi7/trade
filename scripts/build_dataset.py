"""Build the daily FX cache from ECB reference rates (Frankfurter).

    uv run python scripts/build_dataset.py [--years 10]

This is the fast path to a real backtest. It is close-to-close reference data —
see src/fxbot/data/frankfurter.py for what that forbids you from concluding.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.data.frankfurter import default_window, fetch_series, to_ohlc  # noqa: E402
from fxbot.data.schema import Instrument  # noqa: E402
from fxbot.data.store import BarStore  # noqa: E402

# (base, quote) — Frankfurter quotes everything off a base you choose.
PAIRS: list[tuple[str, str]] = [
    ("EUR", "USD"),
    ("GBP", "USD"),
    ("USD", "JPY"),
    ("USD", "INR"),
    ("USD", "CHF"),
    ("EUR", "JPY"),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, default=10)
    args = parser.parse_args()
    start, end = default_window(args.years)

    store = BarStore()
    failures = 0
    for base, quote in PAIRS:
        symbol = f"{base}{quote}"
        try:
            closes = fetch_series(base, quote, start, end)
            bars = to_ohlc(closes)
            inst = Instrument(symbol=symbol, timeframe="1d", source="ecb")
            store.write(inst, bars)
            print(
                f"ok   {symbol:<7} {len(bars):>5} bars  "
                f"{bars.index.min():%Y-%m-%d} .. {bars.index.max():%Y-%m-%d}"
            )
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {symbol}: {type(exc).__name__}: {exc}")
        time.sleep(0.4)  # be polite to a free public service

    print(f"\ncache: {store.root}")
    print("NOTE: ECB reference rates, close-to-close. No intraday path, no real bid/ask.")
    return 1 if failures == len(PAIRS) else 0


if __name__ == "__main__":
    raise SystemExit(main())
