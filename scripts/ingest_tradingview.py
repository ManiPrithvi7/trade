"""Ingest TradingView MCP dumps from data/raw into the parquet cache.

    uv run python scripts/ingest_tradingview.py

Expects files named tv_<SYMBOL>_<timeframe>.json containing the raw
`data_get_ohlcv` payload, e.g. data/raw/tv_EURUSD_1d.json
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.config import RAW_DIR  # noqa: E402
from fxbot.data.store import BarStore  # noqa: E402
from fxbot.data.tradingview import ingest_file  # noqa: E402

PATTERN = re.compile(r"^tv_(?P<symbol>[A-Z0-9]+)_(?P<tf>[0-9]+[mMhdDwW])\.json$")


def main() -> int:
    files = sorted(RAW_DIR.glob("tv_*.json"))
    if not files:
        print(f"No tv_*.json dumps in {RAW_DIR}.")
        print("Pull bars with the TradingView MCP (data_get_ohlcv, count=500, summary=false)")
        print("and save each payload as data/raw/tv_<SYMBOL>_<tf>.json")
        return 1

    store = BarStore()
    failures = 0
    for path in files:
        match = PATTERN.match(path.name)
        if not match:
            print(f"SKIP {path.name}: does not match tv_<SYMBOL>_<tf>.json")
            failures += 1
            continue
        symbol, timeframe = match["symbol"], match["tf"].lower()
        try:
            inst, added, total = ingest_file(path, symbol, timeframe, store)
            print(f"{inst.key}: +{added} rows, {total} cached -> {symbol} {timeframe}")
        except Exception as exc:  # noqa: BLE001 - report and continue over files
            print(f"FAIL {path.name}: {type(exc).__name__}: {exc}")
            failures += 1
    return 1 if failures == len(files) else 0


if __name__ == "__main__":
    raise SystemExit(main())
