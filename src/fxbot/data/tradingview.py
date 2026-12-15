"""TradingView ingest.

TradingView has no headless API. The MCP `data_get_ohlcv` tool is the export
path, and it returns AT MOST 500 bars from what the chart has already loaded.
So the flow is:

    1. agent/user calls the MCP tool for a symbol+timeframe
    2. the JSON payload is dropped in data/raw/tv_<SYMBOL>_<tf>.json
    3. `ingest_file` normalises it into the parquet cache

Because each call is capped, history is built by ingesting repeatedly over
time; `merge` fills in what the cache does not already have.

Parsed payload shape (from tradingview-mcp/src/core/data.js):
    {"success": true, "bars": [{"time": <epoch s>, "open": .., ...}], "total_bars": N}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from fxbot.data.schema import BarFrameError, Instrument, normalize_bars


def _find_bars(payload: Any) -> list[dict]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        if isinstance(payload.get("bars"), list):
            return payload["bars"]
        for key in ("result", "data", "output", "content", "text"):
            if key in payload:
                found = _find_bars(payload[key])
                if found:
                    return found
        for value in payload.values():
            found = _find_bars(value)
            if found:
                return found
    if isinstance(payload, str):
        try:
            return _find_bars(json.loads(payload))
        except json.JSONDecodeError:
            return []
    return []


def parse_tv_payload(payload: Any) -> pd.DataFrame:
    bars = _find_bars(payload)
    if not bars:
        raise BarFrameError("no 'bars' array found in TradingView payload")
    frame = pd.DataFrame(bars)
    if "time" not in frame:
        raise BarFrameError(f"bars lack a 'time' field; columns={list(frame.columns)}")
    return normalize_bars(frame, index_col="time")


def parse_tv_file(path: Path) -> pd.DataFrame:
    return parse_tv_payload(json.loads(Path(path).read_text()))


def merge(existing: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Union of two frames; existing rows win so a cached close is never
    silently restated by a later, possibly adjusted, download."""
    if existing is None or existing.empty:
        return new
    joined = pd.concat([new, existing])
    return joined[~joined.index.duplicated(keep="last")].sort_index()


def ingest_file(
    path: Path, symbol: str, timeframe: str, store
) -> tuple[Instrument, int, int]:
    """Return (instrument, rows_added, total_rows_after_merge)."""
    inst = Instrument(symbol=symbol, timeframe=timeframe, source="tradingview")
    new = parse_tv_file(path)
    existing = store.read(inst)
    before = 0 if existing is None else len(existing)
    combined = merge(existing, new)
    store.write(inst, combined)
    return inst, len(combined) - before, len(combined)
