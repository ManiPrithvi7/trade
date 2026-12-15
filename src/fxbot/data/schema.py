"""Bar frame contract shared by every data source and every consumer.

A canonical frame is a DatetimeIndex (UTC) DataFrame with columns:
    open, high, low, close
and optionally:
    volume, bid_close, ask_close
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED = ("open", "high", "low", "close")


class BarFrameError(ValueError):
    pass


@dataclass(frozen=True)
class Instrument:
    """Identifier plus the file name it is cached under."""

    symbol: str
    timeframe: str
    source: str

    @property
    def key(self) -> str:
        safe = self.symbol.replace("/", "").replace("=", "").upper()
        return f"{safe}_{self.timeframe}_{self.source}"


def normalize_bars(
    df: pd.DataFrame,
    index_col: str | None = None,
    column_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Coerce a raw frame into the canonical shape.

    Accepts upper/lower case column names and epoch or string timestamps.
    """
    out = df.copy()
    if column_map:
        out = out.rename(columns=column_map)
    out.columns = [str(c).strip().lower() for c in out.columns]

    if index_col:
        out.index = pd.to_datetime(out.pop(index_col), utc=True)
    elif not isinstance(out.index, pd.DatetimeIndex):
        time_col = next((c for c in ("time", "datetime", "date", "timestamp") if c in out), None)
        if time_col is None:
            raise BarFrameError(f"no time column and no DatetimeIndex; have {list(out.columns)}")
        out.index = pd.to_datetime(out.pop(time_col), utc=True)
    elif out.index.tz is None:
        out.index = out.index.tz_localize("UTC")

    missing = [c for c in REQUIRED if c not in out]
    if missing:
        raise BarFrameError(f"missing OHLC columns {missing}; have {list(out.columns)}")

    keep = [c for c in (*REQUIRED, "volume", "bid_close", "ask_close") if c in out.columns]
    out = out[keep]

    out = out[~out.index.duplicated(keep="last")].sort_index()
    numeric = [c for c in out.columns if c != "volume"]
    return out.astype(dict.fromkeys(numeric, "float64"))


def assert_clean(frame: pd.DataFrame, symbol: str = "") -> None:
    """Fail loudly on the data defects that silently inflate a backtest."""
    name = symbol or "frame"
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise BarFrameError(f"{name}: index is not DatetimeIndex")
    if not frame.index.is_monotonic_increasing:
        raise BarFrameError(f"{name}: index is not sorted")
    if frame[list(REQUIRED)].isna().any().any():
        raise BarFrameError(f"{name}: NaNs in OHLC")
    if (frame["high"] < frame[["open", "close"]].max(axis=1)).any():
        raise BarFrameError(f"{name}: high below max(open, close)")
    if (frame["low"] > frame[["open", "close"]].min(axis=1)).any():
        raise BarFrameError(f"{name}: low above min(open, close)")
    if (frame["close"] <= 0).any():
        raise BarFrameError(f"{name}: non-positive close")


def read_cache(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if "time" in frame.columns:
        frame.index = pd.to_datetime(frame.pop("time"), utc=True)
    return frame
