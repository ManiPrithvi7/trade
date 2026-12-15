"""ECB reference rates via Frankfurter — the feed that actually works here.

    https://api.frankfurter.dev/v1/{start}..{end}?base=EUR&symbols=USD

Free, no key, daily history back to 1999-01-04. Verified reachable from this
host on 2026-12-15 while Dukascopy, Yahoo and Stooq were all refusing us.

WHAT THIS IS NOT — read before trusting a number built on it:

* It is a **once-a-day reference rate**, not a price you could have traded.
  Spreads, intraday path and stop-outs are simply not in this data.
* There are **no real OHLC values**. `to_ohlc` derives open from the previous
  close and sets high/low to the extremes of those two prints. That is the
  widest honest statement the data supports; real intraday range is larger.
  Anything whose edge depends on touching an intra-bar level is invalid here.
* It is EUR-quoted by the ECB at ~14:15 CET; a US-session entry would differ.

Use it to establish whether a *close-to-close daily* signal survives costs. Use
tick data for anything finer, and expect the answer to get worse when you do.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

BASE = "https://api.frankfurter.dev/v1"


def fetch_series(
    base: str, symbol: str, start: date | str, end: date | str
) -> pd.Series:
    if isinstance(start, str):
        start = date.fromisoformat(start)
    if isinstance(end, str):
        end = date.fromisoformat(end)
    params = urlencode({"base": base.upper(), "symbols": symbol.upper()})
    url = f"{BASE}/{start.isoformat()}..{end.isoformat()}?{params}"
    with urlopen(url, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))

    rates = payload.get("rates") or {}
    if not rates:
        raise ValueError(f"no rates returned for {base}/{symbol}: {str(payload)[:200]}")
    series = pd.Series(
        {
            day: values[symbol.upper()]
            for day, values in rates.items()
            if values.get(symbol.upper()) is not None
        },
        name=f"{base.upper()}{symbol.upper()}",
    )
    series.index = pd.to_datetime(series.index, utc=True)
    return series.sort_index()


def to_ohlc(closes: pd.Series) -> pd.DataFrame:
    """Reference-rate series -> the minimal honest candle. See module docstring."""
    open_ = closes.shift(1)
    frame = pd.DataFrame(
        {
            "open": open_,
            "high": pd.concat([open_, closes], axis=1).max(axis=1),
            "low": pd.concat([open_, closes], axis=1).min(axis=1),
            "close": closes,
        }
    )
    frame["volume"] = 0.0
    return frame.dropna(subset=["open"])


def latest(base: str = "EUR", symbols: list[str] | None = None) -> dict[str, float]:
    params = {"base": base.upper()}
    if symbols:
        params["symbols"] = ",".join(s.upper() for s in symbols)
    with urlopen(f"{BASE}/latest?{urlencode(params)}", timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))["rates"]


def default_window(years: int = 10) -> tuple[str, str]:
    end = date.today()
    return (end.replace(year=end.year - years).isoformat(), end.isoformat())


def previous_trading_day() -> str:
    day = date.today() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day.isoformat()
