"""FRED macro series via the keyless fredgraph.csv endpoint.

Verified working from this host:
    GET https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10

This is the honest starting point for a carry signal — rate differentials are
observable and do not need a broker feed.
"""

from __future__ import annotations

import io
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# Verify each id still resolves before relying on it; FRED renames series.
SERIES: dict[str, str] = {
    "dgs2": "DGS2",            # US 2y treasury yield
    "dgs10": "DGS10",          # US 10y treasury yield
    "dff": "DFF",              # effective federal funds rate
    "dtwexbgs": "DTWEXBGS",    # broad dollar index
    "vix": "VIXCLS",
    "wtispot": "DCOILWTICO",  # WTI spot, risk-on/off proxy
}


def fetch(series_id: str, start: str | None = None) -> pd.DataFrame:
    params = {"id": series_id}
    if start:
        params["cosd"] = start
    url = f"{BASE}?{urlencode(params)}"
    with urlopen(url, timeout=60) as response:
        text = response.read().decode("utf-8", errors="replace")

    frame = pd.read_csv(io.StringIO(text))
    if frame.shape[1] < 2:
        raise ValueError(f"unexpected FRED payload for {series_id}: {text[:120]!r}")
    date_col, value_col = frame.columns[0], frame.columns[1]
    frame.index = pd.to_datetime(frame.pop(date_col), utc=True)
    frame = frame.rename(columns={value_col: series_id.lower()})
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def fetch_frame(series_ids: list[str], start: str | None = None) -> pd.DataFrame:
    """Wide frame joining several series on date, forward-filled to daily."""
    frames = [fetch(sid, start) for sid in series_ids]
    wide = pd.concat(frames, axis=1)
    return wide.sort_index().ffill()
