"""Baseline FX signals.

Each function returns a *desired* position series where +1 is long, -1 short,
0 flat. These are computed on bar t using data up to and including the close
of bar t. They are NOT tradeable as-is — `backtest.engine` applies the one-bar
lag. Never consume a signal series directly as an execution position.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def momentum(close: pd.Series, lookback: int = 90, skip: int = 5) -> pd.Series:
    """TSMOM: sign of the trailing return, ignoring the most recent `skip`
    bars so a 1-week reversal does not drive the entry."""
    fwd = close.shift(skip) / close.shift(lookback) - 1.0
    return pd.Series(np.sign(fwd), index=close.index, name=f"mom_{lookback}_{skip}")


def mean_reversion(close: pd.Series, window: int = 20, z_entry: float = 1.5) -> pd.Series:
    """Fade departures from the rolling mean. Usually the strategy that looks
    best pre-costs and dies first post-costs on FX."""
    mu = close.rolling(window).mean()
    sd = close.rolling(window).std(ddof=0)
    z = (close - mu) / sd
    pos = pd.Series(0.0, index=close.index)
    pos[z > z_entry] = -1.0
    pos[z < -z_entry] = 1.0
    return pos.ffill().fillna(0.0).rename(f"mr_{window}_{z_entry}")


def vol_target(close: pd.Series, lookback: int = 90, target_vol: float = 0.10) -> pd.Series:
    """Continuous leverage, not a direction. Scale a directional signal by
    this to stop tail days dominating the equity curve."""
    ret = close.pct_change()
    realised = ret.rolling(lookback).std(ddof=0) * np.sqrt(252.0)
    lev = (target_vol / realised).clip(upper=3.0)
    return lev.rename(f"voltarget_{lookback}_{target_vol}")


def carry(positions: pd.Series, long_carry: bool = True) -> pd.Series:
    """Turn a rate-differential series into a direction.

    `positions` here is the differential (domestic minus foreign yield, in
    percent). Holding the higher-yielding leg earns swap, so the classic trade
    is long the high-yield currency.
    """
    sign = 1.0 if long_carry else -1.0
    return pd.Series(np.sign(positions) * sign, index=positions.index, name="carry")
