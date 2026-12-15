"""One definition of "the 18 configurations", shared by every stage-1 script.

run_baselines, run_null and run_sensitivity must test the same set or the
multiple-testing correction is meaningless. Keeping the enumeration in one place
also makes the effective-trial count inspectable: these configs are *not*
independent — three signals share a pair's return series, and momentum_90 /
momentum_200 on one pair are heavily correlated. That is why the max-T
permutation, not sqrt(2 ln N), is the gate.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from fxbot.backtest.engine import BacktestResult, run
from fxbot.data.costs import DEFAULT_PAIRS, PairCosts, default_costs
from fxbot.data.schema import Instrument
from fxbot.data.store import BarStore
from fxbot.signals.library import mean_reversion, momentum

MIN_BARS = 250
SIGNALS: dict[str, object] = {
    "momentum_90": lambda c: momentum(c, 90),
    "momentum_200": lambda c: momentum(c, 200),
    "meanrev_20": lambda c: mean_reversion(c, 20),
}


@dataclass
class ConfigRun:
    symbol: str
    timeframe: str
    signal: str
    close: pd.Series
    result: BacktestResult
    costs: PairCosts

    @property
    def key(self) -> str:
        return f"{self.symbol}/{self.timeframe} {self.signal}"


def to_permutation_inputs(configs: list[ConfigRun]) -> dict[str, "ConfigSeries"]:
    """Align every config onto the common date index and hand back the triples
    `permutation_max_t` needs (returns, positions, costs) — not net returns,
    which cannot be permuted meaningfully."""
    from fxbot.backtest.stats import ConfigSeries

    if not configs:
        return {}
    common = None
    for cfg in configs:
        idx = cfg.result.returns.dropna().index
        common = idx if common is None else common.intersection(idx)
    if len(common) < 60:
        return {}

    out: dict[str, ConfigSeries] = {}
    for cfg in configs:
        pair_returns = cfg.close.pct_change().reindex(common).fillna(0.0)
        out[cfg.key] = ConfigSeries(
            returns=pair_returns.to_numpy(float),
            positions=cfg.result.positions.reindex(common).fillna(0.0).to_numpy(float),
            costs=cfg.result.costs.reindex(common).fillna(0.0).to_numpy(float),
        )
    return out


def iter_configs(
    store: BarStore | None = None, *, symbol_filter: str | None = None
) -> list[ConfigRun]:
    store = store or BarStore()
    out: list[ConfigRun] = []
    for name in store.list():
        symbol, timeframe, source = name.rsplit("_", 2)
        if symbol_filter and symbol.upper() != symbol_filter.upper():
            continue
        bars = store.read(Instrument(symbol, timeframe, source))
        if bars is None or len(bars) < MIN_BARS:
            continue
        close = bars["close"]
        costs = DEFAULT_PAIRS.get(symbol, default_costs(symbol))
        for signal_name, builder in SIGNALS.items():
            out.append(
                ConfigRun(
                    symbol=symbol,
                    timeframe=timeframe,
                    signal=signal_name,
                    close=close,
                    costs=costs,
                    result=run(close, builder(close), costs),
                )
            )
    return out
