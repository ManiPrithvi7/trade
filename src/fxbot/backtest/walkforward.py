"""Walk-forward: does the *search procedure* make money out of sample?

Purging and embargo are the usual accompaniments here, and they are deliberately
absent. Those exist to stop labels in the test window leaking into a fitted
model. Nothing in this pipeline is fitted — momentum_90 and meanrev_20 are
fixed rules — so a position at the start of a test window depending on prices
from the train window is ordinary causality, not leakage. What *does* leak is the
selection step: choosing the best-of-18 using test data. So the windows are
disjoint, and the engine is run once over the full series and the resulting
return ledger sliced, so the position carried across a boundary is charged its
turnover exactly once.

The statistic that answers the actual question is not the OOS Sharpe of the
winner but the rank correlation between in-sample and out-of-sample Sharpe. If
that is ~0, then every hour spent tuning is generating noise, and the honest
choice is a fixed rule picked on principle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fxbot.backtest.configs import ConfigRun
from fxbot.backtest.stats import sharpe


@dataclass
class Fold:
    n: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_end: pd.Timestamp
    chosen: str
    train_sharpe: float
    oos_sharpe: float
    eq_sharpe: float  # no-selection control over the same test window
    oos_total_return: float
    oos_rank: int  # rank of the train winner among all configs in the test window
    n_configs: int
    rank_ic: float  # Spearman(train Sharpe, test Sharpe) across configs


@dataclass
class WalkForwardResult:
    folds: list[Fold]
    oos_selected: pd.Series
    oos_equal_weight: pd.Series
    bars_train: int
    bars_test: int

    @property
    def mean_rank_ic(self) -> float:
        vals = [f.rank_ic for f in self.folds if np.isfinite(f.rank_ic)]
        return float(np.mean(vals)) if vals else float("nan")

    @property
    def selected_hit_rate(self) -> float:
        """Fraction of folds where the train winner also landed in the top half OOS."""
        if not self.folds:
            return float("nan")
        return float(np.mean([f.oos_rank <= max(f.n_configs // 2, 1) for f in self.folds]))


def _spearman(a: pd.Series, b: pd.Series) -> float:
    common = a.index.intersection(b.index)
    if len(common) < 3:
        return float("nan")
    ra, rb = a[common].rank(), b[common].rank()
    if ra.std(ddof=0) == 0 or rb.std(ddof=0) == 0:
        return float("nan")
    return float(ra.corr(rb))


def walk_forward(
    configs: list[ConfigRun],
    *,
    train_years: float = 3.0,
    test_years: float = 1.0,
    bench: float = 252.0,
) -> WalkForwardResult:
    bars_train = int(round(train_years * bench))
    bars_test = int(round(test_years * bench))

    net: dict[str, pd.Series] = {}
    warmup: dict[str, pd.Timestamp] = {}
    for cfg in configs:
        s = cfg.result.returns.dropna()
        if len(s) < bars_train + bars_test:
            continue
        net[cfg.key] = s
        held = cfg.result.positions.loc[s.index].abs() > 0
        warmup[cfg.key] = s.index[int(held.values.argmax())] if held.any() else s.index[0]
    if len(net) < 2:
        raise ValueError("need at least two configs with train+test bars of history")

    index = None
    for s in net.values():
        index = s.index if index is None else index.intersection(s.index)
    # The engine holds flat until the slowest lookback completes, so those bars are
    # zeros rather than missing data. Scoring a config against a window it cannot
    # trade yet flatters the short-horizon signals, so every fold starts after the
    # latest warmup in the set.
    candidates = [ts for ts in warmup.values() if ts in index]
    start = max(candidates) if candidates else index[0]
    index = index[index.get_loc(start) :]
    if len(index) < bars_train + bars_test:
        raise ValueError(f"only {len(index)} tradable bars, need {bars_train + bars_test}")
    aligned = {k: v.reindex(index) for k, v in net.items()}
    matrix = pd.DataFrame(aligned)

    folds: list[Fold] = []
    selected_parts: list[pd.Series] = []
    cursor = 0
    n = 0
    while cursor + bars_train + bars_test <= len(matrix):
        tr = slice(cursor, cursor + bars_train)
        te = slice(cursor + bars_train, cursor + bars_train + bars_test)
        train = matrix.iloc[tr]
        test = matrix.iloc[te]
        train_s = train.apply(lambda c: sharpe(c))
        test_s = test.apply(lambda c: sharpe(c))
        chosen = str(train_s.idxmax())

        oos = test[chosen]
        eq = test.mean(axis=1)
        ranked = test_s.rank(ascending=False, method="min")
        folds.append(
            Fold(
                n=n,
                train_start=matrix.index[tr.start],
                train_end=matrix.index[tr.stop - 1],
                test_end=matrix.index[te.stop - 1],
                chosen=chosen,
                train_sharpe=float(train_s[chosen]),
                oos_sharpe=float(test_s[chosen]),
                eq_sharpe=float(sharpe(eq)),
                oos_total_return=float((1.0 + oos).prod() - 1.0),
                oos_rank=int(ranked[chosen]),
                n_configs=len(test_s),
                rank_ic=_spearman(train_s, test_s),
            )
        )
        selected_parts.append(oos)
        cursor += bars_test
        n += 1

    oos_selected = pd.concat(selected_parts).sort_index()
    # No-selection control: equal weight across the same configurations, so the
    # only difference between the two curves is whether a search was applied.
    oos_equal_weight = matrix.mean(axis=1).reindex(oos_selected.index)
    return WalkForwardResult(
        folds=folds,
        oos_selected=oos_selected,
        oos_equal_weight=oos_equal_weight,
        bars_train=bars_train,
        bars_test=bars_test,
    )
