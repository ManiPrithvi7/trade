"""Walk-forward must not peek, and must notice a real persistent edge.

The peeking test is the point of this file: a config that only wins in the test
window must NOT be the one selected, even though selecting it would make the
out-of-sample numbers look excellent. That is the exact failure mode that turns
a research project into a self-deception machine.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.backtest.configs import ConfigRun  # noqa: E402
from fxbot.backtest.engine import run  # noqa: E402
from fxbot.backtest.stats import sharpe  # noqa: E402
from fxbot.backtest.walkforward import walk_forward  # noqa: E402
from fxbot.data.costs import PairCosts  # noqa: E402

ZERO_COST = PairCosts("TEST", pip_size=0.0, spread_pips=0.0)
BARS = 252 * 8
IDX = pd.date_range("2018-01-02", periods=BARS, freq="B", tz="UTC")
FLIP = 252 * 3  # train window of fold 0 sits entirely before this


def _cfg(name: str, returns: np.ndarray, positions: np.ndarray) -> ConfigRun:
    close = pd.Series((1.0 + returns).cumprod(), index=IDX, name="close")
    pos = pd.Series(positions, index=IDX, dtype=float)
    # lag=0 because these positions are authored as the ones actually held.
    return ConfigRun(
        symbol="TEST",
        timeframe="1d",
        signal=name,
        close=close,
        result=run(close, pos, ZERO_COST, lag=0),
        costs=ZERO_COST,
    )


def test_selection_cannot_see_the_test_window():
    """Prices drift up for three years then down. The always-long config is best
    in fold 0's train window and worst in its test window; if the implementation
    peeked, it would pick the short and score a comfortable OOS Sharpe."""
    rng = np.random.default_rng(7)
    drift = np.where(np.arange(BARS) < FLIP, 0.0009, -0.0009)
    returns = drift + rng.normal(0, 0.002, BARS)
    configs = [
        _cfg("long", returns, np.ones(BARS)),
        _cfg("short", returns, -np.ones(BARS)),
        _cfg("random", returns, rng.choice([-1.0, 1.0], BARS)),
    ]
    res = walk_forward(configs, train_years=3, test_years=1)
    first = res.folds[0]
    assert first.chosen == "TEST/1d long", f"fold 0 picked {first.chosen}"
    assert first.oos_sharpe < 0, (
        "fold 0 scored a positive out-of-sample Sharpe, which means the test "
        "window influenced the choice"
    )
    assert first.oos_rank == 3, "the chosen config should be last out of sample"


def test_persistent_edge_survives_the_split():
    """Power: a genuinely predictive rule is chosen every fold and still pays."""
    rng = np.random.default_rng(21)
    latent = rng.normal(0, 1, BARS)
    prev = np.concatenate([[0.0], latent[:-1]])
    returns = 0.0018 * np.sign(prev) + rng.normal(0, 0.004, BARS)
    configs = [_cfg("edge", returns, np.sign(prev))]
    for i in range(3):
        configs.append(_cfg(f"noise{i}", returns, rng.choice([-1.0, 1.0], BARS)))
    res = walk_forward(configs, train_years=3, test_years=1)
    assert res.folds, "no folds produced"
    assert all(f.chosen == "TEST/1d edge" for f in res.folds), [f.chosen for f in res.folds]
    assert all(f.oos_rank == 1 for f in res.folds)
    assert float(sharpe(res.oos_selected)) > 1.0
    # The control blends the edge with three noise siblings, so it must lag the
    # pick here. If eq_sharpe ever equals oos_sharpe this fails, which is the guard
    # against the control column silently copying the selected one.
    assert all(f.eq_sharpe < f.oos_sharpe for f in res.folds), [
        (f.eq_sharpe, f.oos_sharpe) for f in res.folds
    ]


def test_train_window_advances_by_exactly_one_test_step():
    rng = np.random.default_rng(3)
    returns = rng.normal(0, 0.005, BARS)
    configs = [_cfg(f"c{i}", returns, rng.choice([-1.0, 1.0], BARS)) for i in range(4)]
    res = walk_forward(configs, train_years=3, test_years=1)
    assert res.bars_train == 3 * 252 and res.bars_test == 252
    starts = [int(IDX.searchsorted(f.train_start)) for f in res.folds]
    assert set(np.diff(starts)) == {res.bars_test}, starts
    for fold in res.folds:
        assert fold.test_end > fold.train_end
        assert int(IDX.searchsorted(fold.test_end)) - int(
            IDX.searchsorted(fold.train_end)
        ) == res.bars_test


def test_rejects_more_history_than_the_cache_holds():
    short_idx = pd.date_range("2024-01-02", periods=400, freq="B", tz="UTC")
    close = pd.Series(np.linspace(1.0, 1.1, len(short_idx)), index=short_idx, name="close")

    def tiny(name: str) -> ConfigRun:
        pos = pd.Series(1.0, index=short_idx)
        return ConfigRun(
            symbol="TEST",
            timeframe="1d",
            signal=name,
            close=close,
            result=run(close, pos, ZERO_COST, lag=0),
            costs=ZERO_COST,
        )

    with pytest.raises(ValueError):
        walk_forward([tiny("a"), tiny("b")], train_years=3, test_years=1)
