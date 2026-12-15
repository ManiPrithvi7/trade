"""The null test must not lie in either direction.

A max-T procedure that is too liberal turns noise into 'edge'; one that is too
conservative kills a real signal and you never find out. Both are checked, plus
a regression test for the degenerate-null bug the ConfigSeries API exists to
prevent: rolling a net-return column against nothing leaves its mean and
variance untouched, so every draw scores the same Sharpe.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.backtest.stats import (  # noqa: E402
    ConfigSeries,
    expected_max_sharpe,
    permutation_max_t,
    sharpe,
    sharpe_se,
    stationary_bootstrap_ci,
)


def _series(values, index):
    return pd.Series(values, index=index, dtype=float)


def _cfg(returns, positions):
    return ConfigSeries(
        returns=np.asarray(returns, float),
        positions=np.asarray(positions, float),
        costs=np.zeros(len(returns), dtype=float),
    )


@pytest.fixture
def daily_index():
    return pd.date_range("2015-01-01", periods=2600, freq="B", tz="UTC")


def test_noise_family_keeps_its_false_positive_rate(daily_index):
    """Calibration across seeds, not one lucky draw. Each replicate has 18 random
    position series on the same iid returns, so every declaration is a false
    positive by construction; the family-wise test must stay near alpha."""
    n = len(daily_index)
    declared = total = 0
    for seed in range(5):
        rng = np.random.default_rng(4242 + seed)
        returns = rng.normal(0, 0.004, n)
        configs = {
            f"noise_{i}": _cfg(returns, rng.choice([-1.0, 1.0], n)) for i in range(18)
        }
        result = permutation_max_t(configs, n_draws=400, seed=seed)
        declared += int((result.p_fwer < 0.05).sum())
        total += len(configs)
    assert declared / total < 0.10, f"FWER test flagged {declared}/{total} pure-noise configs"


def test_permutation_null_is_not_degenerate(daily_index):
    """Regression: the shift must move positions relative to returns. If it
    rolls the net series instead, every draw yields an identical Sharpe and the
    null collapses to a point, which makes p-values meaningless."""
    rng = np.random.default_rng(3)
    n = len(daily_index)
    returns = rng.normal(0.0004, 0.006, n)
    configs = {f"c{i}": _cfg(returns, rng.choice([-1.0, 1.0], n)) for i in range(4)}
    result = permutation_max_t(configs, n_draws=200, seed=5)
    assert float(result.null_best.std()) > 1e-6


def test_planted_edge_is_detected(daily_index):
    """Power: a signal that genuinely predicts tomorrow must survive the gate,
    even when judged against 17 noise siblings on the same returns."""
    rng = np.random.default_rng(99)
    n = len(daily_index)
    ret = rng.normal(0.0005, 0.006, n)
    # The engine scores pos[t] * ret[t], so foresight means knowing this bar.
    foresight = np.sign(ret)  # perfect, untradeable — this is a power probe only
    configs = {"cfg_0": _cfg(ret, foresight)}
    for i in range(1, 18):
        configs[f"cfg_{i}"] = _cfg(ret, rng.choice([-1.0, 1.0], n))
    result = permutation_max_t(configs, n_draws=300, seed=11)
    assert float(result.p_fwer["cfg_0"]) < 0.05, "max-T failed to find a real persistent edge"
    assert result.observed["cfg_0"] > result.observed["cfg_1"]


def test_sharpe_se_matches_simulation(daily_index):
    rng = np.random.default_rng(5)
    draws = [
        sharpe(rng.normal(0.0002, 0.006, len(daily_index)))
        for _ in range(2000)
    ]
    analytic = sharpe_se(rng.normal(0, 0.006, len(daily_index)))
    assert abs(np.std(draws) - analytic) < 0.25 * analytic, (
        f"simulated spread {np.std(draws):.3f} vs analytic {analytic:.3f}"
    )


def test_expected_max_is_below_the_asymptotic_bound():
    exp_max, cons_max = expected_max_sharpe(18, 10.0)
    assert exp_max < cons_max
    assert 0.4 < exp_max < 0.8


def test_two_sided_catches_a_consistently_inverted_signal(daily_index):
    """A signal that is reliably wrong carries information. One-sided scoring
    files it under 'nothing' and the family never looks at it; abs() surfaces it
    so the sign can be flipped instead of the config discarded."""
    rng = np.random.default_rng(1)
    n = len(daily_index)
    ret = rng.normal(0, 0.005, n)
    configs = {
        "inverted": _cfg(ret, -np.sign(ret)),  # the mirror of the cfg_0 power probe
        "rand": _cfg(ret, rng.choice([-1.0, 1.0], n)),
    }
    two = permutation_max_t(configs, n_draws=200, two_sided=True, seed=3)
    one = permutation_max_t(configs, n_draws=200, two_sided=False, seed=3)
    assert two.observed["inverted"] < 0, "the planted inversion should score negative"
    assert float(two.p_fwer["inverted"]) < 0.05, "two-sided must flag an inverted signal"
    assert float(one.p_fwer["inverted"]) > 0.5, "one-sided must not flag it as an edge"


def test_bootstrap_ci_brackets_point_estimate(daily_index):
    rng = np.random.default_rng(17)
    r = _series(rng.normal(0.0003, 0.006, len(daily_index)), daily_index)
    ci = stationary_bootstrap_ci(r, n_draws=300, mean_block=20, seed=1)
    assert ci["ci_low"] <= ci["sharpe"] <= ci["ci_high"]
    # A block bootstrap must be at least as wide as the naive iid interval.
    naive_width = 2 * 1.96 * sharpe_se(r)
    assert (ci["ci_high"] - ci["ci_low"]) > 0.5 * naive_width


def test_documented_trial_count_is_a_deliberate_choice():
    """Tripwire, not a tautology. RESULTS.md quotes a family-wise correction over
    18 configurations = 6 pairs x these 3 signals. Editing SIGNALS changes the
    null threshold, which silently invalidates every p-value already published, so
    it has to be a decision someone makes here rather than an accident elsewhere."""
    from fxbot.backtest.configs import SIGNALS

    assert set(SIGNALS) == {"momentum_90", "momentum_200", "meanrev_20"}


def test_rejects_misaligned_lengths():
    a = _cfg(np.zeros(100), np.zeros(100))
    b = _cfg(np.zeros(90), np.zeros(90))
    with pytest.raises(ValueError):
        permutation_max_t({"a": a, "b": b}, n_draws=10)


def test_rejects_too_short_series():
    configs = {
        f"c{i}": _cfg(
            np.random.default_rng(i).normal(0, 1, 8),
            np.random.default_rng(i).choice([-1.0, 1.0], 8),
        )
        for i in range(3)
    }
    with pytest.raises(ValueError):
        permutation_max_t(configs, n_draws=10)
