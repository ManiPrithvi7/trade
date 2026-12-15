"""Statistical guards for a search over many signal configurations.

The trap this exists to stop: you try 18 configurations, the best comes out at
Sharpe 0.21, and it feels like "almost something". Under a pure-noise null the
*expected maximum* of 18 trials is around 0.58 — the winner is below what noise
produces by itself. Reporting a best-of-K Sharpe without the null distribution
is how overfit strategies get past a review.

The permutation here shifts returns relative to positions by a common circular
offset. That deliberately preserves:

  * each config's turnover, and therefore its cost drag,
  * return autocorrelation within a pair,
  * cross-pair and cross-config correlation, because one shift is applied to
    every pair and every config on a given draw.

So the null is not "iid gaussian returns" — it is your own data with the
predictive link cut, which is the hypothesis actually being tested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252.0


def sharpe(returns: pd.Series | np.ndarray, periods: float = TRADING_DAYS) -> float:
    r = np.asarray(pd.Series(returns).dropna(), dtype=float)
    if r.size < 2:
        return float("nan")
    sd = r.std(ddof=0)
    if sd == 0:
        return float("nan")
    return float(r.mean() / sd * np.sqrt(periods))


def sharpe_se(returns: pd.Series | np.ndarray, periods: float = TRADING_DAYS) -> float:
    """Standard error of the annualised Sharpe.

    Uses the T in *years* convention, which is the common short form and is
    slightly optimistic because it ignores excess-kurtosis. For a go/no-go gate
    that errs toward keeping a candidate, so treat the CI as a floor on width.
    """
    r = np.asarray(pd.Series(returns).dropna(), dtype=float)
    if r.size < 2:
        return float("nan")
    s = sharpe(r, periods)
    if not np.isfinite(s):
        return float("nan")
    return float(np.sqrt((1.0 + 0.5 * s * s) / (r.size / periods)))


def sharpe_ci(returns: pd.Series | np.ndarray, z: float = 1.96) -> tuple[float, float]:
    s, se = sharpe(returns), sharpe_se(returns)
    return (s - z * se, s + z * se)


def expected_max_sharpe(n_trials: int, t_years: float) -> tuple[float, float]:
    """(expected max, conservative max) of `n_trials` independent noise trials.

    The expected value is simulated from the Gaussian order statistic, because
    sqrt(2 ln n) alone overstates it by ~30% at n=18. Independent trials is a
    generous assumption here — correlated configs lower the effective count,
    which is exactly why `permutation_max_t` is the primary gate and this is
    only a sanity bound.
    """
    se_unit = 1.0 / np.sqrt(t_years)
    rng = np.random.default_rng(12345)
    draws = rng.standard_normal((200_000, max(n_trials, 1))).max(axis=1)
    return float(draws.mean() * se_unit), float(np.sqrt(2 * np.log(max(n_trials, 2))) * se_unit)


@dataclass
class ConfigSeries:
    """Inputs a permutation needs. Net returns alone are not enough: rolling a
    return column against nothing leaves its mean and variance untouched, so
    every draw would score an identical Sharpe and the null would be degenerate.
    The shift has to move *positions relative to returns*."""

    returns: np.ndarray  # the pair's daily simple returns
    positions: np.ndarray  # lagged, i.e. actually held
    costs: np.ndarray  # per-bar cost fraction; turnover is shift-invariant


@dataclass
class MaxTResult:
    observed: pd.Series
    null_best: pd.Series
    p_fwer: pd.Series
    p_marginal: pd.Series
    n_draws: int


def _stack(configs: dict[str, ConfigSeries]) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    columns = list(configs)
    lengths = {len(configs[c].returns) for c in columns}
    if len(lengths) != 1:
        raise ValueError(f"configs must share an aligned length, got {sorted(lengths)}")
    n = lengths.pop()
    for name, cfg in configs.items():
        for label, arr in (("returns", cfg.returns), ("positions", cfg.positions), ("costs", cfg.costs)):
            if len(arr) != n:
                raise ValueError(f"{name}: {label} length {len(arr)} != {n}")
    returns = np.column_stack([np.asarray(configs[c].returns, float) for c in columns])
    positions = np.column_stack([np.asarray(configs[c].positions, float) for c in columns])
    costs = np.column_stack([np.asarray(configs[c].costs, float) for c in columns])
    return columns, returns, positions, costs


def _sharpe_from(positions: np.ndarray, returns: np.ndarray, costs: np.ndarray) -> np.ndarray:
    net = positions * returns - costs
    mu = net.mean(axis=0)
    sd = net.std(axis=0, ddof=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = mu / sd * np.sqrt(TRADING_DAYS)
    return np.where(np.isfinite(out), out, -np.inf)


def permutation_max_t(
    configs: dict[str, ConfigSeries],
    *,
    n_draws: int = 2000,
    min_shift: int = 5,
    seed: int = 20261215,
    two_sided: bool = True,
) -> MaxTResult:
    """Family-wise-error-corrected p-values via the max-T step-down.

    A single circular shift is drawn per iteration and applied to *every* config
    and every pair. That keeps cross-pair and cross-config correlation intact,
    so the distribution of the maximum is the right null for a best-of-18 claim,
    and turnover (hence cost drag) is preserved exactly except at the wrap.

    `p_fwer` is the number to judge the winner by. A per-config p-value means
    nothing for a config you only care about because it won the search.
    """
    columns, returns, positions, costs = _stack(configs)
    n = returns.shape[0]
    if n <= 2 * min_shift:
        raise ValueError(f"need substantially more than {2 * min_shift} rows, have {n}")

    def signed(pos: np.ndarray) -> np.ndarray:
        s = _sharpe_from(pos, returns, costs)
        # abs(-inf) is +inf, which would let an undefined score hijack the max.
        return np.where(np.isfinite(s), np.abs(s) if two_sided else s, -np.inf)

    signed_observed = signed(positions)
    observed = pd.Series(
        _sharpe_from(positions, returns, costs), index=columns
    )

    rng = np.random.default_rng(seed)
    null_best = np.empty(n_draws, dtype=float)
    marginal = np.zeros((n_draws, len(columns)), dtype=float)
    for d in range(n_draws):
        k = int(rng.integers(min_shift, n - min_shift))
        s = signed(np.roll(positions, k, axis=0))
        marginal[d] = s
        null_best[d] = np.nanmax(s)

    null_best_s = pd.Series(null_best)
    p_fwer = pd.Series(
        [(np.sum(null_best_s >= o) + 1) / (n_draws + 1) for o in signed_observed], index=columns
    )
    p_marginal = pd.Series(
        [
            (np.sum(marginal[:, j] >= signed_observed[j]) + 1) / (n_draws + 1)
            for j in range(len(columns))
        ],
        index=columns,
    )
    return MaxTResult(observed, null_best_s, p_fwer, p_marginal, n_draws)


def stationary_bootstrap_ci(
    returns: pd.Series,
    *,
    n_draws: int = 2000,
    mean_block: float = 20.0,
    seed: int = 20261215,
) -> dict[str, float]:
    """Stationary (geometric-block) bootstrap CI on the annualised Sharpe.

    Blocks rather than iid resamples because daily FX returns are
    volatility-clustered; iid resampling understates the interval width.
    """
    r = np.asarray(returns.dropna(), dtype=float)
    n = r.size
    if n < 30:
        return {"sharpe": sharpe(r), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    stats = np.empty(n_draws, dtype=float)
    for d in range(n_draws):
        idx = np.empty(n, dtype=int)
        i = int(rng.integers(0, n))
        for t in range(n):
            idx[t] = i
            i = int(rng.integers(0, n)) if rng.random() < p else (i + 1) % n
        stats[d] = sharpe(r[idx])
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return {"sharpe": sharpe(r), "ci_low": float(lo), "ci_high": float(hi)}
