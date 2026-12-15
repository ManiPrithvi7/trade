# Stage 1 results — daily FX trend/mean-reversion on ECB reference rates

Measured 2026-12-15. Every number below is reproducible with:

```
uv run python scripts/build_dataset.py
uv run python scripts/run_baselines.py
uv run python scripts/run_null.py --draws 2000
uv run python scripts/run_sensitivity.py
```

## Verdict

**No edge. Stage 1 closes here.** The best of 18 configurations nets Sharpe
**+0.21** over 10.1 years, and the family-wise permutation test gives it
**p = 1.00**. This is not a near-miss; it is well inside the range a pure-noise
search produces.

## What was run

- **Data**: ECB reference rates via the keyless Frankfurter API — 6 pairs
  (EURUSD, GBPUSD, USDJPY, USDCHF, EURJPY, USDINR), 2557 daily bars each,
  2015-01-01 → 2024-12-18 (10.1 years).
- **Signals**: `momentum_90`, `momentum_200` (12-1 skip-1 style), `meanrev_20`
  (20-day z-score fade). 6 pairs × 3 signals = **18 configurations**, one
  definition shared by all three scripts (`src/fxbot/backtest/configs.py`).
- **Costs**: half-spread per unit turnover + per-day swap on the held side
  (`src/fxbot/data/costs.py`), positions lagged one bar by the engine.

| | gross Sharpe | net Sharpe | max DD (net) |
|---|---|---|---|
| EURUSD/1d meanrev_20 | 0.40 | **+0.21** | −9.9% |
| USDCHF/1d momentum_200 | 0.49 | +0.19 | −12.7% |
| EURJPY/1d momentum_200 | 0.38 | +0.13 | −16.7% |
| GBPUSD/1d meanrev_20 | 0.29 | +0.10 | −13.8% |
| USDINR/1d momentum_200 | 0.47 | +0.07 | −19.0% |

5 of 18 stay net-positive after costs; 13 do not.

## The statistical gate

Best observed net Sharpe **+0.212** (`EURUSD/1d meanrev_20`).

| quantity | value |
|---|---|
| SE of that Sharpe (10.1 yr) | 0.317 |
| naive 95% CI | [−0.41, +0.83] |
| stationary block-bootstrap 95% CI | [−0.33, +0.79] |
| E[max] of 18 **iid Gaussian** noise trials | ≈ 0.57 |
| √(2 ln 18) asymptotic bound | ≈ 0.75 |
| permutation null best-of-18: median | **0.89** |
| permutation null best-of-18: p90 / p95 / p99 | 1.17 / 1.32 / 1.57 |
| family-wise p (the winner) | **1.0000** |
| marginal p (the winner) | 0.56 |

Two things matter here, and the second one was not obvious before measuring.

**1. The point estimate cannot be distinguished from zero on its own.** A single
10-year Sharpe has SE ≈ 0.32, so +0.21 is 0.7 standard errors from nothing.

**2. The iid-Gaussian "expected maximum" bound is anti-conservative on this
data.** The textbook √(2 ln N)/√T arithmetic gives ≈ 0.57–0.75 for a
best-of-18, which already exceeds 0.21. But the permutation null — which
reshuffles *our own* return series against *our own* position series and so
keeps volatility clustering, return autocorrelation, cross-pair correlation and
each config's turnover — puts the **median** best-of-18 at 0.89, not 0.57. A
zero-cost Gaussian toy understates the noise floor by roughly 1.5× here because
daily FX is not iid. The naive bound is the wrong referee in the optimistic
direction, and the observed 0.21 loses to both.

The permutation is the honest test, and it is not close.

## Cost sensitivity — the survivors are carry-fragile, not spread-fragile

Net Sharpe when each cost input is scaled, one at a time (`reports/sensitivity.csv`).

Spread ladder, swap held at the assumed value:

| config | 0.5× | 1.0× | 1.5× | 2.0× | 3.0× |
|---|---|---|---|---|---|
| EURUSD/1d meanrev_20 | +0.241 | +0.212 | +0.183 | +0.154 | +0.096 |
| USDCHF/1d momentum_200 | +0.207 | +0.193 | +0.179 | +0.165 | +0.137 |
| EURJPY/1d momentum_200 | +0.132 | +0.127 | +0.123 | +0.118 | +0.109 |
| GBPUSD/1d meanrev_20 | +0.131 | +0.100 | +0.070 | +0.039 | −0.023 |
| USDINR/1d momentum_200 | +0.092 | +0.073 | +0.053 | +0.033 | −0.006 |
| USDJPY/1d meanrev_20 | +0.048 | +0.024 | +0.001 | −0.022 | −0.069 |

Swap ladder, spread held at the assumed value:

| config | 0× | 1× | 2× |
|---|---|---|---|
| EURUSD/1d meanrev_20 | +0.343 | +0.212 | +0.080 |
| USDCHF/1d momentum_200 | +0.464 | +0.193 | −0.078 |
| EURJPY/1d momentum_200 | +0.366 | +0.127 | −0.111 |
| GBPUSD/1d meanrev_20 | +0.227 | +0.100 | −0.027 |
| USDINR/1d momentum_200 | +0.426 | +0.073 | −0.280 |
| USDJPY/1d meanrev_20 | +0.199 | +0.024 | −0.150 |

**Tripling the assumed spread costs the winner 0.12 Sharpe. Doubling the assumed
swap costs it 0.13 and flips five of six configs negative.** That asymmetry is
structural: `momentum_200` holds a position for months, so a per-day carry
accrues while a per-turnover spread is paid almost never. The number I was most
worried about being wrong — the spread, which ECB fixings genuinely cannot
tell us — is the one that barely matters. The number that matters is the swap
estimate, which is a static guess from public central-bank rates, applied to a
series that has no intraday path and no broker roll dates.

So the fragility is not where the review predicted it. It does not rescue the
strategy — the winner is not significant at *any* cost multiple, including
zero swap — but it redirects what a stage-2 data push would have to buy:
real broker swap/roll history, not tighter spread estimates.

## A bug this pass caught

The first run scored **8/18 survivors with a best net Sharpe of 0.47**
(`EURUSD/1d momentum_200`). That was wrong: JPY-quoted crosses fell through to
the 0.0001 default pip size instead of 0.01, understating their cost by 100×.
Adding `pip_size_for()` / `default_costs()` in `src/fxbot/data/costs.py`, plus a
regression test that compares a correctly-specced JPY pair against the same
pair with the wrong pip, brought it to the 5/18 and 0.21 reported above. The
survivor set changed, not just the magnitudes — which is the argument for
checking pip conventions before trusting any cross-currency cost column.

## What is *not* proven here

- **ECB reference rates are not tradable prices.** No bid/ask, no intraday path,
  one fixing per day at 14:15 CET. Signals computed on them cannot be assumed
  executable at them. This alone caps the whole exercise at "hypothesis screen",
  not "backtest".
- **The swap model is an approximation** — annualised bps on the held side,
  accrued per calendar bar, no broker roll schedule, no weekend convention.
  The table above shows this is the assumption the results actually rest on.
- **Layer D cannot value four of six pairs.** A USD base account with only the
  EUR-cross instrument registered has no conversion rate for JPY/CHF/INR
  P&L, so `net_pnl_usd` reads exactly 0.00 rather than failing loudly.
  `pnl_comparable` now flags it and `run_layer_d.py` prints a warning naming the
  affected rows. Registering `USD/JPY`, `USD/CHF`, `USD/INR` rate instruments is
  the fix, and it is deliberately sequenced *after* the statistical verdict, so
  an engine-capability gap does not get mistaken for a trading result.
- **USDINR trades under an RBI regime that makes the retail-momentum premise
  moot** — remittances dominate flow, onshore rupee is hedging-only since the
  April 2025 ETCD change, and LRS excludes margin forex. Its +0.07 is reported
  for completeness, not as a candidate.
- **No walk-forward or purged CV yet**, so nothing here has been tested for
  regime stability out of sample. Given that the in-sample winner is already
  inside the noise band, that test is expected to confirm, not rescue.

## Decision

Do not proceed to signal expansion, live broker wiring, or Layer A thesis
generation on the strength of these numbers. Per the review: no more pairs or
signals to chase survivors — that raises the trial count and moves the null
threshold, which is the failure mode this whole gate exists to catch.

What a stage 2 would need is a *data* upgrade (tick or hourly broker data with
real spreads and roll history), not a *model* upgrade.
