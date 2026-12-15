# Stage 1 results — daily FX trend/mean-reversion on ECB reference rates

Measured 2026-12-15. Every number below is reproducible with:

```
uv run python scripts/build_dataset.py
uv run python scripts/run_baselines.py
uv run python scripts/run_null.py --draws 2000
uv run python scripts/run_sensitivity.py
uv run python scripts/run_walkforward.py --train 3 --test 1
uv run python scripts/run_layer_d.py
```

## Verdict

**No edge. Stage 1 closes here.** The best of 18 configurations nets Sharpe
**+0.21** over 10.1 years, and the family-wise permutation test gives it
**p = 1.00** — the test's ceiling, reached because the observed statistic sits
below *every* null draw ([what that does and does not mean](#what-p--100-does-and-does-not-mean)).
The rolling walk-forward then settles the procedural question: selecting on
in-sample Sharpe has rank correlation **−0.10** with next-year results and pooled
**−0.44** out-of-sample against **−0.18** for blind equal-weighting. The search
bought nothing.

### What p = 1.00 does and does not mean

It is a saturated value, not a probability. `p_fwer` is
`(#{draws whose best-of-18 ≥ observed} + 1) / (n_draws + 1)`, so it cannot exceed
1.00 and cannot fall below 1/2001 at 2000 draws. Reading "1.00" as
"100% chance of no edge" is wrong in both directions — it is a resolution
limit, not a posterior.

What the distribution actually shows is stronger than the ceiling suggests:

| permutation null, best-of-18 | value |
|---|---|
| minimum over 2000 draws | **0.397** |
| 1st percentile | 0.542 |
| median | 0.888 |
| 95th percentile | 1.316 |
| maximum | 3.644 |
| observed winner | **+0.212** |

The observed statistic is below the **minimum** across all 2000 draws, at the 0.0
percentile of the null distribution — not merely below its median. The
uncontested version of the claim in one sentence: *the best configuration this
search could find is worse than the worst outcome a cut-off-the-links shuffle
produced in 2000 tries.* The marginal (uncorrected) p of 0.56 for the same
config says the individual result is unremarkable even before multiplicity is
considered.

## What was run

- **Data**: ECB reference rates via the keyless Frankfurter API — 6 pairs
  (EURUSD, GBPUSD, USDJPY, USDCHF, EURJPY, USDINR), 2557 daily bars each,
  2016-12-16 → 2026-12-14 (10.1 years).
- **Signals**: `momentum_90`, `momentum_200` (12-1 skip-1 style), `meanrev_20`
  (20-day z-score fade). 6 pairs × 3 signals = **18 configurations**, one
  definition shared by all five stage-1 scripts
  (`src/fxbot/backtest/configs.py`).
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
| permutation null best-of-18: minimum | **0.40** |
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

The permutation is the honest test, and it is not close. To be exact about the
margin: the observed +0.212 sits below the **minimum** of all 2000 draws (0.397),
so the reported p is the test's ceiling rather than a measurement — see
[What p = 1.00 does and does not mean](#what-p--100-does-and-does-not-mean).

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

## Walk-forward — the search bought nothing

Rolling 3-year train / 1-year test, 6 folds, warmup bars excluded (`scripts/run_walkforward.py`).

| fold | train window | chosen on train | in-S Sharpe | OOS Sharpe | equal-weight OOS | OOS rank | rank IC |
|---|---|---|---|---|---|---|---|
| 0 | 2017-09-29 → 2020-09-16 | USDINR/1d momentum_90 | +0.18 | −1.61 | −0.79 | 16/18 | +0.21 |
| 1 | 2018-09-26 → 2021-09-09 | EURJPY/1d momentum_200 | +0.49 | −0.88 | +1.33 | 15/18 | −0.71 |
| 2 | 2019-09-23 → 2022-08-31 | USDJPY/1d momentum_90 | +0.52 | −0.19 | −0.17 | 10/18 | −0.34 |
| 3 | 2020-09-17 → 2023-08-24 | GBPUSD/1d meanrev_20 | +0.90 | −0.43 | −1.67 | 8/18 | −0.03 |
| 4 | 2021-09-10 → 2024-08-20 | EURUSD/1d meanrev_20 | +0.54 | +0.12 | −0.07 | 8/18 | +0.08 |
| 5 | 2022-09-01 → 2025-08-15 | EURUSD/1d meanrev_20 | +0.95 | +0.08 | −0.23 | 9/18 | +0.22 |

Pooled out-of-sample over the 6 test years:

| procedure | OOS Sharpe | uncertainty |
|---|---|---|
| pick the best-of-18 on train, trade it next year | **−0.438** | SE 0.427 |
| equal-weight all 18, no selection at all | −0.177 | SE 0.411 |
| selected − equal-weight | **−0.261** | paired t −0.46 on 5 df, over the 6 fold gaps |

Three things to read off this, in descending order of confidence:

**1. Every train winner did worse out of sample than in.** All six, not five:
+0.18 → −1.61, +0.49 → −0.88, +0.52 → −0.19, +0.90 → −0.43, +0.54 → +0.12,
+0.95 → +0.08. Chasing the in-sample maximum is chasing something that reverts.

**2. In-sample rank carries no usable information.** Mean rank information
coefficient **−0.097** — on the wrong side of zero, swinging from −0.71 to +0.22
across folds. The train winner also finished in the out-of-sample top half in
exactly 3 of 6 (ranks 16, 15, 10, 8, 8, 9 of 18), which is what chance looks like.

**3. Selection did not beat the control, and its misses were bigger than its
hits.** Pooled, the picked config scored −0.44 where blind equal-weighting scored
−0.18. Per fold the picker won 3 and lost 3 (deltas −0.82, −2.21, −0.02, +1.24,
+0.19, +0.31), the median delta is +0.08, and the mean of −0.22 has a paired
t of −0.46. The pooled deficit is a tail effect: when the pick was wrong it was
wrong by two Sharpe points. That is the arithmetic of choosing a maximum from a
noisy set — you systematically pick the config whose noise was largest that window
— and it shows up in the downside rather than the average.

**Precision caveat.** Six folds is a small sample for every statistic in this
section. The −0.10 rank IC is a mean of values spread from −0.71 to +0.22, and the
mean fold gap of −0.22 has a paired *t* of −0.46 on 5 degrees of freedom — this
sample cannot resolve the difference in either direction. So the section does not
prove that searching *harms*; it shows that searching **failed to demonstrate
value**, six years running, against the simplest possible alternative. For a gate
that distinction does not matter — a selection rule has to earn its complexity by
beating equal-weighting, and it did not. What is *not* supported is the stronger
phrasing "selection is known to hurt by 0.10 of rank or 0.26 of Sharpe".

Note also that `EURUSD/1d meanrev_20` — the whole-decade winner from the gate
above — was the train winner in only 2 of 6 folds, and earned +0.12 and +0.08 in
those. Even the surviving 0.21 is a decade-average that no sub-period reliably
owned.

Why there is no purging or embargo here, which is deliberate: the signals are
fixed rules and nothing is fitted, so a position at the start of a test window
depending on train-window prices is ordinary causality, not leakage. Adding an
embargo "because walk-forward has one" would only discard data. What *does* need
protecting is the selection step, so train and test windows are disjoint and the
engine is run once over the full series with the return ledger sliced — otherwise
the boundary bar gets charged its turnover twice. `tests/test_walkforward.py`
plants a regime flip and asserts the honest fold picks the config that loses
out of sample; a peeking implementation would score a comfortable positive
number there.

## Layer D — the event-driven engine reproduces the same sign

`scripts/run_layer_d.py`, 100,000 USD base account, 1 lot per unit of target
position, 50 ms latency, fees folded into the taker side:

| config | Layer B net Sharpe | orders | fills | net P&L (USD) | return | pnl_source |
|---|---|---|---|---|---|---|
| USDCHF/1d momentum_200 | 0.19 | 95 | 94 | +24,024 | +24.0% | converted_positions |
| EURJPY/1d momentum_200 | 0.13 | 55 | 54 | +9,311 | +9.3% | converted_positions |
| USDINR/1d momentum_200 | 0.07 | 48 | 47 | +7,371 | +7.4% | converted_positions |
| EURUSD/1d meanrev_20 | 0.21 | 516 | 516 | +4,596 | +4.6% | account |
| GBPUSD/1d meanrev_20 | 0.10 | 528 | 528 | +2,877 | +2.9% | account |

Three of these were blank before the currency fix, so this is the first time all
five survivors have been comparable. The magnitudes are consistent with the
Layer B net returns rather than contradicting them, which is the point of running
the second engine at all.

Read it as a plumbing check, not as a performance figure: 1 lot is fixed notional
rather than volatility-scaled, the half-spread is charged as a taker fee because
ECB data has no bid/ask, and the engine sees no intraday path so nothing can be
stopped out. It is an upper bound on what Layer B's ledger would have kept, sitting
on top of configurations the permutation gate already rejected.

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
- **Layer D could not value non-USD quotes, and now can — by hand.** A USD base
  account in Nautilus 1.231 has no conversion path for a JPY/CHF/INR settlement:
  the account report keeps printing the starting balance, so `net_pnl_usd` read a
  flat 0.00 for three of five survivors while 94, 54 and 47 fills had genuinely
  occurred. `convert_realized_pnl()` now takes realised P&L from the *positions*
  report and divides by the cached USD/<quote> fixing on the day each position
  closed, and every row carries a `pnl_source` of `account`,
  `converted_positions` or `unavailable` — the last being a missing input, never
  a flat result. Both legs of that division are still daily ECB reference rates,
  so it is a mark, not an executable conversion.
- **USDINR trades under an RBI regime that makes the retail-momentum premise
  moot** — remittances dominate flow, onshore rupee is hedging-only since the
  April 2025 ETCD change, and LRS excludes margin forex. Its +0.07 is reported
  for completeness, not as a candidate.
- **Out-of-sample stability is now measured, and selection showed no value** — see
  the walk-forward section. All six train winners scored worse out of sample than
  in, in-sample rank has no usable correlation with next-year rank, and the picker
  never got ahead of blind equal-weighting on the pooled six years. A longer history
  would sharpen an estimate of something already measured as noise.

## Decision

**Stage 1 is closed.** Do not proceed to signal expansion, live broker wiring, or
Layer A thesis generation on the strength of these numbers. Three independent
gates agree: the winner's confidence interval straddles zero, the family-wise
permutation test puts it below every one of 2000 null draws, and out-of-sample
selection fails to beat the no-selection control.

**No more pairs or signals to chase survivors.** That raises the trial count and
moves the null threshold, which is the failure mode this gate exists to catch. The
`tests/test_stats.py` tripwire on `SIGNALS` is there to make the choice explicit.

**No single "theory-driven" signal on this data either.** With the walk-forward
showing selection itself is the problem and ECB fixings being non-executable, one
hand-picked hypothesis on the same series is still a hypothesis screen with no
execution path — it just looks more dignified. If a theory deserves a test, it
deserves a feed that can be traded.

### What a Stage 2 has to clear

The burden is on the data feed, not the model. More history on the same
non-executable fixing buys nothing: it sharpens an estimate of something already
measured to be indistinguishable from noise. A new feed is worth wiring only if it
can be held to all three of:

1. **a permutation gate against its own empirical null** — not the iid-Gaussian
   bound, which this dataset shows is ~1.5× too generous;
2. **a selection rule that beats equal-weighting out of sample** — i.e. the search
   has to add value over not searching, tested fold by fold;
3. **a swap model backed by real broker roll history** — because the sensitivity
   sweep shows carry, not spread, is what decides whether these survivors live.

Anything short of all three is not a Stage 2.

### What carries forward

The pipeline is the asset, not the result. `iter_configs` as the single trial
enumeration, the max-T permutation harness, the cost-sensitivity sweep, the
walk-forward with its boundary handling and no-peeking test, and the
`pnl_source` discipline in Layer D are all reusable against whatever hypothesis
comes next. `EURUSD/1d meanrev_20` is not.
