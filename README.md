# fxbot — FX research pipeline (paper only)

A layered research scaffold for systematic FX, assembled from proven open
components rather than a single "AI forex bot" repo. **It has no broker
connection and will not place a trade.** Read *Constraints* before anything else.

## Why this shape

Public "AI forex bot" repos are almost all MT4/MT5 EA wrappers, martingale/grid
systems, or overfit backtests. The useful parts of the problem are separable, so
this project keeps them separate and makes each layer independently falsifiable.

```
Layer C  data       FRED macro + TradingView-exported bars -> parquet cache
Layer B  signals    momentum / mean-reversion / carry / vol-target -> cost-aware backtest
Layer A  research   LLM analyst -> falsifiable theses -> Brier calibration
Layer D  execution  NautilusTrader event-driven skeleton (paper, unconnected)
```

The gate between layers is deliberate. **Layer A does not run until Layer B has a
signal that survives costs.** Most do not, and a language model cannot rescue a
negative-expectancy edge.

## Layout

```
src/fxbot/
  config.py            env + paths
  data/
    schema.py          canonical OHLCV frame contract + validation
    costs.py           spread + swap model  <- edit these numbers
    store.py           parquet cache
    fred.py            keyless FRED CSV fetch
    frankfurter.py     ECB daily reference rates (the feed that works here)
    tradingview.py     ingest of data_get_ohlcv payloads
  signals/library.py   momentum / mean-reversion / carry / vol-target
  backtest/
    engine.py          lag + explicit cost ledger (Layer B)
    configs.py         the 18-configuration set, shared by all stage-1 scripts
    stats.py           Sharpe SE, expected-max, max-T permutation, block bootstrap
    walkforward.py     rolling train/test split, scores the selection procedure
  research/
    thesis.py          schema that forces an invalidation level
    llm.py             OpenAI-compatible client, temperature 0
    calibration.py     Brier score + reliability table
  execution/
    nautilus_backtest.py  Layer D event-driven engine
scripts/
  build_dataset.py     pull ECB daily FX into the cache
  fetch_fred.py        pull macro series
  ingest_tradingview.py
  run_baselines.py     gross vs net, writes reports/baselines.csv
  run_null.py          best-of-18 vs the permutation null  <- the gate
  run_sensitivity.py   which cost assumption breaks the winner
  run_walkforward.py   pick on train, trade on test, score the picker
  run_layer_d.py       re-runs survivors through Nautilus
  run_calibration.py   score the thesis ledger
tests/
  test_engine.py       lookahead, costs, validation, thesis resolution
  test_stats.py        null calibration, power, degenerate-null regression
  test_walkforward.py  no peeking, planted edge, disjoint windows
  test_nautilus.py     Layer D runs, lags, and charges
RESULTS.md             stage-1 numbers, tables and the decision
```

## Quick start

```bash
uv sync
uv run pytest -q                     # 33 tests: lag, costs, null calibration, no-peeking

# 1. real daily FX (works, no key) then:
uv run python scripts/build_dataset.py --years 10

# 2. macro features:
uv run python scripts/fetch_fred.py

# 3. the honest number:
uv run python scripts/run_baselines.py

# 3b. is the winner better than noise's winner? (the actual gate)
uv run python scripts/run_null.py --draws 2000

# 3c. which cost assumption breaks the winner?
uv run python scripts/run_sensitivity.py

# 3d. does picking on in-sample Sharpe transfer out of sample?
uv run python scripts/run_walkforward.py --train 3 --test 1

# 4. event-driven re-check of the survivors:
uv run python scripts/run_layer_d.py

# 5. only after a signal survives step 3b:
cp .env.example .env                 # add OPENAI_BASE_URL / OPENAI_API_KEY
uv run python scripts/run_calibration.py --dry-run
```

## Stage-1 result on this machine

Full write-up with every table: **[RESULTS.md](RESULTS.md)**. Short version —
10 years of ECB daily rates, 6 pairs, placeholder spread/swap from `costs.py`:

```
           pair_signal  sharpe_gross  sharpe_net  trades  cost_drag
  EURUSD/1d meanrev_20          0.40        0.21     516      0.076
USDCHF/1d momentum_200          0.49        0.19      94      0.213
EURJPY/1d momentum_200          0.38        0.13      54      0.201
  USDINR/1d momentum_200         0.47        0.07      47      0.189
  ... 13 more rows, mostly negative net
```

**5 of 18 survive costs, and the best net Sharpe is 0.21 — a number the
family-wise permutation test cannot separate from noise. It sits below all 2000
null draws, so the reported p saturates at its ceiling of 1.00.** Mean reversion
lost 48% of its gross Sharpe to costs; USDINR momentum lost 85%.

The gate is `run_null.py`, not the table above. A single 10-year Sharpe has
SE ≈ 0.32, and *best-of-18* is a second problem on top: under iid Gaussian noise
the expected maximum is ≈ 0.57, and under a circular permutation of our own
returns against our own positions it is **0.89 at the median**. 0.21 loses to
both, so no multiple-comparison arithmetic is needed to close this stage.

Worth knowing, because it is the opposite of the intuitive worry: **the
survivors are carry-fragile, not spread-fragile.** Tripling the assumed spread
costs the winner 0.12 Sharpe; doubling the assumed swap costs 0.13 and flips five
of six negative. Long-hold signals pay spread once and carry every day, so the
estimate that actually decides the result is the swap series — which is exactly
the one ECB fixings say nothing about.

**And the search itself does not transfer.** Rolling 3y train / 1y test across 6
folds: all six train winners scored worse out of sample than in, the picked config
has rank correlation **−0.10** with its next-year result, and pooled out-of-sample
the pick-best procedure scores **−0.44** against **−0.18** for blind
equal-weighting. Per fold it won 3 and lost 3, so this is *no demonstrated value*
rather than measured harm — but a selection rule has to earn its complexity by
beating the simplest alternative, and six consecutive years is not a year or two of
bad luck.

One bug is worth knowing about because it would have been invisible: JPY-quoted
pairs defaulting to a 0.0001 pip made their spread cost ~1e-6 of notional, which
manufactured three fake survivors with Sharpe 0.37–0.47. Fixing the pip size
cut the survivor count from 8 to 5. `tests/test_engine.py` now guards it.

## Getting bars

Free intraday FX history is rate-limited from many hosts. Verified on this box
2026-12-15:

| Source | Status | Gives |
|---|---|---|
| **Frankfurter / ECB** | ✅ works, no key | daily **close-only** since 1999 |
| **FRED** | ✅ works, no key | macro series |
| Dukascopy | ❌ `429` persistent | tick + real bid/ask |
| Yahoo / Stooq | ❌ `429` / JS wall | — |
| TradingView MCP | ⚠️ snap fails GL init, CDP hangs | ≤500 bars OHLC |

TradingView is capped at 500 bars and only returns what the loaded chart has, so
it cannot bootstrap history. **ECB reference rates are the working feed** — and
they are a *reference* rate: one fixing a day at 14:15 CET, no bid/ask, no
intraday path. Signals computed on them cannot be assumed executable at them, so
this whole stage is a hypothesis screen rather than a backtest. Any edge that
depends on touching a level intra-bar is simply invalid on this data.

Dukascopy is the only source with a true bid/ask series. Without it you are
trusting the spread constant in `costs.py`, which is the number most likely to
be wrong.

## Layer D caveat

Nautilus 1.231 gives a USD base account no conversion path for a JPY/CHF/INR
settlement. It does not error — the account report keeps printing the starting
balance, so `net_pnl_usd` reads a flattering, meaningless `0.00` while the orders
and fills underneath are real.

`convert_realized_pnl()` works around it: realised P&L comes from the *positions*
report and is divided by the cached USD/<quote> fixing on the day each position
closed. Every row carries `pnl_source`:

| value | meaning |
|---|---|
| `account` | quote is USD, the engine's own number |
| `converted_positions` | hand-converted; both legs are daily ECB fixings, so it is a mark, not an executable conversion |
| `unavailable` | no rate series cached — a missing input, never a flat result |

Commission stays grouped per currency for the same reason — adding a JPY and a
USD double together is meaningless.

## Constraints

- **Legal (India).** Leveraged spot forex from India through the brokers these
  tools target is not permitted — RBI maintains an Alert List of such
  platforms, electronic gold/forex trading was narrowed to hedging-only in
  April 2025, and LRS does not cover margin forex. Tradeable FX from India means
  an onshore exchange (NSE/BSE currency derivatives) or hedging real exposure via
  an AD bank. This repo is for research and paper execution only.
- **Base rate.** ESMA and SEBI retail studies both show a large majority of
  retail leveraged traders lose money. Default assumption is negative
  expectancy until calibration says otherwise.
- **Costs are placeholders.** Every number in `data/costs.py` is a guess until
  you replace it with fills you could actually get. A backtest is only as honest
  as that file.
- **No per-tick LLM.** Layer A runs once per pair per day. It is slow,
  non-reproducible at temperature > 0, and costly otherwise.
- **500 bars is thin.** Roughly two years of daily bars. Do not read a Sharpe
  from that as evidence of anything.
- **Verify upstream repos.** This scaffold vendors nothing. If you clone
  `ai-hedge-fund` or `TradingAgents` for reference, check their current licenses
  and activity yourself before building on them.

## What is proven here vs not

| Claim | Status |
|---|---|
| Lag prevents lookahead | tested in `tests/test_engine.py` |
| Costs always reduce equity | tested |
| JPY-quoted pairs are charged a real spread | tested (regression) |
| Thesis resolution is first-touch, not editorial | tested |
| Data validation rejects bad candles | tested |
| Layer D runs, lags, and charges | tested in `tests/test_nautilus.py` |
| Layer D never reports an unconverted quote as a flat 0.00 | tested — returns None, and `pnl_source` names the reason |
| The permutation null is non-degenerate | tested (regression — rolling positions, not net returns) |
| FWER test neither over- nor under-declares | calibrated on 5×18 noise replicates + a planted edge |
| FRED + ECB feeds work from this host | verified live 2026-12-15 |
| **Any signal has edge net of costs** | **rejected** — best Sharpe 0.21 over 18 tries, below all 2000 permutation null draws |
| Selection transfers out of sample | **no evidence that it does** — 6/6 train winners worse OOS than in; pick-best −0.44 vs equal-weight −0.18 pooled (paired t −0.46, 5 df) |
| Walk-forward does not peek at the test window | tested (planted regime flip must lose out of sample) |
| Which cost assumption the survivors depend on | measured: swap, not spread (2× swap flips 5 of 6 negative) |
| The LLM layer adds calibration value | **not established** — Layer A is scaffolded, unrun |
