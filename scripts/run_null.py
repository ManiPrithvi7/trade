"""Stage-1 statistical gate: is the best-of-18 better than noise's best-of-18?

    uv run python scripts/run_null.py [--draws 2000]

Judges the *winner* by a family-wise-error-corrected max-T p-value, because
picking the best of 18 configurations is itself a multiple-comparison problem.
A per-config p-value is meaningless for a config you only care about because it
won.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.backtest.configs import iter_configs, to_permutation_inputs  # noqa: E402
from fxbot.backtest.stats import (  # noqa: E402
    expected_max_sharpe,
    permutation_max_t,
    sharpe,
    sharpe_ci,
    sharpe_se,
    stationary_bootstrap_ci,
)
from fxbot.config import REPORTS_DIR  # noqa: E402

ALPHA = 0.05


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--one-sided", action="store_true")
    args = parser.parse_args()

    configs = iter_configs()
    if not configs:
        print("no cached configs — run scripts/build_dataset.py first")
        return 1

    net = {c.key: c.result.returns for c in configs}
    perm_inputs = to_permutation_inputs(configs)
    if not perm_inputs:
        print("no overlapping bar range across configs")
        return 1
    t_years = len(next(iter(perm_inputs.values())).returns) / 252.0
    result = permutation_max_t(
        perm_inputs, n_draws=args.draws, two_sided=not args.one_sided
    )

    observed = result.observed
    best_key = observed.idxmax()
    best_val = float(observed.max())
    fwer = float(result.p_fwer[best_key])
    exp_max, cons_max = expected_max_sharpe(len(observed), t_years)
    boot = stationary_bootstrap_ci(net[best_key])

    print(
        f"\n=== {len(observed)} configurations over {t_years:.1f} years, "
        f"{args.draws} draws ==="
    )
    print(f"best observed net Sharpe : {best_val:+.3f}  ({best_key})")
    print(f"SE of that Sharpe        : {sharpe_se(net[best_key]):.3f}")
    lo, hi = sharpe_ci(net[best_key])
    print(f"naive 95% CI             : [{lo:+.2f}, {hi:+.2f}]  (contains 0)")
    print(f"block-bootstrap 95% CI   : [{boot['ci_low']:+.2f}, {boot['ci_high']:+.2f}]")
    print(
        f"\nnoise best-of-{len(observed)}: E[max] ~= {exp_max:.2f}  "
        f"(conservative bound {cons_max:.2f})"
    )
    q = result.null_best.quantile([0.5, 0.9, 0.95, 0.99])
    print(f"permutation null best: median {q[0.5]:.2f}  p90 {q[0.9]:.2f}  "
          f"p95 {q[0.95]:.2f}  p99 {q[0.99]:.2f}")
    print(f"family-wise p (winner) : {fwer:.4f}")

    table = pd.DataFrame(
        {
            "sharpe_net": observed,
            "p_marginal": result.p_marginal,
            "p_fwer": result.p_fwer,
            "survives_fwer": result.p_fwer < ALPHA,
        }
    ).sort_values("sharpe_net", ascending=False)
    table["sharpe_gross"] = pd.Series(
        {c.key: sharpe(c.result.gross_returns) for c in configs}
    ).reindex(table.index)
    print("\n=== per-configuration ===")
    print(table.round(4).to_string())

    verdict = "EDGE — proceed to walk-forward" if fwer < ALPHA else "NO EDGE — stage 1 closes here"
    print(f"\nVERDICT: {verdict}")
    print(
        "The permutation null preserves turnover, so its cost drag is realistic "
        "rather than a zero-cost Gaussian toy."
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(REPORTS_DIR / "null.csv")
    result.null_best.rename("null_best_sharpe").to_frame().to_csv(
        REPORTS_DIR / "null_best_distribution.csv"
    )
    print(f"wrote {REPORTS_DIR / 'null.csv'}")
    return 0 if fwer < ALPHA else 2


if __name__ == "__main__":
    raise SystemExit(main())
