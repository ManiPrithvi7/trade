"""Rolling walk-forward: pick on train, trade on test, and score the picker.

    uv run python scripts/run_walkforward.py [--train 3] [--test 1]

The number that matters is the rank correlation between in-sample and
out-of-sample Sharpe, not the out-of-sample Sharpe of the winner. A procedure
whose selection has no relationship to next-year results cannot be rescued by
more data — it will keep selecting noise at any sample size.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.backtest.configs import iter_configs  # noqa: E402
from fxbot.backtest.stats import sharpe, sharpe_se  # noqa: E402
from fxbot.backtest.walkforward import walk_forward  # noqa: E402
from fxbot.config import REPORTS_DIR  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=float, default=3.0, help="train window in years")
    parser.add_argument("--test", type=float, default=1.0, help="test step in years")
    args = parser.parse_args()

    configs = iter_configs()
    if not configs:
        print("no cached configs — run scripts/build_dataset.py first")
        return 1

    res = walk_forward(configs, train_years=args.train, test_years=args.test)
    years = len(res.oos_selected) / 252.0
    span = (res.folds[-1].test_end - res.folds[0].train_start).days / 365.25

    print(
        f"\n=== rolling {args.train:g}y train / {args.test:g}y test, "
        f"{len(res.folds)} folds over {span:.1f} years ==="
    )
    print(f"{'fold':>4}  {'train window':<21} {'chosen':<26} {'in-shp':>7} {'oos-shp':>8} "
          f"{'eqw-shp':>8} {'oos ret':>8} {'oos rank':>9} {'rank IC':>7}")
    for f in res.folds:
        window = f"{f.train_start.date()} .. {f.train_end.date()}"
        print(
            f"{f.n:>4}  {window:<21} {f.chosen:<26} {f.train_sharpe:>+7.3f} "
            f"{f.oos_sharpe:>+8.3f} {f.eq_sharpe:>+8.3f} {f.oos_total_return:>+7.1%} "
            f"{f.oos_rank:>4}/{f.n_configs:<4} {f.rank_ic:>+7.2f}"
        )

    sel = sharpe(res.oos_selected)
    eq = sharpe(res.oos_equal_weight)
    print(
        f"\nout-of-sample, {years:.1f} years pooled across {len(res.folds)} folds:"
        f"\n  pick-best-on-train : Sharpe {sel:+.3f}  (SE {sharpe_se(res.oos_selected):.3f})"
        f"\n  equal-weight, no search : Sharpe {eq:+.3f}  (SE {sharpe_se(res.oos_equal_weight):.3f})"
    )
    print(
        f"\nmean rank IC (does in-sample rank predict out-of-sample rank?) : "
        f"{res.mean_rank_ic:+.3f}"
    )
    print(f"train winner in the OOS top half : {res.selected_hit_rate:.0%} of folds")

    delta = pd.Series([f.oos_sharpe - f.eq_sharpe for f in res.folds])
    wins = int((delta > 0).sum())
    t_stat = delta.mean() / (delta.std(ddof=1) / len(delta) ** 0.5)
    print(
        f"selected minus equal-weight, per fold : mean {delta.mean():+.3f}, "
        f"median {delta.median():+.3f}, {wins}/{len(delta)} folds ahead"
        f"\n  paired t = {t_stat:+.2f} on {len(delta) - 1} df — too few folds to call the "
        f"gap either way"
    )

    distinct = pd.Series([f.chosen for f in res.folds]).value_counts()
    print(f"configs the search kept choosing : "
          f"{', '.join(f'{k} x{v}' for k, v in distinct.items())}")

    verdict = (
        "selection carries information"
        if res.mean_rank_ic > 0.15 and sel > eq
        else "selection is noise — in-sample rank neither predicts out-of-sample "
        "rank nor reliably beats weighting everything the same"
    )
    print(f"\nVERDICT: {verdict}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([vars(f) for f in res.folds]).to_csv(
        REPORTS_DIR / "walkforward.csv", index=False
    )
    res.oos_selected.rename("selected").to_frame().join(
        res.oos_equal_weight.rename("equal_weight")
    ).to_csv(REPORTS_DIR / "walkforward_oos.csv")
    print(f"wrote {REPORTS_DIR / 'walkforward.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
