"""Score logged theses against cached price bars.

    uv run python scripts/run_calibration.py --dry-run   # no LLM call, just score
    uv run python scripts/run_calibration.py --generate  # needs Layer A configured
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.config import REPORTS_DIR, Settings  # noqa: E402
from fxbot.data.schema import Instrument  # noqa: E402
from fxbot.data.store import BarStore  # noqa: E402
from fxbot.research.calibration import (  # noqa: E402
    LEDGER,
    brier,
    load_theses,
    reliability_table,
    resolve,
)


def _bars_for(store: BarStore, pair: str) -> pd.DataFrame | None:
    """First cached frame whose symbol matches the thesis pair."""
    wanted = pair.upper().replace("/", "")
    for key in store.list():
        symbol, timeframe, source = key.rsplit("_", 2)
        if symbol.upper() != wanted:
            continue
        frame = store.read(Instrument(symbol, timeframe, source))
        if frame is not None and not frame.empty:
            return frame
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="score existing theses only")
    parser.add_argument("--generate", action="store_true", help="ask Layer A for new theses")
    args = parser.parse_args()

    if args.generate:
        settings = Settings.load()
        if not settings.llm.configured:
            print("--generate needs OPENAI_BASE_URL and OPENAI_API_KEY in .env")
            return 1
        print("--generate is intentionally unimplemented in stage 1: the gate is that a "
              "Layer B signal must survive costs first. Run scripts/run_baselines.py.")
        return 1

    if not LEDGER.exists():
        print(f"No thesis ledger at {LEDGER}.")
        print("Stage-1 order matters: prove a signal survives costs in run_baselines.py "
              "before logging LLM theses.")
        return 1

    theses = load_theses()
    store = BarStore()
    outcomes = []
    unresolved = 0
    for thesis in theses:
        bars = _bars_for(store, thesis.pair)
        if bars is None:
            print(f"no cached bars for {thesis.pair}, skipping")
            continue
        outcome = resolve(thesis, bars)
        if outcome is None:
            unresolved += 1
        else:
            outcomes.append(outcome)

    stats = brier(outcomes)
    print(f"\ntheses logged: {len(theses)}   resolved: {stats['n']:.0f}   live: {unresolved}")
    if stats["n"] == 0:
        print("Nothing resolved yet — a forecast needs to pass its horizon before it scores.")
        return 0

    print(f"Brier score : {stats['brier']:.4f}   (0.25 = coin flip, lower is better)")
    print(f"vs baseline : {stats['vs_baseline']:+.4f}   (negative = worse than no opinion)")
    print(f"predicted   : {stats['mean_predicted']:.3f}   realised: {stats['realized_rate']:.3f}")
    if stats["n"] < 30:
        print(f"\nn={stats['n']:.0f} is far too few to conclude anything. Keep logging.")

    table = reliability_table(outcomes)
    print("\n=== reliability (predicted vs realised per bucket) ===")
    print(table.to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "reliability.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
