"""Fetch FRED macro series into data/raw.

    uv run python scripts/fetch_fred.py

No API key needed — uses the public fredgraph.csv endpoint.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fxbot.config import RAW_DIR  # noqa: E402
from fxbot.data.fred import SERIES, fetch  # noqa: E402


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failures = []
    for name, series_id in SERIES.items():
        try:
            frame = fetch(series_id)
        except Exception as exc:  # noqa: BLE001
            failures.append((series_id, f"{type(exc).__name__}: {exc}"))
            print(f"FAIL {series_id:<10} {type(exc).__name__}: {exc}")
            continue
        out = RAW_DIR / f"fred_{name}.csv"
        frame.to_csv(out)
        print(f"ok   {series_id:<10} {len(frame):>6} rows  {frame.index.min():%Y-%m-%d} .. "
              f"{frame.index.max():%Y-%m-%d}  -> {out.name}")
    if failures:
        print(f"\n{len(failures)}/{len(SERIES)} series failed — FRED renames ids, verify at "
              f"https://fred.stlouisfed.org")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
