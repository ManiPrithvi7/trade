"""Local parquet cache. Sources write once, everything reads from here."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fxbot.config import PARQUET_DIR, ensure_dirs
from fxbot.data.schema import Instrument, assert_clean, read_cache


class BarStore:
    def __init__(self, root: Path = PARQUET_DIR) -> None:
        self.root = root
        ensure_dirs()

    def path(self, inst: Instrument) -> Path:
        return self.root / f"{inst.key}.parquet"

    def write(self, inst: Instrument, frame: pd.DataFrame) -> Path:
        assert_clean(frame, inst.key)
        target = self.path(inst)
        out = frame.copy()
        out.insert(0, "time", out.index)
        out.reset_index(drop=True).to_parquet(target, index=False)
        return target

    def read(self, inst: Instrument) -> pd.DataFrame | None:
        target = self.path(inst)
        return read_cache(target) if target.exists() else None

    def list(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.parquet"))
