"""Configuration for the FX research pipeline.

Paper/research only. Nothing here connects to a broker.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PARQUET_DIR = DATA_DIR / "parquet"
REPORTS_DIR = ROOT / "reports"


def _load_dotenv() -> None:
    """Populate os.environ from .env without overriding real env vars."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv()


@dataclass(frozen=True)
class LLMSettings:
    """OpenAI-compatible endpoint used by the Layer A analyst nodes."""

    base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    )
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    model: str = field(default_factory=lambda: os.getenv("FXBOT_MODEL", "gpt-4o-mini"))
    timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("FXBOT_LLM_TIMEOUT", "120"))
    )

    @property
    def configured(self) -> bool:
        return bool(self.api_key) and bool(self.base_url)


@dataclass(frozen=True)
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings)
    parquet_dir: Path = PARQUET_DIR
    raw_dir: Path = RAW_DIR
    reports_dir: Path = REPORTS_DIR

    @classmethod
    def load(cls) -> "Settings":
        return cls()


def ensure_dirs() -> None:
    for path in (RAW_DIR, PARQUET_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
