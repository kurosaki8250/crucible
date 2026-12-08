"""Environment-driven settings.

Nothing here reads a config file on import: paths are resolved lazily so tests
can point ``CRUCIBLE_HOME`` at a temporary directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# USD per 1k tokens, (input, output). Local models are free; keep the entry so
# the report can say "$0 API cost" instead of showing a blank.
DEFAULT_MODEL_PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.00015, 0.00060),
    "gpt-4o": (0.00250, 0.01000),
    "gpt-4.1-mini": (0.00040, 0.00160),
    "gpt-4.1": (0.00200, 0.00800),
    "o4-mini": (0.00110, 0.00440),
}


@dataclass(frozen=True)
class Settings:
    home: Path
    tasks_dir: Path
    results_dir: Path
    trajectories_dir: Path
    db_path: Path
    model_prices: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_MODEL_PRICES)
    )
    max_retries: int = 2
    bootstrap_resamples: int = 1000

    def ensure_dirs(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.trajectories_dir.mkdir(parents=True, exist_ok=True)

    def price(self, model: str) -> tuple[float, float]:
        """Return (input, output) USD per 1k tokens; unknown models are free."""
        return self.model_prices.get(model, (0.0, 0.0))


def get_settings(home: str | Path | None = None) -> Settings:
    if home is None:
        home = os.environ.get("CRUCIBLE_HOME", str(REPO_ROOT / ".crucible"))
    home_path = Path(home).expanduser().resolve()
    return Settings(
        home=home_path,
        tasks_dir=REPO_ROOT / "tasks",
        results_dir=home_path / "results",
        trajectories_dir=home_path / "trajectories",
        db_path=home_path / "crucible.db",
    )
