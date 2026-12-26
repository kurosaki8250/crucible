"""Environment-driven settings.

Nothing here reads a config file on import: paths are resolved lazily so tests
can point ``CRUCIBLE_HOME`` at a temporary directory.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from crucible.util import finite_number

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
    unknown_model_price: str = "zero"  # "zero" or "error"
    max_retries: int = 2
    bootstrap_resamples: int = 1000

    def ensure_dirs(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.trajectories_dir.mkdir(parents=True, exist_ok=True)

    def price_status(self, model: str) -> str:
        return "known" if model in self.model_prices or model.startswith("offline-") else "unknown"

    def price(self, model: str) -> tuple[float, float]:
        """Return (input, output) USD per 1k tokens.

        Offline reference models are explicitly free. Unknown hosted models are
        free only when ``unknown_model_price == 'zero'``; in ``'error'`` mode
        they fail closed so an unpriced model cannot win a cost tie-break.
        """
        if model in self.model_prices or model.startswith("offline-"):
            return self.model_prices.get(model, (0.0, 0.0))
        if self.unknown_model_price == "error":
            raise ValueError(
                f"no price configured for model {model!r}; set CRUCIBLE_MODEL_PRICES "
                "or CRUCIBLE_UNKNOWN_MODEL_PRICE=zero"
            )
        return (0.0, 0.0)


def _load_model_prices(raw: str | None) -> dict[str, tuple[float, float]]:
    prices = dict(DEFAULT_MODEL_PRICES)
    if not raw:
        return prices
    try:
        path = Path(raw)
        text = path.read_text(encoding="utf-8") if path.is_file() else raw
    except OSError:
        text = raw
    loaded = json.loads(text)
    if not isinstance(loaded, dict):
        raise ValueError("CRUCIBLE_MODEL_PRICES must be a JSON object")
    for model, pair in loaded.items():
        if not isinstance(model, str) or not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"invalid price entry for {model!r}: expected [input, output]")
        prices[model] = (
            finite_number(pair[0], f"price[{model}].input"),
            finite_number(pair[1], f"price[{model}].output"),
        )
        if prices[model][0] < 0 or prices[model][1] < 0:
            raise ValueError(f"price entry for {model!r} must be non-negative")
    return prices


def get_settings(home: str | Path | None = None) -> Settings:
    if home is None:
        home = os.environ.get("CRUCIBLE_HOME", str(REPO_ROOT / ".crucible"))
    home_path = Path(home).expanduser().resolve()
    unknown = os.environ.get("CRUCIBLE_UNKNOWN_MODEL_PRICE", "zero").strip().lower()
    if unknown not in ("zero", "error"):
        raise ValueError("CRUCIBLE_UNKNOWN_MODEL_PRICE must be 'zero' or 'error'")
    return Settings(
        home=home_path,
        tasks_dir=REPO_ROOT / "tasks",
        results_dir=home_path / "results",
        trajectories_dir=home_path / "trajectories",
        db_path=home_path / "crucible.db",
        model_prices=_load_model_prices(os.environ.get("CRUCIBLE_MODEL_PRICES")),
        unknown_model_price=unknown,
    )
