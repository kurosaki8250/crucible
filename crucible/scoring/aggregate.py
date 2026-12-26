"""Aggregation: task pass rates, suite score, bootstrap intervals.

The unit of uncertainty is the **task**, not the trial: seeds of the same task
are correlated by construction, so resampling trials would understate the
interval. This is a cluster bootstrap over tasks.
"""

from __future__ import annotations

import random
from collections import defaultdict


def task_pass_rates(trials: list[dict]) -> dict[str, dict]:
    """Group trials by task -> {passes, n, score}."""
    grouped: dict[str, list[bool]] = defaultdict(list)
    for trial in trials:
        if trial.get("status") == "error":
            continue
        grouped[trial["task_id"]].append(bool(trial["passed"]))
    return {
        task_id: {
            "passes": sum(1 for p in passes if p),
            "n": len(passes),
            "score": sum(1 for p in passes if p) / len(passes) if passes else 0.0,
        }
        for task_id, passes in grouped.items()
    }


def weighted_score(rates: dict[str, dict], weights: dict[str, float]) -> float:
    total_weight = sum(weights.get(task_id, 1.0) for task_id in rates)
    if total_weight == 0:
        return 0.0
    return sum(
        rates[task_id]["score"] * weights.get(task_id, 1.0) for task_id in rates
    ) / total_weight


def _draw_score(rng: random.Random, entry: dict, seed_variance: bool) -> float:
    """Draw a task's pass rate with seed-level uncertainty.

    First draw a pass probability from a Jeffreys-smoothed Beta posterior over
    the observed ``passes/n``, then resample ``n`` Bernoulli seeds from it. This
    prevents a small all-pass or all-fail sample from producing a spurious zero
    width interval, while staying dependency-free on Python 3.10+.
    """
    observed = float(entry["score"])
    if not seed_variance:
        return observed
    n = int(entry.get("n", 0))
    if n <= 0:
        return observed
    passes = int(entry.get("passes", round(observed * n)))
    probability = rng.betavariate(passes + 0.5, n - passes + 0.5)
    return sum(1 for _ in range(n) if rng.random() < probability) / n


def bootstrap_ci(
    rates: dict[str, dict],
    weights: dict[str, float],
    *,
    resamples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    seed_variance: bool = True,
) -> tuple[float, float]:
    """Hierarchical bootstrap: resample tasks, then seeds within each task."""
    task_ids = sorted(rates)
    if not task_ids:
        return (0.0, 0.0)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(resamples):
        draw = [rng.choice(task_ids) for _ in task_ids]
        total = sum(weights.get(task_id, 1.0) for task_id in draw)
        if total == 0:
            samples.append(0.0)
            continue
        samples.append(
            sum(
                _draw_score(rng, rates[task_id], seed_variance)
                * weights.get(task_id, 1.0)
                for task_id in draw
            )
            / total
        )
    samples.sort()
    lo = samples[int((alpha / 2) * len(samples))]
    hi = samples[min(len(samples) - 1, int((1 - alpha / 2) * len(samples)))]
    return (round(lo, 4), round(hi, 4))


def paired_difference(
    rates_a: dict[str, dict],
    rates_b: dict[str, dict],
    *,
    weights: dict[str, float] | None = None,
    resamples: int = 1000,
    seed: int = 0,
    seed_variance: bool = True,
) -> dict:
    """Paired per-task difference A - B with a bootstrap interval.

    Only tasks present in both runs are compared, which is why the runner always
    evaluates agents on the same tasks and seeds. Weights match the suite score,
    so a weighted suite and its comparison cannot disagree about the estimand.
    """
    shared = sorted(set(rates_a) & set(rates_b))
    if not shared:
        return {"delta": 0.0, "ci": (0.0, 0.0), "tasks": 0, "conclusive": False}
    weights = weights or {}

    def weight(task_id: str) -> float:
        return float(weights.get(task_id, 1.0))

    total_weight = sum(weight(task_id) for task_id in shared)
    if total_weight == 0:
        return {"delta": 0.0, "ci": (0.0, 0.0), "tasks": len(shared), "conclusive": False}

    diffs = {task_id: rates_a[task_id]["score"] - rates_b[task_id]["score"] for task_id in shared}
    delta = sum(weight(task_id) * diffs[task_id] for task_id in shared) / total_weight
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        draw = [rng.choice(shared) for _ in shared]
        draw_weight = sum(weight(task_id) for task_id in draw)
        if draw_weight == 0:
            samples.append(0.0)
            continue
        samples.append(
            sum(
                weight(task_id)
                * (
                    _draw_score(rng, rates_a[task_id], seed_variance)
                    - _draw_score(rng, rates_b[task_id], seed_variance)
                )
                for task_id in draw
            )
            / draw_weight
        )
    samples.sort()
    lo = samples[int(0.025 * len(samples))]
    hi = samples[min(len(samples) - 1, int(0.975 * len(samples)))]
    return {
        "delta": round(delta, 4),
        "ci": (round(lo, 4), round(hi, 4)),
        "tasks": len(shared),
        "conclusive": lo > 0 or hi < 0,
    }
