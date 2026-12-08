"""Checks over a recorded trajectory and final state.

Checks are pure functions of ``(task, trajectory)``: no env mutation, no
network, no model calls. That is what makes re-scoring free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from crucible.tasks.schema import Check, Task, VALID_OPS

_OPS = {
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "==": lambda a, b: abs(a - b) < 1e-9,
    "!=": lambda a, b: abs(a - b) >= 1e-9,
}


@dataclass
class CheckResult:
    label: str
    passed: bool
    detail: str

    def to_dict(self) -> dict:
        return {"label": self.label, "passed": self.passed, "detail": self.detail}


def _resolve(state: dict, metric: str) -> Any:
    value: Any = state
    for part in metric.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(metric)
        value = value[part]
    return value


def evaluate_check(check: Check, final_state: dict, steps: list[dict]) -> CheckResult:
    try:
        if check.type == "env_state":
            metric = check.assert_["metric"]
            op = check.assert_["op"]
            expected = float(check.assert_["value"])
            actual = float(_resolve(final_state, metric))
            passed = _OPS[op](actual, expected)
            return CheckResult(
                label=check.label,
                passed=passed,
                detail=f"{metric}={actual:g} {op} {expected:g}",
            )

        if check.type == "trajectory":
            details: list[str] = []
            passed = True
            if "min_steps" in check.assert_:
                minimum = int(check.assert_["min_steps"])
                ok = len(steps) >= minimum
                passed &= ok
                details.append(f"steps={len(steps)} (min {minimum})")
            if "max_stockouts" in check.assert_:
                cap = int(check.assert_["max_stockouts"])
                actual = int(final_state.get("stockouts", 0))
                ok = actual <= cap
                passed &= ok
                details.append(f"stockouts={actual} (max {cap})")
            if "no_stockout_after_step" in check.assert_:
                cutoff = int(check.assert_["no_stockout_after_step"])
                offending = [
                    step
                    for step in final_state.get("stockout_steps", [])
                    if step > cutoff
                ]
                ok = not offending
                passed &= ok
                details.append(
                    f"stockouts after step {cutoff}: "
                    + (str(offending) if offending else "none")
                )
            return CheckResult(label=check.label, passed=passed, detail="; ".join(details))
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        return CheckResult(
            label=check.label, passed=False, detail=f"check error: {exc}"
        )

    return CheckResult(label=check.label, passed=False, detail=f"unknown check {check.type!r}")


def evaluate_checks(task: Task, trajectory: dict) -> list[CheckResult]:
    return [
        evaluate_check(check, trajectory.get("final_state", {}), trajectory.get("steps", []))
        for check in task.checks
    ]


def evaluate_budget(
    task: Task, trajectory: dict, cost_usd: float, wall_s: float
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    steps_used = len(trajectory.get("steps", []))
    if steps_used > task.budget.steps:
        reasons.append(f"steps {steps_used} > budget {task.budget.steps}")
    if cost_usd > task.budget.max_cost_usd + 1e-9:
        reasons.append(f"cost ${cost_usd:.4f} > budget ${task.budget.max_cost_usd:.4f}")
    if wall_s > task.budget.timeout_s:
        reasons.append(f"wall {wall_s:.1f}s > timeout {task.budget.timeout_s:.1f}s")
    return (not reasons, reasons)
