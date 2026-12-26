"""Task schema and validation.

A task is a plain dict loaded from YAML. Validation is strict and gives one
clear error at a time, because a task that silently mis-parses is worse than a
task that refuses to load.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from crucible.envs import registered_envs
from crucible.util import finite_number

SUPPORTED_SCHEMA_VERSIONS = (1,)
VALID_CHECK_TYPES = ("env_state", "trajectory")
VALID_OPS = (">", ">=", "<", "<=", "==", "!=")
_TOP_LEVEL_KEYS = {
    "schema_version", "id", "suite", "budget", "setup", "prompt",
    "checks", "weight", "judge",
}

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")
_SUITE_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")


class TaskError(ValueError):
    """Raised when a task document does not match the schema."""


@dataclass(frozen=True)
class Budget:
    steps: int = 40
    max_cost_usd: float = 0.05
    timeout_s: float = 300.0

    def to_dict(self) -> dict:
        return {
            "steps": self.steps,
            "max_cost_usd": self.max_cost_usd,
            "timeout_s": self.timeout_s,
        }


@dataclass(frozen=True)
class Setup:
    env: str
    config: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"env": self.env, "config": self.config}


@dataclass(frozen=True)
class Check:
    type: str
    assert_: dict

    @property
    def label(self) -> str:
        parts = [f"{key}={value}" for key, value in sorted(self.assert_.items())]
        return f"{self.type}: " + ", ".join(parts)

    def to_dict(self) -> dict:
        return {"type": self.type, "assert": self.assert_}


@dataclass(frozen=True)
class Judge:
    rubric: str

    def to_dict(self) -> dict:
        return {"rubric": self.rubric}


@dataclass(frozen=True)
class Task:
    id: str
    suite: str
    budget: Budget
    setup: Setup
    prompt: str
    checks: tuple[Check, ...]
    weight: float = 1.0
    judge: Judge | None = None
    schema_version: int = 1
    source: str = ""

    def to_dict(self) -> dict:
        doc: dict[str, Any] = {
            "schema_version": self.schema_version,
            "id": self.id,
            "suite": self.suite,
            "budget": self.budget.to_dict(),
            "setup": self.setup.to_dict(),
            "prompt": self.prompt,
            "checks": [check.to_dict() for check in self.checks],
            "weight": self.weight,
        }
        if self.judge is not None:
            doc["judge"] = self.judge.to_dict()
        return doc


def _require(mapping: dict, key: str, kind: type, where: str) -> Any:
    if key not in mapping:
        raise TaskError(f"{where}: missing required field '{key}'")
    value = mapping[key]
    if not isinstance(value, kind):
        raise TaskError(f"{where}: '{key}' must be {kind.__name__}, got {type(value).__name__}")
    return value


def _number(value: Any, where: str) -> float:
    try:
        return finite_number(value, where)
    except ValueError as exc:
        raise TaskError(f"{where}: {exc}") from exc


def _nonnegative_number(value: Any, where: str) -> float:
    result = _number(value, where)
    if result < 0:
        raise TaskError(f"{where}: must be non-negative, got {value!r}")
    return result


def _positive_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TaskError(f"{where}: must be a positive integer, got {value!r}")
    return value


def _parse_check(raw: Any, index: int, where: str) -> Check:
    label = f"{where}: checks[{index}]"
    if not isinstance(raw, dict):
        raise TaskError(f"{label} must be an object")
    check_type = _require(raw, "type", str, label)
    if check_type not in VALID_CHECK_TYPES:
        raise TaskError(
            f"{label}: unknown check type {check_type!r}; expected one of {VALID_CHECK_TYPES}"
        )
    assertion = _require(raw, "assert", dict, label)
    if not assertion:
        raise TaskError(f"{label}: 'assert' must not be empty")

    if check_type == "env_state":
        expected_keys = {"metric", "op", "value"}
        missing = expected_keys - set(assertion)
        if missing:
            raise TaskError(f"{label}: env_state assert needs {sorted(missing)}")
        unknown = set(assertion) - expected_keys
        if unknown:
            raise TaskError(f"{label}: unknown env_state keys {sorted(unknown)}")
        if not isinstance(assertion["metric"], str) or not assertion["metric"]:
            raise TaskError(f"{label}: metric must be a non-empty string")
        if assertion["op"] not in VALID_OPS:
            raise TaskError(f"{label}: op must be one of {VALID_OPS}")
        _number(assertion["value"], f"{label}.value")
    else:
        allowed = {"no_stockout_after_step", "min_steps", "max_stockouts"}
        unknown = set(assertion) - allowed
        if unknown:
            raise TaskError(f"{label}: unknown trajectory keys {sorted(unknown)}")
        if not assertion:
            raise TaskError(f"{label}: trajectory assert must not be empty")
        for key, value in assertion.items():
            if key == "no_stockout_after_step":
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise TaskError(f"{label}.{key}: must be a non-negative integer")
            elif key == "max_stockouts":
                _nonnegative_number(value, f"{label}.{key}")
            else:
                _positive_int(value, f"{label}.{key}")
    return Check(type=check_type, assert_=dict(assertion))


def task_from_dict(raw: dict, source: str = "<dict>") -> Task:
    if not isinstance(raw, dict):
        raise TaskError(f"{source}: task must be a mapping")
    unknown_top = set(raw) - _TOP_LEVEL_KEYS
    if unknown_top:
        raise TaskError(f"{source}: unknown top-level keys {sorted(unknown_top)}")

    version = raw.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise TaskError(
            f"{source}: unsupported schema_version {version!r}; "
            f"expected one of {SUPPORTED_SCHEMA_VERSIONS}"
        )

    task_id = _require(raw, "id", str, source)
    if not _ID_RE.match(task_id):
        raise TaskError(
            f"{source}: id {task_id!r} must be lowercase kebab-case, 3-64 chars"
        )
    suite = _require(raw, "suite", str, source)
    if not _SUITE_RE.match(suite):
        raise TaskError(f"{source}: suite {suite!r} must be lowercase kebab-case, 1-32 chars")
    prompt = _require(raw, "prompt", str, source)
    if not prompt.strip():
        raise TaskError(f"{source}: prompt must not be empty")

    budget_raw = _require(raw, "budget", dict, source)
    budget = Budget(
        steps=_positive_int(budget_raw.get("steps", 40), f"{source}: budget.steps"),
        max_cost_usd=_nonnegative_number(
            budget_raw.get("max_cost_usd", 0.05), f"{source}: budget.max_cost_usd"
        ),
        timeout_s=_number(budget_raw.get("timeout_s", 300), f"{source}: budget.timeout_s"),
    )
    if budget.timeout_s <= 0:
        raise TaskError(f"{source}: budget.timeout_s must be positive")

    setup_raw = _require(raw, "setup", dict, source)
    env = _require(setup_raw, "env", str, f"{source}: setup")
    if env not in registered_envs():
        raise TaskError(
            f"{source}: unknown environment {env!r}; registered: {registered_envs()}"
        )
    config = setup_raw.get("config", {})
    if not isinstance(config, dict):
        raise TaskError(f"{source}: setup.config must be a mapping")
    setup = Setup(env=env, config=config)

    checks_raw = _require(raw, "checks", list, source)
    if not checks_raw:
        raise TaskError(f"{source}: at least one check is required")
    checks = tuple(
        _parse_check(item, index, source) for index, item in enumerate(checks_raw)
    )

    weight_raw = raw.get("weight", 1.0)
    weight = _number(weight_raw, f"{source}: weight")
    if weight <= 0:
        raise TaskError(f"{source}: weight must be positive")

    judge = None
    if "judge" in raw:
        judge_raw = raw["judge"]
        if not isinstance(judge_raw, dict):
            raise TaskError(f"{source}: judge must be a mapping")
        rubric = _require(judge_raw, "rubric", str, f"{source}: judge")
        if not rubric.strip():
            raise TaskError(f"{source}: judge.rubric must not be empty")
        judge = Judge(rubric=rubric)

    return Task(
        id=task_id,
        suite=suite,
        budget=budget,
        setup=setup,
        prompt=prompt,
        checks=checks,
        weight=weight,
        judge=judge,
        schema_version=version,
        source=source,
    )
