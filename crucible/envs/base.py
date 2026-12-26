"""The Env protocol every task suite implements."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class StepResult:
    observation: dict
    reward: float
    done: bool
    info: dict = field(default_factory=dict)


class EnvError(RuntimeError):
    """Harness-side environment failure (not an agent failure)."""


@runtime_checkable
class Env(Protocol):
    name: str
    version: str

    def reset(self, *, seed: int, config: dict) -> dict:
        ...

    def step(self, action: dict) -> StepResult:
        ...

    def snapshot(self) -> dict:
        ...

    @property
    def done(self) -> bool:
        ...


_REGISTRY: dict[str, type] = {}


def register_env(name: str, factory: type) -> None:
    if name in _REGISTRY:
        raise ValueError(f"environment {name!r} is already registered")
    _REGISTRY[name] = factory


def registered_envs() -> list[str]:
    return sorted(_REGISTRY)


def make_env(name: str) -> Env:
    if name not in _REGISTRY:
        raise EnvError(f"unknown environment {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()
