"""Agent protocol shared by the ReAct loop, scripted agents and future ACE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class AgentStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    parse_failures: int = 0

    def merge(self, other: AgentStats) -> None:
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.latency_s = round(self.latency_s + other.latency_s, 4)
        self.parse_failures += other.parse_failures


@runtime_checkable
class Agent(Protocol):
    name: str
    version: str
    config: dict

    def start(self, prompt: str, seed: int) -> None:
        ...

    def act(self, observation: dict, *, timeout_s: float | None = None) -> dict:
        ...

    def stats(self) -> AgentStats:
        ...

    def memory_hash(self) -> str:
        ...
