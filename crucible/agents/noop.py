"""Negative-control agent: stops on the first step, every time."""

from __future__ import annotations

from crucible.agents.base import AgentStats


class DoNothingAgent:
    name = "do-nothing"
    version = "1.0.0"

    def __init__(self) -> None:
        self.config: dict = {}
        self._stats = AgentStats()

    @classmethod
    def identity(cls) -> dict:
        return {
            "name": cls.name,
            "version": cls.version,
            "config": {},
            "memory_hash": "",
        }

    def start(self, prompt: str, seed: int) -> None:
        self._stats = AgentStats()

    def act(self, observation: dict, *, timeout_s: float | None = None) -> dict:
        return {"action": "finish", "args": {}}

    def stats(self) -> AgentStats:
        return self._stats

    def memory_hash(self) -> str:
        return ""
