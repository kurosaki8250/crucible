"""Chat backend protocol and completion record."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


class ProviderError(RuntimeError):
    """A model provider failed. Retried, then recorded as a harness error."""

    def __init__(self, message: str, *, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    model: str = ""
    provider: str = ""


@runtime_checkable
class Backend(Protocol):
    name: str
    model: str

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float,
        max_tokens: int,
        timeout_s: float | None = None,
    ) -> Completion:
        ...
