from crucible.backends.base import Backend, Completion, ProviderError
from crucible.backends.offline import DoNothingBackend, OfflineBackend, reference_action
from crucible.backends.openai import OpenAIBackend

__all__ = [
    "Backend",
    "Completion",
    "DoNothingBackend",
    "OfflineBackend",
    "OpenAIBackend",
    "ProviderError",
    "make_backend",
    "reference_action",
]


def make_backend(name: str, *, model: str | None = None, **kwargs) -> Backend:
    if name == "offline":
        return OfflineBackend(**kwargs)
    if name == "do-nothing":
        return DoNothingBackend()
    if name == "openai":
        return OpenAIBackend(model=model or "gpt-4o-mini", **kwargs)
    if name == "ollama":
        from crucible.backends.ollama import OllamaBackend

        return OllamaBackend(model=model or "llama3.1", **kwargs)
    raise ValueError(f"unknown backend {name!r}; expected offline, openai or ollama")
