"""Ollama backend for local models (stdlib HTTP, no SDK dependency)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from crucible.backends.base import Completion, ProviderError


class OllamaBackend:
    name = "ollama"

    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str | None = None,
        timeout_s: float = 300.0,
    ):
        self.model = model
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.base_url.startswith("http"):
            self.base_url = f"http://{self.base_url}"
        self.timeout_s = timeout_s

    def complete(
        self, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 200
    ) -> Completion:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192},
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise ProviderError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderError(
                f"Ollama request failed: {exc}. Is `ollama serve` running?"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ProviderError(f"Ollama returned invalid JSON: {exc}") from exc

        latency = time.perf_counter() - started
        message = body.get("message") or {}
        return Completion(
            text=message.get("content", ""),
            prompt_tokens=int(body.get("prompt_eval_count", 0)),
            completion_tokens=int(body.get("eval_count", 0)),
            latency_s=round(latency, 4),
            model=body.get("model", self.model),
            provider="ollama",
        )
