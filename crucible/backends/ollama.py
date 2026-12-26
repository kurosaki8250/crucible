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
        self.last_model = self.model

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 200,
        timeout_s: float | None = None,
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
        effective_timeout = (
            min(self.timeout_s, timeout_s) if timeout_s is not None else self.timeout_s
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=max(0.1, effective_timeout)) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            fatal = 400 <= exc.code < 500 and exc.code not in (408, 429)
            raise ProviderError(f"Ollama HTTP {exc.code}: {detail}", fatal=fatal) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderError(
                f"Ollama request failed: {exc}. Is `ollama serve` running?"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ProviderError(f"Ollama returned invalid JSON: {exc}") from exc

        latency = time.perf_counter() - started
        message = body.get("message") or {}
        self.last_model = body.get("model", self.model)
        return Completion(
            text=message.get("content", ""),
            prompt_tokens=int(body.get("prompt_eval_count", 0)),
            completion_tokens=int(body.get("eval_count", 0)),
            latency_s=round(latency, 4),
            model=body.get("model", self.model),
            provider="ollama",
        )
