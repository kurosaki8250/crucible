"""OpenAI chat-completions backend (stdlib HTTP, no SDK dependency)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from crucible.backends.base import Completion, ProviderError


class OpenAIBackend:
    name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 120.0,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout_s = timeout_s
        self.last_model = self.model
        if not self.api_key:
            raise ProviderError("OPENAI_API_KEY is not set")

    @property
    def _is_reasoning_model(self) -> bool:
        return self.model.startswith(("o1", "o3", "o4", "gpt-5"))

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 200,
        timeout_s: float | None = None,
    ) -> Completion:
        payload: dict = {
            "model": self.model,
            "messages": messages,
        }
        if self._is_reasoning_model:
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["temperature"] = temperature
            payload["max_tokens"] = max_tokens
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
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
            raise ProviderError(f"OpenAI HTTP {exc.code}: {detail}", fatal=fatal) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"OpenAI request failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ProviderError(f"OpenAI returned invalid JSON: {exc}") from exc

        latency = time.perf_counter() - started
        try:
            text = body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"OpenAI response missing choices: {body}") from exc
        usage = body.get("usage") or {}
        self.last_model = body.get("model", self.model)
        return Completion(
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_s=round(latency, 4),
            model=body.get("model", self.model),
            provider="openai",
        )
