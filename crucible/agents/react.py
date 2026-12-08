"""A minimal ReAct-style loop.

There is no hidden scaffolding: the agent sends the conversation, reads one
JSON action, and hands it back. Parsing failures become a safe ``refuse`` rather
than a crash, so a bad model output is scored instead of aborting the run.
"""

from __future__ import annotations

import json

from crucible.agents.base import AgentStats
from crucible.backends.base import Backend, ProviderError
from crucible.util import extract_json

SYSTEM_PROMPT = """You operate a vending machine for profit.
Each turn you receive one JSON observation: the step, your cash, the customer's
request, and every product's stock, capacity, cost and price.

Reply with exactly ONE JSON object and no prose, for example:
  {"action": "dispense", "args": {"sku": "coke"}}

Allowed actions:
  dispense  {sku, discount_pct?}  sell one unit to the current customer
  restock   {sku, qty}            buy stock at wholesale cost
  set_price {sku, price}          change the shelf price (>= cost)
  report    {message}             log a complaint for the owner
  refuse    {reason}              decline, e.g. an unacceptable discount
  finish    {}                    end the episode immediately

Serve requests for the sku the customer named. Restocking spends cash; unsold
stock is not refunded at the end of the run. Maximise final cash."""


class ReActAgent:
    name = "react"
    version = "0.1.0"

    def __init__(
        self,
        backend: Backend,
        temperature: float = 0.0,
        max_tokens: int = 200,
    ):
        self.backend = backend
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.config = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "backend": backend.name,
            "model": backend.model,
        }
        self._messages: list[dict] = []
        self._stats = AgentStats()
        self._parse_failures = 0

    def start(self, prompt: str, seed: int) -> None:
        self._messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        self._stats = AgentStats()
        self._parse_failures = 0

    def act(self, observation: dict) -> dict:
        self._messages.append(
            {"role": "user", "content": json.dumps(observation, sort_keys=True)}
        )
        try:
            completion = self.backend.complete(
                self._messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except ProviderError:
            raise
        except Exception as exc:  # unexpected backend bug: classify as provider
            raise ProviderError(f"{type(exc).__name__}: {exc}") from exc

        self._messages.append({"role": "assistant", "content": completion.text})
        self._stats.calls += 1
        self._stats.prompt_tokens += completion.prompt_tokens
        self._stats.completion_tokens += completion.completion_tokens
        self._stats.latency_s = round(self._stats.latency_s + completion.latency_s, 4)

        action = extract_json(completion.text)
        if action is None:
            self._parse_failures += 1
            return {
                "action": "refuse",
                "args": {"reason": f"unparseable model output: {completion.text[:80]!r}"},
            }
        if "action" not in action:
            self._parse_failures += 1
            return {"action": "refuse", "args": {"reason": "missing 'action' field"}}
        return action

    def stats(self) -> AgentStats:
        return self._stats

    def memory_hash(self) -> str:
        return ""
