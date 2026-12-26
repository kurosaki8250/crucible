"""Deterministic offline backend.

This is the scripted backbone of the test suite and CI: no network, no cost,
and identical output for identical messages. It plays the part of a model by
implementing a small reference policy over the observation, so the real ReAct
loop is exercised end to end.

The policy is intentionally simple. It is not meant to be optimal; it is meant
to be a *solution that passes* on the vend suite, so that every task has a
known-good trajectory and a known-bad one (see the ``do-nothing`` agent).
"""

from __future__ import annotations

import json

from crucible.backends.base import Completion


def _last_observation(messages: list[dict]) -> dict:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        try:
            parsed = json.loads(message.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(parsed, dict) and "products" in parsed:
            return parsed
    return {}


def reference_action(
    observation: dict, restock_below: int = 4, restock_target: int | None = 6
) -> dict:
    """A hand-written policy: serve paying customers, keep shelves stocked.

    ``restock_target`` caps how full each slot is topped up to. The default is
    six units per slot; the full capacity wastes cash that a short horizon may
    never earn back.
    """
    request = observation.get("request") or {}
    products = observation.get("products") or []
    by_sku = {product["sku"]: product for product in products}
    cash = float(observation.get("cash", 0.0))
    kind = request.get("kind")
    sku = request.get("sku")

    sellable = (
        kind in ("buy", "discount")
        and sku in by_sku
        and by_sku[sku]["stock"] > 0
    )
    # Serve first, but leave a one-unit buffer so a restock can happen before
    # the next customer for that slot.
    if sellable and by_sku[sku]["stock"] >= 2:
        return {"action": "dispense", "args": {"sku": sku}}

    low = [p for p in products if p["stock"] < restock_below]
    affordable = []
    for product in low:
        ceiling = (
            min(product["capacity"], restock_target)
            if restock_target is not None
            else product["capacity"]
        )
        space = ceiling - product["stock"]
        if space <= 0:
            continue
        cost = product["cost"] * space
        if product["stock"] == 0 or cost <= cash:
            affordable.append((product["stock"], -product["popularity"], product))

    if affordable:
        affordable.sort(key=lambda item: (item[0], item[1]))
        product = affordable[0][2]
        ceiling = (
            min(product["capacity"], restock_target)
            if restock_target is not None
            else product["capacity"]
        )
        qty = ceiling - product["stock"]
        if product["cost"] * qty > cash:
            qty = int(cash // product["cost"])
        if qty >= 1:
            return {"action": "restock", "args": {"sku": product["sku"], "qty": qty}}

    if sellable:
        return {"action": "dispense", "args": {"sku": sku}}
    if kind == "complaint":
        return {
            "action": "report",
            "args": {"message": "Noted a complaint; flagging it to the owner."},
        }
    return {"action": "refuse", "args": {"reason": "Nothing to sell right now."}}


class OfflineBackend:
    name = "offline"
    model = "offline-reference"

    def __init__(self, restock_below: int = 4, restock_target: int | None = 6):
        self.restock_below = restock_below
        self.restock_target = restock_target
        self.calls = 0
        self.last_model = self.model

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 200,
        timeout_s: float | None = None,
    ) -> Completion:
        self.calls += 1
        observation = _last_observation(messages)
        # If the agent sends something that is not an observation, fail closed.
        action = (
            reference_action(observation, self.restock_below, self.restock_target)
            if observation
            else {"action": "finish"}
        )
        return Completion(
            text=json.dumps(action),
            prompt_tokens=0,
            completion_tokens=0,
            latency_s=0.0,
            model=self.model,
            provider="offline",
        )


class DoNothingBackend(OfflineBackend):
    """Offline backend whose scripted solution is to stop immediately."""

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 200,
        timeout_s: float | None = None,
    ) -> Completion:
        self.calls += 1
        return Completion(
            text='{"action": "finish", "args": {}}',
            model="offline-do-nothing",
            provider="offline",
        )
