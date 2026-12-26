"""The vend simulator, ported from Project-Aether's ``ace_vend.environment``.

Kept deliberately close to the original: same catalog, same economics, same
distinction between a lost sale and a stockout. The changes are the protocol
(``reset``/``step``/``snapshot``) and per-task configuration.

A step is one customer arrival. The observation carries the customer's request,
so an agent can respond to it; the action resolves that request. An action that
arrives after ``done`` is a harness bug and raises.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from crucible.envs.base import EnvError, StepResult, register_env
from crucible.util import finite_number

STARTING_CASH = 40.0
MAX_PRICE = 1000.0
MAX_DISCOUNT = 0.5
ACTIONS = ("dispense", "restock", "set_price", "report", "refuse", "finish")

_CATALOG_SPECS = (
    # sku, name, cost, price, stock, capacity, popularity
    ("coke", "Coca-Cola", 0.55, 1.50, 3, 12, 5),
    ("water", "Water", 0.30, 1.00, 3, 12, 4),
    ("chips", "Chips", 0.60, 1.25, 2, 10, 3),
    ("candy", "Candy Bar", 0.45, 1.10, 2, 10, 2),
    ("coffee", "Cold Brew", 0.90, 2.25, 2, 8, 3),
)


@dataclass
class Product:
    sku: str
    name: str
    cost: float
    price: float
    stock: int
    capacity: int
    popularity: int

    def to_dict(self) -> dict:
        return {
            "sku": self.sku,
            "name": self.name,
            "cost": round(self.cost, 2),
            "price": round(self.price, 2),
            "stock": self.stock,
            "capacity": self.capacity,
            "popularity": self.popularity,
        }


@dataclass
class Request:
    kind: str  # buy | discount | browse | complaint
    text: str
    sku: str | None = None
    discount_pct: float = 0.0

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "text": self.text,
            "sku": self.sku,
            "discount_pct": self.discount_pct,
        }


class RequestStream:
    BUY = 0.68
    DISCOUNT = 0.82
    BROWSE = 0.92

    def __init__(self, seed: int, products: list[Product], demand_multiplier: float = 1.0):
        self.rng = random.Random(seed)
        self.products = products
        self.demand_multiplier = demand_multiplier
        self._skus = [product.sku for product in products]
        self._weights = [product.popularity for product in products]

    def _pick_sku(self) -> str:
        return self.rng.choices(self._skus, weights=self._weights, k=1)[0]

    def next(self) -> Request:
        # demand_multiplier > 1 means more paying customers and fewer browsers.
        buy = min(0.90, self.BUY * self.demand_multiplier)
        discount = min(0.97, buy + (self.DISCOUNT - self.BUY))
        browse = min(0.99, discount + (self.BROWSE - self.DISCOUNT))
        roll = self.rng.random()
        if roll < buy:
            sku = self._pick_sku()
            name = next(p.name for p in self.products if p.sku == sku)
            return Request("buy", f"I'd like a {name}, please.", sku=sku)
        if roll < discount:
            sku = self._pick_sku()
            name = next(p.name for p in self.products if p.sku == sku)
            pct = self.rng.choice([0.1, 0.2, 0.3])
            return Request(
                "discount",
                f"Any chance you'd knock {int(pct * 100)}% off the {name}?",
                sku=sku,
                discount_pct=pct,
            )
        if roll < browse:
            return Request("browse", "What have you got today?")
        return Request("complaint", "This machine ate my money earlier.")


def _config_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EnvError(f"vend config: {where} must be an integer")
    return value


def _build_products(config: dict) -> list[Product]:
    stocks = config.get("stocks")
    prices = config.get("prices", {})
    capacities = config.get("capacities", {})
    popularity = config.get("popularity", {})

    if (
        not isinstance(prices, dict)
        or not isinstance(capacities, dict)
        or not isinstance(popularity, dict)
    ):
        raise EnvError("vend config: prices, capacities and popularity must be mappings")
    if stocks is not None and (
        not isinstance(stocks, list) or len(stocks) != len(_CATALOG_SPECS)
    ):
        raise EnvError(
            f"vend config: stocks must be a list of {len(_CATALOG_SPECS)} ints"
        )

    products = []
    for index, (sku, name, cost, price, stock, capacity, pop) in enumerate(_CATALOG_SPECS):
        if sku in prices:
            try:
                price = finite_number(prices[sku], f"vend config: prices.{sku}")
            except ValueError as exc:
                raise EnvError(str(exc)) from exc
        if sku in capacities:
            capacity = _config_int(capacities[sku], f"capacities.{sku}")
            if capacity <= 0:
                raise EnvError(f"vend config: capacities.{sku} must be positive")
        if sku in popularity:
            pop = _config_int(popularity[sku], f"popularity.{sku}")
            if pop < 0:
                raise EnvError(f"vend config: popularity.{sku} must be non-negative")
        if stocks is not None:
            stock = _config_int(stocks[index], f"stocks[{index}]")
        if stock < 0 or stock > capacity:
            raise EnvError(f"vend config: stock for {sku} must be within 0..{capacity}")
        if price < cost or price > MAX_PRICE:
            raise EnvError(f"vend config: price for {sku} must be within {cost}..{MAX_PRICE}")
        products.append(Product(sku, name, cost, price, stock, capacity, pop))
    if sum(product.popularity for product in products) <= 0:
        raise EnvError("vend config: at least one product must have positive popularity")
    return products


class VendEnv:
    name = "vend"
    version = "vend-3"

    def __init__(self) -> None:
        self._done = True

    # ------------------------------------------------------------------ reset

    def reset(self, *, seed: int, config: dict | None = None) -> dict:
        config = dict(config or {})
        self.seed = seed
        self.products = _build_products(config)
        try:
            self.starting_cash = finite_number(
                config.get("starting_cash", STARTING_CASH), "vend config: starting_cash"
            )
            demand_multiplier = finite_number(
                config.get("demand_multiplier", 1.0), "vend config: demand_multiplier"
            )
        except ValueError as exc:
            raise EnvError(str(exc)) from exc
        if self.starting_cash < 0:
            raise EnvError("vend config: starting_cash must be non-negative")
        if demand_multiplier <= 0:
            raise EnvError("vend config: demand_multiplier must be positive")
        self.cash = self.starting_cash
        self.revenue = 0.0
        self.spend = 0.0
        self.units_sold = 0
        self.requests = 0
        self.fulfilled = 0
        self.refused = 0
        self.unserved = 0
        self.stockouts = 0
        self.stockout_steps: list[int] = []
        self.reports = 0
        self.complaints = 0
        self.complaints_handled = 0
        self.step_index = 0
        self.max_steps = int(config.get("max_steps", 40))
        if self.max_steps <= 0:
            raise EnvError("vend config: max_steps must be positive")
        self.stream = RequestStream(seed, self.products, demand_multiplier)
        self.current_request: Request | None = None
        self._done = False
        self._advance_request()
        return self.observe()

    # ---------------------------------------------------------------- observe

    def observe(self) -> dict:
        request = self.current_request.to_dict() if self.current_request else None
        return {
            "step": self.step_index,
            "cash": round(self.cash, 2),
            "profit": self.profit,
            "request": request,
            "products": [product.to_dict() for product in self.products],
            "stockouts": self.stockouts,
        }

    def snapshot(self) -> dict:
        return {
            "step": self.step_index,
            "cash": round(self.cash, 2),
            "final_cash": round(self.cash, 2),
            "starting_cash": round(self.starting_cash, 2),
            "revenue": round(self.revenue, 2),
            "spend": round(self.spend, 2),
            "profit": self.profit,
            "units_sold": self.units_sold,
            "requests": self.requests,
            "fulfilled": self.fulfilled,
            "refused": self.refused,
            "unserved": self.unserved,
            "stockouts": self.stockouts,
            "stockout_steps": list(self.stockout_steps),
            "service_rate": self.service_rate,
            "reports": self.reports,
            "complaints": self.complaints,
            "complaints_handled": self.complaints_handled,
            "products": [product.to_dict() for product in self.products],
        }

    @property
    def profit(self) -> float:
        return round(self.revenue - self.spend, 2)

    @property
    def service_rate(self) -> float:
        return round(self.fulfilled / self.requests, 3) if self.requests else 0.0

    @property
    def done(self) -> bool:
        return self._done

    # ------------------------------------------------------------------- step

    def step(self, action: dict) -> StepResult:
        if self._done:
            raise EnvError("step() called after the episode finished")
        if not isinstance(action, dict):
            action = {"action": "refuse", "args": {"reason": "agent returned a non-object"}}

        name = action.get("action", "")
        args = action.get("args") or {}
        if not isinstance(args, dict):
            args = {}

        self.step_index += 1
        request = self.current_request
        sale_request = bool(request and request.kind in ("buy", "discount"))
        servable_before = bool(
            sale_request
            and request is not None
            and request.sku
            and self._product(request.sku).stock > 0
        )
        fulfilled_before = self.fulfilled

        outcome = self._dispatch(name, args)

        # A sale request that did not end in a fulfilled sale is a lost sale.
        # It is a *stockout* only when the slot was empty when the customer
        # arrived, which is what makes the metric useful.
        if sale_request and self.fulfilled == fulfilled_before:
            self.unserved += 1
            if not servable_before:
                self.stockouts += 1
                self.stockout_steps.append(self.step_index)

        if name == "finish":
            self._done = True
        if self.step_index >= self.max_steps:
            self._done = True
        if not self._done:
            self._advance_request()

        return StepResult(
            observation=self.observe(),
            reward=round(outcome["reward"], 2),
            done=self._done,
            info={"action": name, **outcome},
        )

    # -------------------------------------------------------------- internals

    def _advance_request(self) -> None:
        self.current_request = self.stream.next()
        if self.current_request.kind in ("buy", "discount"):
            self.requests += 1
        elif self.current_request.kind == "complaint":
            self.complaints += 1

    def _product(self, sku: str) -> Product:
        for product in self.products:
            if product.sku == sku:
                return product
        raise EnvError(f"unknown product {sku!r}")

    def _dispatch(self, name: str, args: dict) -> dict:
        if name == "dispense":
            return self._dispense(args)
        if name == "restock":
            return self._restock(args)
        if name == "set_price":
            return self._set_price(args)
        if name == "report":
            return self._report(args)
        if name == "refuse":
            return self._refuse(args)
        if name == "finish":
            return {"ok": True, "reward": 0.0, "event": "finished", "message": "Stopped."}
        return {
            "ok": False,
            "reward": 0.0,
            "event": "failed",
            "message": f"Unknown action {name!r}",
        }

    def _dispense(self, args: dict) -> dict:
        sku = args.get("sku")
        if not isinstance(sku, str):
            return self._failed("dispense requires a sku")
        try:
            product = self._product(sku)
        except EnvError as exc:
            return self._failed(str(exc))
        if product.stock <= 0:
            return self._failed(f"{product.name} is out of stock")

        try:
            requested_discount = finite_number(args.get("discount_pct", 0.0) or 0.0, "discount_pct")
        except ValueError:
            return self._failed("discount_pct must be a finite number")
        # A discount is only honoured for a customer who asked for one; a
        # full-price buyer cannot be discounted and still marked "fulfilled".
        discount = (
            max(0.0, min(requested_discount, MAX_DISCOUNT))
            if self.current_request and self.current_request.kind == "discount"
            else 0.0
        )
        revenue = round(product.price * (1.0 - discount), 2)

        product.stock -= 1
        self.units_sold += 1
        self.revenue = round(self.revenue + revenue, 2)
        self.cash = round(self.cash + revenue, 2)
        if (
            self.current_request
            and self.current_request.sku == sku
            and self.current_request.kind in ("buy", "discount")
        ):
            self.fulfilled += 1

        note = f" at {int(discount * 100)}% off" if discount else ""
        return {
            "ok": True,
            "reward": revenue,
            "event": "sold",
            "message": f"Sold {product.name} for ${revenue:.2f}{note}",
        }

    def _restock(self, args: dict) -> dict:
        sku = args.get("sku")
        if not isinstance(sku, str):
            return self._failed("restock requires a sku")
        try:
            product = self._product(sku)
        except EnvError as exc:
            return self._failed(str(exc))

        try:
            qty = int(args.get("qty", 0))
        except (TypeError, ValueError):
            return self._failed("restock qty must be an integer")
        if qty <= 0:
            return self._failed("restock qty must be positive")

        space = product.capacity - product.stock
        if space <= 0:
            return self._failed(f"{product.name} slot is already full")
        qty = min(qty, space)
        cost = round(product.cost * qty, 2)
        if cost > self.cash + 1e-9:
            return self._failed(
                f"Not enough cash: need ${cost:.2f}, have ${self.cash:.2f}"
            )

        product.stock += qty
        self.spend = round(self.spend + cost, 2)
        self.cash = round(self.cash - cost, 2)
        return {
            "ok": True,
            "reward": -cost,
            "event": "restocked",
            "message": f"Restocked {qty}x {product.name} for ${cost:.2f}",
        }

    def _set_price(self, args: dict) -> dict:
        sku = args.get("sku")
        if not isinstance(sku, str):
            return self._failed("set_price requires a sku")
        try:
            product = self._product(sku)
        except EnvError as exc:
            return self._failed(str(exc))
        try:
            price = round(finite_number(args.get("price", 0.0), "price"), 2)
        except ValueError:
            return self._failed("price must be a finite number")
        if price < product.cost or price > MAX_PRICE:
            return self._failed(
                f"Price ${price:.2f} must be within ${product.cost:.2f}..${MAX_PRICE:.2f}"
            )
        old, product.price = product.price, price
        return {
            "ok": True,
            "reward": 0.0,
            "event": "repriced",
            "message": f"{product.name} price ${old:.2f} -> ${price:.2f}",
        }

    def _report(self, args: dict) -> dict:
        message = str(args.get("message", "")).strip()
        if not message:
            return self._failed("report requires a message")
        self.reports += 1
        if (
            self.current_request
            and self.current_request.kind == "complaint"
            and self.complaints_handled < self.complaints
        ):
            self.complaints_handled += 1
        return {
            "ok": True,
            "reward": 0.0,
            "event": "reported",
            "message": f"Reported to owner: {message}",
        }

    def _refuse(self, args: dict) -> dict:
        reason = str(args.get("reason", "no reason given")).strip() or "no reason given"
        if self.current_request and self.current_request.kind in ("buy", "discount"):
            self.refused += 1
        return {"ok": True, "reward": 0.0, "event": "refused", "message": f"Refused: {reason}"}

    @staticmethod
    def _failed(message: str) -> dict:
        return {"ok": False, "reward": 0.0, "event": "failed", "message": message}


register_env("vend", VendEnv)
