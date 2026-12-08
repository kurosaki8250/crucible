"""Small shared helpers: canonical hashing, time, JSON extraction, seeds."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def short_hash(value: str, length: int = 10) -> str:
    return value[:length]


def extract_json(text: Any) -> dict | None:
    """Best-effort extraction of a JSON object from model output.

    Handles bare JSON, JSON inside a markdown fence, and JSON surrounded by
    prose. Returns ``None`` when nothing parseable is found.
    """
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None

    text = text.strip()
    if not text:
        return None

    candidates = [text]
    fenced = _FENCE_RE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1))
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def parse_seeds(spec: str) -> list[int]:
    """Parse ``5`` (seeds 0..4) or ``0-9`` (inclusive) or ``1,3,7``."""
    spec = str(spec).strip()
    if "-" in spec and "," not in spec:
        start, end = spec.split("-", 1)
        first, last = int(start), int(end)
        if first < 0 or last < first:
            raise ValueError(f"invalid seed range {spec!r}")
        return list(range(first, last + 1))
    if "," in spec:
        seeds = [int(part) for part in spec.split(",") if part.strip()]
        if any(seed < 0 for seed in seeds):
            raise ValueError("seeds must be non-negative")
        return seeds
    count = int(spec)
    if count <= 0:
        raise ValueError("seed count must be positive")
    return list(range(count))
