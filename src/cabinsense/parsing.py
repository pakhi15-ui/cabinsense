"""Robust extraction of a JSON object from free-form model output."""

from __future__ import annotations

import json
import re

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> dict | None:
    """Return the first JSON object found in ``text`` or None.

    Handles code fences and leading/trailing chatter, which base models often
    produce. Fine-tuned models should not need this, which is itself a metric.
    """
    if not text:
        return None
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    decoder = json.JSONDecoder()
    for cand in candidates:
        for i, ch in enumerate(cand):
            if ch != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(cand[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def is_strict_json(text: str) -> bool:
    """True if the whole output is exactly one JSON object (no extra text)."""
    try:
        return isinstance(json.loads(text.strip()), dict)
    except (json.JSONDecodeError, AttributeError):
        return False
