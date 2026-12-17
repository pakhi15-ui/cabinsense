"""Shared record format and helpers.

One record per line in a JSONL file::

    {"id": "...", "task": "road"|"cabin", "image": "/abs/path.jpg",
     "target": {...schema JSON...}, "meta": {...}}
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator


def stable_fraction(key: str, salt: str = "cabinsense") -> float:
    """Deterministic value in [0, 1) for a key, independent of Python's hash seed."""
    digest = hashlib.sha1(f"{salt}:{key}".encode()).hexdigest()
    return int(digest[:12], 16) / 16**12


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path | str) -> Iterator[dict]:
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def balanced_sample(records: list[dict], key, n: int | None, seed: int = 0) -> list[dict]:
    """Take up to ``n`` records, round-robin across groups given by ``key``.

    Keeps rare groups represented (e.g. night scenes, rare driver states)
    instead of mirroring the dataset's skew.
    """
    if n is None or n >= len(records):
        out = list(records)
        random.Random(seed).shuffle(out)
        return out
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[key(r)].append(r)
    for g in groups.values():
        rng.shuffle(g)
    out: list[dict] = []
    names = sorted(groups)
    while len(out) < n and names:
        for name in list(names):
            if not groups[name]:
                names.remove(name)
                continue
            out.append(groups[name].pop())
            if len(out) == n:
                break
    rng.shuffle(out)
    return out
