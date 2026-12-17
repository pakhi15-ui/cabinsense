"""BDD100K (Berkeley DeepDrive) dashcam frames -> road records.

Expects the official detection label JSON (a list of frames, 2018 "labels"
or 2020 "det_20" format) and the matching ``images/100k/<split>`` folder.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..labels import Box, road_target

BDD_WIDTH, BDD_HEIGHT = 1280, 720
_LIGHT = {"red": "red", "r": "red", "yellow": "yellow", "y": "yellow", "green": "green", "g": "green"}


def _boxes(frame: dict) -> list[Box]:
    boxes = []
    for lab in frame.get("labels") or []:
        b = lab.get("box2d")
        if not b:
            continue
        color = (lab.get("attributes") or {}).get("trafficLightColor")
        boxes.append(
            Box(
                category=lab.get("category", ""),
                x1=float(b["x1"]),
                y1=float(b["y1"]),
                x2=float(b["x2"]),
                y2=float(b["y2"]),
                light_color=_LIGHT.get(str(color).lower()) if color else None,
            )
        )
    return boxes


def load_bdd100k(labels_json: Path | str, images_dir: Path | str, source_split: str) -> list[dict]:
    images_dir = Path(images_dir)
    with Path(labels_json).open() as f:
        frames = json.load(f)
    records = []
    for frame in frames:
        img = images_dir / frame["name"]
        if not img.exists():
            continue
        attrs = frame.get("attributes") or {}
        target = road_target(
            _boxes(frame),
            BDD_WIDTH,
            BDD_HEIGHT,
            attrs.get("weather", "undefined"),
            attrs.get("timeofday", "undefined"),
        )
        records.append(
            {
                "id": f"bdd/{Path(frame['name']).stem}",
                "task": "road",
                "image": str(img.resolve()),
                "target": target,
                "meta": {"source": "bdd100k", "source_split": source_split, "scene": attrs.get("scene")},
            }
        )
    return records


def road_group(record: dict) -> str:
    """Stratification key: risk level x time of day."""
    t = record["target"]
    return f"{t['risk']}|{t['scene']['time_of_day']}"
