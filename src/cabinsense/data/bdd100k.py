"""BDD100K (Berkeley DeepDrive) dashcam frames -> road records.

Expects the official detection label JSON (a list of frames, 2018 "labels"
or 2020 "det_20" format) and the matching ``images/100k/<split>`` folder.
"""

from __future__ import annotations

import json
import os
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


def index_images(images_dir: Path | str) -> dict[str, Path]:
    """Map file name -> path for every image under ``images_dir``, recursively.

    Some BDD100K mirrors put the frames in nested subfolders (e.g. trainA/,
    trainB/), so a flat ``images_dir / name`` lookup misses most of them.
    """
    index: dict[str, Path] = {}
    for root, _, files in os.walk(images_dir):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                index.setdefault(f, Path(root) / f)
    return index


def load_bdd100k(labels_json: Path | str, images_dir: Path | str, source_split: str) -> list[dict]:
    images = index_images(images_dir)
    with Path(labels_json).open() as f:
        frames = json.load(f)
    records = []
    for frame in frames:
        img = images.get(frame["name"])
        if img is None:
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
