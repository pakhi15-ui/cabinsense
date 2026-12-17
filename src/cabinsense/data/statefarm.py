"""State Farm Distracted Driver Detection -> cabin records.

Expects the Kaggle competition layout::

    <root>/driver_imgs_list.csv      (subject,classname,img)
    <root>/imgs/train/c0..c9/*.jpg

Only the train split has labels, so we create our own train/val/test split
**by driver (subject)**. Splitting by image would leak the same person into
train and test and inflate accuracy, which is a common mistake on this dataset.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from ..labels import STATEFARM_CLASSES, cabin_target


def split_subjects(subjects: list[str], val_frac: float = 0.1, test_frac: float = 0.2, seed: int = 0) -> dict[str, str]:
    subs = sorted(set(subjects))
    random.Random(seed).shuffle(subs)
    n_test = max(1, round(len(subs) * test_frac))
    n_val = max(1, round(len(subs) * val_frac))
    assignment = {}
    for i, s in enumerate(subs):
        assignment[s] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return assignment


def load_statefarm(root: Path | str, seed: int = 0) -> dict[str, list[dict]]:
    root = Path(root)
    with (root / "driver_imgs_list.csv").open() as f:
        rows = list(csv.DictReader(f))
    assignment = split_subjects([r["subject"] for r in rows], seed=seed)
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for r in rows:
        img = root / "imgs" / "train" / r["classname"] / r["img"]
        if not img.exists():
            continue
        state = STATEFARM_CLASSES[r["classname"]]
        out[assignment[r["subject"]]].append(
            {
                "id": f"statefarm/{Path(r['img']).stem}",
                "task": "cabin",
                "image": str(img.resolve()),
                "target": cabin_target(state),
                "meta": {"source": "statefarm", "subject": r["subject"]},
            }
        )
    return out


def cabin_group(record: dict) -> str:
    return record["target"]["driver_state"]
