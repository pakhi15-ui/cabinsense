"""Build train/val/test JSONL files from the raw datasets.

Example (Kaggle)::

    python -m cabinsense.data.build \
        --bdd-train-labels .../bdd100k_labels_images_train.json \
        --bdd-train-images .../images/100k/train \
        --bdd-val-labels   .../bdd100k_labels_images_val.json \
        --bdd-val-images   .../images/100k/val \
        --statefarm-root   /kaggle/input/state-farm-distracted-driver-detection \
        --out data/processed
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .bdd100k import load_bdd100k, road_group
from .common import balanced_sample, stable_fraction, write_jsonl
from .statefarm import cabin_group, load_statefarm

DEFAULT_SIZES = {"train": 3000, "val": 300, "test": 500}


def build(args: argparse.Namespace) -> dict:
    sizes = {"train": args.train_per_task, "val": args.val_per_task, "test": args.test_per_task}
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    if args.bdd_train_labels:
        # Official BDD val is our test set; official train is split into train/val.
        bdd_train = load_bdd100k(args.bdd_train_labels, args.bdd_train_images, "train")
        road = {
            "train": [r for r in bdd_train if stable_fraction(r["id"]) >= 0.05],
            "val": [r for r in bdd_train if stable_fraction(r["id"]) < 0.05],
            "test": load_bdd100k(args.bdd_val_labels, args.bdd_val_images, "val") if args.bdd_val_labels else [],
        }
        for split, recs in road.items():
            splits[split] += balanced_sample(recs, road_group, sizes[split], seed=args.seed)

    if args.statefarm_root:
        cabin = load_statefarm(args.statefarm_root, seed=args.seed)
        for split, recs in cabin.items():
            splits[split] += balanced_sample(recs, cabin_group, sizes[split], seed=args.seed)

    out = Path(args.out)
    stats = {}
    for split, recs in splits.items():
        write_jsonl(out / f"{split}.jsonl", recs)
        stats[split] = {
            "total": len(recs),
            "by_task": dict(Counter(r["task"] for r in recs)),
            "road_risk": dict(Counter(r["target"]["risk"] for r in recs if r["task"] == "road")),
            "cabin_state": dict(Counter(r["target"]["driver_state"] for r in recs if r["task"] == "cabin")),
        }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bdd-train-labels")
    p.add_argument("--bdd-train-images")
    p.add_argument("--bdd-val-labels")
    p.add_argument("--bdd-val-images")
    p.add_argument("--statefarm-root")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--train-per-task", type=int, default=DEFAULT_SIZES["train"])
    p.add_argument("--val-per-task", type=int, default=DEFAULT_SIZES["val"])
    p.add_argument("--test-per-task", type=int, default=DEFAULT_SIZES["test"])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.bdd_train_labels and not args.bdd_train_images:
        p.error("--bdd-train-images is required with --bdd-train-labels")
    if args.bdd_val_labels and not args.bdd_val_images:
        p.error("--bdd-val-images is required with --bdd-val-labels")
    if not (args.bdd_train_labels or args.statefarm_root):
        p.error("give at least one dataset (--bdd-train-labels or --statefarm-root)")
    return args


def main(argv=None) -> None:
    print(json.dumps(build(parse_args(argv)), indent=2))


if __name__ == "__main__":
    main()
