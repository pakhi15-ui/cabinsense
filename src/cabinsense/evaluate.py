"""Run a model on a test set and score it.

    # zero-shot baseline
    python -m cabinsense.evaluate run --data data/processed/test.jsonl --out results/base --load-4bit
    # fine-tuned
    python -m cabinsense.evaluate run --data data/processed/test.jsonl --adapter outputs/lora --out results/lora --load-4bit
    # re-score saved predictions (no GPU needed)
    python -m cabinsense.evaluate score --predictions results/base/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .data.common import read_jsonl, write_jsonl
from .metrics import score
from .model import DEFAULT_MODEL


def run(args: argparse.Namespace) -> dict:
    from .infer import Predictor
    from .model import load_model

    records = list(read_jsonl(args.data))
    if args.limit_per_task:
        kept, seen = [], {}
        for r in records:
            if seen.get(r["task"], 0) < args.limit_per_task:
                kept.append(r)
                seen[r["task"]] = seen.get(r["task"], 0) + 1
        records = kept

    model, processor = load_model(args.model, args.adapter, load_in_4bit=args.load_4bit)
    predictor = Predictor(model, processor, max_new_tokens=args.max_new_tokens)

    rows = []
    start = time.perf_counter()
    for i in range(0, len(records), args.batch_size):
        batch = records[i : i + args.batch_size]
        outputs = predictor.generate([r["image"] for r in batch], [r["task"] for r in batch])
        for r, o in zip(batch, outputs):
            rows.append({"id": r["id"], "task": r["task"], "target": r["target"], "output": o})
        print(f"{len(rows)}/{len(records)}", flush=True)
    elapsed = time.perf_counter() - start

    out = Path(args.out)
    write_jsonl(out / "predictions.jsonl", rows)
    metrics = score(rows)
    metrics["_run"] = {
        "model": args.model,
        "adapter": args.adapter,
        "load_in_4bit": args.load_4bit,
        "n": len(rows),
        "seconds_per_image": elapsed / max(1, len(rows)),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def rescore(args: argparse.Namespace) -> dict:
    metrics = score(list(read_jsonl(args.predictions)))
    if args.out:
        Path(args.out).write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--adapter")
    r.add_argument("--load-4bit", action="store_true")
    r.add_argument("--batch-size", type=int, default=4)
    r.add_argument("--max-new-tokens", type=int, default=256)
    r.add_argument("--limit-per-task", type=int)
    s = sub.add_parser("score")
    s.add_argument("--predictions", required=True)
    s.add_argument("--out")
    args = p.parse_args(argv)
    metrics = run(args) if args.cmd == "run" else rescore(args)
    print(json.dumps({k: {m: v for m, v in d.items() if not isinstance(v, dict)} for k, d in metrics.items()}, indent=2))


if __name__ == "__main__":
    main()
