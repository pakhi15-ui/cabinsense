import json

from cabinsense.data.build import build, parse_args
from cabinsense.data.common import read_jsonl
from cabinsense.schema import validate_output


def test_build_end_to_end(fake_datasets, tmp_path):
    out = tmp_path / "processed"
    args = parse_args([
        "--bdd-train-labels", str(fake_datasets["bdd_labels"]),
        "--bdd-train-images", str(fake_datasets["bdd_images"]),
        "--bdd-val-labels", str(fake_datasets["bdd_labels"]),
        "--bdd-val-images", str(fake_datasets["bdd_images"]),
        "--statefarm-root", str(fake_datasets["statefarm"]),
        "--out", str(out),
        "--train-per-task", "20", "--val-per-task", "5", "--test-per-task", "10",
    ])
    stats = build(args)
    assert stats["test"]["by_task"] == {"road": 10, "cabin": 10}

    splits = {s: list(read_jsonl(out / f"{s}.jsonl")) for s in ("train", "val", "test")}
    for recs in splits.values():
        for r in recs:
            assert validate_output(r["task"], r["target"]), r

    # No driver appears in more than one split.
    subjects = {s: {r["meta"]["subject"] for r in recs if r["task"] == "cabin"} for s, recs in splits.items()}
    assert not subjects["train"] & subjects["test"]
    assert not subjects["train"] & subjects["val"]
    assert not subjects["val"] & subjects["test"]
    assert json.loads((out / "stats.json").read_text())["train"]["total"] == len(splits["train"])


def test_bdd_images_found_in_nested_subfolders(fake_datasets):
    from cabinsense.data.bdd100k import load_bdd100k

    nested = fake_datasets["bdd_images"] / "trainA"
    nested.mkdir()
    moved = sorted(fake_datasets["bdd_images"].glob("*.jpg"))[:15]
    for img in moved:
        img.rename(nested / img.name)
    recs = load_bdd100k(fake_datasets["bdd_labels"], fake_datasets["bdd_images"], "train")
    assert len(recs) == 40
    assert sum("/trainA/" in r["image"] for r in recs) == 15
