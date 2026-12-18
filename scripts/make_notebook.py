"""Generate notebooks/kaggle_train.ipynb (keeps the notebook diff-friendly to edit here)."""

import json
from pathlib import Path

REPO = "https://github.com/pakhi15-ui/cabinsense.git"

REPO_PUBLIC = REPO

cells = [
    ("md", """# CabinSense: QLoRA fine-tuning of a VLM on Kaggle (2x T4)

**Setup (once):** Settings → Accelerator → **GPU T4 x2**, Internet **on**; *Add Input* → competition
**state-farm-distracted-driver-detection** (accept its rules first) and dataset **solesensei/bdd100k**.

**Run in the background (recommended, about 7.5 h):** *Save Version* → **Save & Run All (Commit)** → *Save*.
You can close the browser. When the version finishes, open it → **Output** → download `cabinsense_outputs.zip`.

What runs: build data (about 8 min) → QLoRA training on both GPUs (stops and saves at 6.5 h at most)
→ evaluation of the fine-tuned model (about 40 min) → before/after table. The zero-shot baseline is
already in the repo (`results/base/metrics.json`), so it is skipped."""),
    ("code", f"""REPO = "{REPO}"
try:  # private repo: use a Kaggle secret, never paste a token into the notebook
    from kaggle_secrets import UserSecretsClient
    REPO = REPO.replace("https://", f"https://x-access-token:{{UserSecretsClient().get_secret('GITHUB_TOKEN')}}@")
except Exception:
    pass  # public repo, or no secret set
import os
if os.path.isdir('/kaggle/working/cabinsense/.git'):
    !git -C /kaggle/working/cabinsense pull -q $REPO main
else:
    !git clone -q $REPO /kaggle/working/cabinsense
!git -C /kaggle/working/cabinsense remote set-url origin "{REPO_PUBLIC}"
%cd /kaggle/working/cabinsense
!pip install -q -U "transformers>=4.51" "peft>=0.14" "accelerate>=1.2" "bitsandbytes>=0.45"
!pip install -q -e .
!python -m pytest -q"""),
    ("md", "## 1. Find dataset paths automatically"),
    ("code", """import os
from pathlib import Path

# One pass over /kaggle/input; image folders are not descended into (fast).
P = {}
for root, dirs, files in os.walk("/kaggle/input"):
    r = Path(root)
    if r.parent.name == "100k" and r.name in ("train", "val"):
        P.setdefault(f"BDD_{r.name.upper()}_IMAGES", r)
        dirs[:] = []
        continue
    for f in files:
        if f.endswith("labels_images_train.json") or f == "det_train.json":
            P.setdefault("BDD_TRAIN_LABELS", r / f)
        elif f.endswith("labels_images_val.json") or f == "det_val.json":
            P.setdefault("BDD_VAL_LABELS", r / f)
        elif f == "driver_imgs_list.csv":
            P.setdefault("STATEFARM_ROOT", r)
    if r.name == "train" and r.parent.name == "imgs":
        dirs[:] = []

BDD_TRAIN_LABELS = P.get("BDD_TRAIN_LABELS"); BDD_VAL_LABELS = P.get("BDD_VAL_LABELS")
BDD_TRAIN_IMAGES = P.get("BDD_TRAIN_IMAGES"); BDD_VAL_IMAGES = P.get("BDD_VAL_IMAGES")
STATEFARM_ROOT = P.get("STATEFARM_ROOT")
for k in ["BDD_TRAIN_LABELS", "BDD_VAL_LABELS", "BDD_TRAIN_IMAGES", "BDD_VAL_IMAGES", "STATEFARM_ROOT"]:
    print(f"{k:18s} {P.get(k)}")
# If anything printed None, set it by hand above."""),
    ("md", "## 2. Build the dataset"),
    ("code", """!python -m cabinsense.data.build \\
    --bdd-train-labels "{BDD_TRAIN_LABELS}" --bdd-train-images "{BDD_TRAIN_IMAGES}" \\
    --bdd-val-labels "{BDD_VAL_LABELS}" --bdd-val-images "{BDD_VAL_IMAGES}" \\
    --statefarm-root "{STATEFARM_ROOT}" --out data/processed
!head -c 600 data/processed/train.jsonl"""),
    ("md", "## 3. Zero-shot baseline\nSkipped when `results/base/metrics.json` is already in the repo."),
    ("code", """import os
if os.path.exists("results/base/metrics.json"):
    print("Baseline already in repo, skipping.")
else:
    !python -m cabinsense.evaluate run --data data/processed/test.jsonl --out results/base \\
        --load-4bit --limit-per-task 200 --batch-size 8"""),
    ("md", """## 4. QLoRA training
Both GPUs via `torchrun` (one model copy each). If that fails within 30 minutes, it retries on one GPU.
Either way training stops and saves after at most 6.5 h."""),
    ("code", """import os, time, torch
!rm -rf outputs/cabinsense-lora
FINAL = "outputs/cabinsense-lora/final/adapter_config.json"
t0 = time.time()
print("GPUs:", torch.cuda.device_count())
if torch.cuda.device_count() >= 2:
    !torchrun --nproc_per_node 2 -m cabinsense.train --config configs/qlora_t4x2.yaml
if not os.path.exists(FINAL) and time.time() - t0 < 1800:
    print("2-GPU run did not finish; retrying on 1 GPU")
    !python -m cabinsense.train --config configs/qlora_t4.yaml
assert os.path.exists(FINAL), "Training did not produce an adapter; see the log above."
!cat outputs/cabinsense-lora/final/train_config.json | tail -8"""),
    ("md", "## 5. Evaluate the fine-tuned model on the same test images"),
    ("code", """!python -m cabinsense.evaluate run --data data/processed/test.jsonl --out results/lora \\
    --adapter outputs/cabinsense-lora/final --load-4bit --limit-per-task 200 --batch-size 8
!python -m cabinsense.report base=results/base/metrics.json lora=results/lora/metrics.json | tee results/comparison.md"""),
    ("md", "## 6. Save outputs\nDownload `cabinsense_outputs.zip` from the Output tab (adapter, metrics, predictions, training log)."),
    ("code", """!cd /kaggle/working/cabinsense && zip -qr /kaggle/working/cabinsense_outputs.zip outputs/cabinsense-lora/final results data/processed/stats.json
!ls -lh /kaggle/working/cabinsense_outputs.zip"""),
]

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": src}
        if kind == "md"
        else {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
        for kind, src in cells
    ],
    "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                 "accelerator": "GPU"},
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_train.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out}")
