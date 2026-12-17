"""Generate notebooks/kaggle_train.ipynb (keeps the notebook diff-friendly to edit here)."""

import json
from pathlib import Path

REPO = "https://github.com/pakhi15-ui/cabinsense.git"

REPO_PUBLIC = REPO

cells = [
    ("md", """# CabinSense: QLoRA fine-tuning of a VLM on Kaggle (T4)

**Before running:**
1. Settings → Accelerator → **GPU T4 x2** (one GPU is used) and Internet **on**.
2. *Add Input* → competition **state-farm-distracted-driver-detection** (join the competition first to accept its rules).
3. *Add Input* → a **BDD100K** dataset that contains `images/100k/{train,val}` and the label JSONs (search "bdd100k").
4. **If the repo is private:** create a GitHub fine-grained token with *Contents: read* on this repo, then add it in Kaggle under *Add-ons → Secrets* as `GITHUB_TOKEN`. Not needed once the repo is public.

Budget: baseline eval ~20 min, training ~2–3 h, fine-tuned eval ~15 min."""),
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
    ("md", "## 3. Zero-shot baseline (base model, no fine-tuning)"),
    ("code", """!python -m cabinsense.evaluate run --data data/processed/test.jsonl --out results/base \\
    --load-4bit --limit-per-task 200 --batch-size 8"""),
    ("md", "## 4. Smoke test, then full QLoRA training\nThe 5-step run catches setup errors in a minute. Watch that the loss goes down and is not `nan`."),
    ("code", """!python -m cabinsense.train --config configs/qlora_t4.yaml --max-steps 5"""),
    ("code", """!python -m cabinsense.train --config configs/qlora_t4.yaml"""),
    ("md", "## 5. Evaluate the fine-tuned model on the same test images"),
    ("code", """!python -m cabinsense.evaluate run --data data/processed/test.jsonl --out results/lora \\
    --adapter outputs/cabinsense-lora/final --load-4bit --limit-per-task 200 --batch-size 8
!python -m cabinsense.report base=results/base/metrics.json lora=results/lora/metrics.json"""),
    ("md", "## 6. Save outputs\nDownload `cabinsense_outputs.zip` from the Output tab (adapter + metrics + predictions)."),
    ("code", """!zip -qr /kaggle/working/cabinsense_outputs.zip outputs/cabinsense-lora/final results data/processed/stats.json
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
