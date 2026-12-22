"""Generate notebooks/kaggle_demo.ipynb: run the CabinSense web demo on a Kaggle GPU."""

import json
from pathlib import Path

REPO = "https://github.com/pakhi15-ui/cabinsense.git"

cells = [
    ("md", """# CabinSense demo (Gradio, Kaggle GPU)

**Setup (once):**
1. Settings → Accelerator → **GPU T4 x2** (one is used) and Internet **on**.
2. *Add Input* → **Notebooks** → your training notebook (the one whose version finished). Its output holds the trained LoRA adapter.
3. Optional, for example images: *Add Input* → **state-farm-distracted-driver-detection** and **solesensei/bdd100k**.

**Run:** *Run All*. The last cell prints a public link like `https://xxxx.gradio.live`, which works for 72 hours
while this session is running. Open it on your phone or laptop. Stop the session when you are done (power button) to save GPU hours."""),
    ("code", f"""import os
if not os.path.isdir("/kaggle/working/cabinsense/.git"):
    !git clone -q {REPO} /kaggle/working/cabinsense
else:
    !git -C /kaggle/working/cabinsense pull -q
%cd /kaggle/working/cabinsense
!pip install -q -U "transformers>=4.51" "peft>=0.14" "accelerate>=1.2" "bitsandbytes>=0.45" "gradio>=6,<7"
!pip install -q -e ."""),
    ("md", "## Find the trained adapter and the example images"),
    ("code", """import os
from pathlib import Path

ADAPTER = BDD_VAL_IMAGES = STATEFARM_ROOT = None
for root, dirs, files in os.walk("/kaggle/input"):
    r = Path(root)
    if r.parent.name == "100k" and r.name in ("train", "val", "test"):
        if r.name == "val":
            BDD_VAL_IMAGES = BDD_VAL_IMAGES or r
        dirs[:] = []          # don't walk into image folders
        continue
    if r.name == "train" and r.parent.name == "imgs":
        dirs[:] = []
    if "driver_imgs_list.csv" in files:
        STATEFARM_ROOT = STATEFARM_ROOT or r
    if r.name == "final" and "adapter_config.json" in files:
        ADAPTER = ADAPTER or r

print("ADAPTER        ", ADAPTER)
print("BDD_VAL_IMAGES ", BDD_VAL_IMAGES)
print("STATEFARM_ROOT ", STATEFARM_ROOT)
assert ADAPTER, "No trained adapter found: add your training notebook's output as an input (see the top cell)." """),
    ("md", "## Launch the demo\\nThe first start downloads the base model (about 1 minute). Wait for the `gradio.live` link."),
    ("code", """args = f'--adapter "{ADAPTER}" --share'
if BDD_VAL_IMAGES:
    args += f' --bdd-images "{BDD_VAL_IMAGES}"'
if STATEFARM_ROOT:
    args += f' --statefarm-root "{STATEFARM_ROOT}"'
!GRADIO_ANALYTICS_ENABLED=False python -m cabinsense.app {args}"""),
]

nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": src}
        if kind == "md"
        else {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
        for kind, src in cells
    ],
    "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "accelerator": "GPU"},
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_demo.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out}")
