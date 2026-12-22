"""CabinSense demo: a Gradio web app.

    # on a GPU (e.g. Kaggle), with the trained adapter and example images
    python -m cabinsense.app --adapter outputs/cabinsense-lora/final \
        --bdd-images .../images/100k/val --statefarm-root .../state-farm-distracted-driver-detection --share

    # layout check without a model (placeholder outputs, clearly labelled)
    python -m cabinsense.app --placeholder

Upload a front-camera or driver-camera image and get the driver alert, the
structured JSON and an annotated frame. "Compare with base model" runs the same
image through the model with the LoRA adapter switched off, so the effect of
fine-tuning is visible side by side.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Protocol

from PIL import Image

from .parsing import extract_json
from .schema import validate_output
from .viz import alert_card, annotate

TASKS = [("Front camera: road hazards", "road"), ("Driver camera: distraction", "cabin")]


class Engine(Protocol):
    description: str
    can_compare: bool

    def run(self, image: Image.Image, task: str, use_adapter: bool = True) -> str: ...


class ModelEngine:
    """The real model. With an adapter, ``use_adapter=False`` gives the base model."""

    def __init__(self, model_id: str, adapter: str | None, load_in_4bit: bool = True):
        from .infer import Predictor
        from .model import device_kind, load_model

        model, processor = load_model(model_id, adapter, load_in_4bit=load_in_4bit)
        self.model = model
        self.predictor = Predictor(model, processor)
        self.can_compare = adapter is not None
        name = model_id.split("/")[-1]
        self.description = f"{name} + LoRA adapter on {device_kind()}" if adapter else f"{name} (base, no adapter) on {device_kind()}"

    def run(self, image: Image.Image, task: str, use_adapter: bool = True) -> str:
        if use_adapter or not self.can_compare:
            return self.predictor.generate([image], [task])[0]
        with self.model.disable_adapter():
            return self.predictor.generate([image], [task])[0]


class PlaceholderEngine:
    """Fixed outputs for checking the layout without a GPU. Never presented as model output."""

    description = "PLACEHOLDER outputs, no model loaded (layout check only)"
    can_compare = True

    def run(self, image: Image.Image, task: str, use_adapter: bool = True) -> str:
        if task == "road":
            if not use_adapter:
                return 'Here is the analysis: {"scene": {"weather": "clear", "time_of_day": "day"}, "hazards": [{"type": "car", "position": "left", "urgency": "high"}, {"type": "bus", "position": "right", "urgency": "medium"}], "risk": "high", "alert": "Multiple vehicles detected."}'
            return json.dumps(
                {
                    "scene": {"weather": "rain", "time_of_day": "night"},
                    "hazards": [
                        {"type": "pedestrian", "position": "center", "urgency": "high"},
                        {"type": "car", "position": "left", "urgency": "medium"},
                    ],
                    "risk": "high",
                    "alert": "Pedestrian ahead, slow down now. 1 more hazard nearby. Reduced visibility (night, rain).",
                }
            )
        if not use_adapter:
            return json.dumps({"driver_state": "safe_driving", "distracted": False, "risk": "low", "alert": "Driver attentive."})
        return json.dumps(
            {
                "driver_state": "texting_right",
                "distracted": True,
                "risk": "high",
                "alert": "Put the phone down and keep your eyes on the road.",
            }
        )


def _parse(task: str, text: str) -> dict | None:
    parsed = validate_output(task, extract_json(text))
    return parsed.model_dump() if parsed else None


def analyze(engine: Engine, image: Image.Image | None, task: str, compare: bool) -> dict:
    """Everything the UI shows for one request. Kept free of Gradio for testing."""
    if image is None:
        raise ValueError("Upload an image or pick an example first.")
    t0 = time.perf_counter()
    raw = engine.run(image, task, use_adapter=True)
    seconds = time.perf_counter() - t0
    result = _parse(task, raw)
    out = {
        "annotated": annotate(image, task, result),
        "card": alert_card(task, result, seconds, title="Fine-tuned (LoRA)" if engine.can_compare else "Model"),
        "json": json.dumps(result, indent=2) if result else raw,
        "base_visible": False,
        "base_card": "",
        "base_raw": "",
    }
    if compare and engine.can_compare:
        t0 = time.perf_counter()
        base_raw = engine.run(image, task, use_adapter=False)
        base_seconds = time.perf_counter() - t0
        out.update(
            base_visible=True,
            base_card=alert_card(task, _parse(task, base_raw), base_seconds, title="Base model (before fine-tuning)"),
            base_raw=base_raw,
        )
    return out


def find_examples(bdd_images: str | None, statefarm_root: str | None, n_road: int = 4) -> list[list[str]]:
    """Example images from the *test* side of each dataset, read at runtime.

    Dataset images are never copied into the repo (their licences forbid
    redistribution); they are only read from wherever the datasets are mounted.
    """
    from .data.common import stable_fraction
    from .data.statefarm import split_subjects

    examples: list[list[str]] = []
    if bdd_images:
        # BDD100K "val" is this project's test split: never trained on.
        files = sorted(Path(bdd_images).rglob("*.jpg"), key=lambda p: stable_fraction(p.name))
        examples += [[str(p), "road"] for p in files[:n_road]]
    if statefarm_root:
        root = Path(statefarm_root)
        with (root / "driver_imgs_list.csv").open() as f:
            rows = list(csv.DictReader(f))
        test_subjects = {s for s, split in split_subjects([r["subject"] for r in rows]).items() if split == "test"}
        for cls in ("c1", "c2", "c7", "c0"):  # texting, phone call, reaching behind, safe
            row = next((r for r in rows if r["classname"] == cls and r["subject"] in test_subjects), None)
            if row:
                examples.append([str(root / "imgs" / "train" / cls / row["img"]), "cabin"])
    return examples


CSS = """
.gradio-container {max-width: 1180px !important; margin: auto}
#title h1 {margin-bottom: 0}
#subtitle p {opacity: 0.75; margin-top: 4px}
"""


def build_ui(engine: Engine, examples: list[list[str]] | None = None):
    import gradio as gr

    def on_analyze(image, task, compare):
        try:
            o = analyze(engine, image, task, compare)
        except ValueError as e:
            raise gr.Error(str(e))
        return (o["annotated"], o["card"], o["json"], gr.update(visible=o["base_visible"]), o["base_card"], o["base_raw"])

    with gr.Blocks(title="CabinSense") as demo:
        gr.Markdown("# CabinSense", elem_id="title")
        gr.Markdown(
            "In-car safety co-pilot: a 3B vision-language model fine-tuned with QLoRA to report road hazards "
            f"and driver distraction as validated JSON.  \n**Running:** {engine.description}",
            elem_id="subtitle",
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                image = gr.Image(type="pil", label="Camera frame", height=340, sources=["upload", "clipboard"])
                task = gr.Radio(TASKS, value="road", label="Which camera is this?")
                compare = gr.Checkbox(
                    value=engine.can_compare,
                    label="Compare with base model (same image, adapter switched off)",
                    visible=engine.can_compare,
                )
                run = gr.Button("Analyze", variant="primary")
                if examples:
                    gr.Examples(examples, inputs=[image, task], label="Test-set examples (never seen in training)")
            with gr.Column(scale=6):
                card = gr.HTML()
                annotated = gr.Image(label="What the model found", show_label=False, height=340, interactive=False)
                with gr.Column(visible=False) as base_group:
                    base_card = gr.HTML()
                    base_raw = gr.Code(label="Base model raw output", language=None, lines=4)
                json_out = gr.Code(label="Structured output (JSON)", language="json", lines=10)
        gr.Markdown(
            "Held-out test results: hazard F1 0.22 → 0.57, hallucinated hazards 53% → 12%, "
            "driver-state accuracy 32% → 82%, distracted drivers caught 67% → 96%. "
            "[Code and method](https://github.com/pakhi15-ui/cabinsense)"
        )
        run.click(on_analyze, [image, task, compare], [annotated, card, json_out, base_group, base_card, base_raw])
    return demo


def main(argv=None) -> None:
    from .model import DEFAULT_MODEL

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter", help="LoRA adapter folder (the one with adapter_config.json)")
    p.add_argument("--no-4bit", action="store_true", help="load in 16-bit even on an NVIDIA GPU")
    p.add_argument("--bdd-images", help="BDD100K images/100k/val folder, for examples")
    p.add_argument("--statefarm-root", help="State Farm dataset folder, for examples")
    p.add_argument("--placeholder", action="store_true", help="no model; fixed outputs to check the layout")
    p.add_argument("--share", action="store_true", help="create a public gradio.live link")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args(argv)

    engine: Engine = PlaceholderEngine() if args.placeholder else ModelEngine(args.model, args.adapter, not args.no_4bit)
    examples = find_examples(args.bdd_images, args.statefarm_root)
    allowed = [x for x in (args.bdd_images, args.statefarm_root) if x]
    build_ui(engine, examples).launch(share=args.share, server_port=args.port, css=CSS, allowed_paths=allowed)


if __name__ == "__main__":
    main()
