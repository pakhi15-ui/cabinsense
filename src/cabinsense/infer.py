"""Batched inference: image(s) + task -> raw text and parsed JSON."""

from __future__ import annotations

from .images import DEFAULT_MAX_PIXELS, load_image
from .parsing import extract_json
from .prompts import build_messages
from .schema import validate_output


class Predictor:
    def __init__(self, model, processor, max_new_tokens: int = 256, max_pixels: int = DEFAULT_MAX_PIXELS):
        self.model = model
        self.processor = processor
        self.max_new_tokens = max_new_tokens
        self.max_pixels = max_pixels
        # Decoder-only generation needs left padding in a batch.
        self.processor.tokenizer.padding_side = "left"

    def generate(self, images: list, tasks: list[str]) -> list[str]:
        import torch

        imgs = [load_image(i, self.max_pixels) for i in images]
        texts = [
            self.processor.apply_chat_template(build_messages(t, img), tokenize=False, add_generation_prompt=True)
            for t, img in zip(tasks, imgs)
        ]
        inputs = self.processor(text=texts, images=imgs, return_tensors="pt", padding=True).to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)

    def predict(self, image, task: str) -> dict:
        text = self.generate([image], [task])[0]
        parsed = validate_output(task, extract_json(text))
        return {"raw": text, "json": parsed.model_dump() if parsed else None, "valid": parsed is not None}
