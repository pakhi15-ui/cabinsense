"""Image loading with a pixel budget.

VLMs like Qwen-VL turn every 28x28 patch into a token, so image size directly
drives memory and latency. Capping pixels is the main knob for fitting a T4
and for edge inference.
"""

from __future__ import annotations

import math

from PIL import Image

DEFAULT_MAX_PIXELS = 448 * 448  # about 256 visual tokens for Qwen2.5-VL


def load_image(path_or_image, max_pixels: int = DEFAULT_MAX_PIXELS) -> Image.Image:
    img = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    img = img.convert("RGB")
    w, h = img.size
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / (w * h))
        img = img.resize((max(28, int(w * scale)), max(28, int(h * scale))), Image.BICUBIC)
    return img
