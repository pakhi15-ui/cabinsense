"""Loading the base VLM, optionally in 4-bit, optionally with a LoRA adapter.

Runs on an NVIDIA GPU (4-bit via bitsandbytes), an Apple-silicon Mac (MPS,
float16, no 4-bit) or a CPU (float32, slow).
"""

from __future__ import annotations

import warnings

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


def device_kind() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compute_dtype():
    import torch

    kind = device_kind()
    if kind == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float16 if kind == "mps" else torch.float32


def load_model(
    model_id: str = DEFAULT_MODEL,
    adapter: str | None = None,
    load_in_4bit: bool = False,
    for_training: bool = False,
    device_index: int = 0,
):
    import torch  # noqa: F401
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    kind = device_kind()
    dtype = compute_dtype()
    if load_in_4bit and kind != "cuda":
        warnings.warn(f"4-bit loading needs an NVIDIA GPU; loading in {dtype} on {kind} instead.")
        load_in_4bit = False

    # `torch_dtype` was renamed `dtype` in transformers 4.56.
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kwargs: dict = {"dtype" if (major, minor) >= (4, 56) else "torch_dtype": dtype}
    if kind == "cuda":
        kwargs["device_map"] = {"": device_index}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    if kind != "cuda":
        model = model.to(kind)
    processor = AutoProcessor.from_pretrained(model_id)

    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=for_training)
    if not for_training:
        model.eval()
    return model, processor
