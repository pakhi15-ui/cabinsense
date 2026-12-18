"""Loading the base VLM, optionally in 4-bit, optionally with a LoRA adapter."""

from __future__ import annotations

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


def compute_dtype():
    import torch

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if torch.cuda.is_available() else torch.float32


def load_model(
    model_id: str = DEFAULT_MODEL,
    adapter: str | None = None,
    load_in_4bit: bool = False,
    for_training: bool = False,
    device_index: int = 0,
):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    import transformers

    dtype = compute_dtype()
    # `torch_dtype` was renamed `dtype` in transformers 4.56.
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kwargs: dict = {"dtype" if (major, minor) >= (4, 56) else "torch_dtype": dtype}
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": device_index}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    processor = AutoProcessor.from_pretrained(model_id)

    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=for_training)
    if not for_training:
        model.eval()
    return model, processor
