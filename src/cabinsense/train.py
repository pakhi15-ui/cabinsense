"""QLoRA fine-tuning of a vision-language model on CabinSense data.

    python -m cabinsense.train --config configs/qlora_t4.yaml

Only the language model's attention/MLP projections get LoRA adapters; the
vision encoder stays frozen. Loss is computed on the answer tokens only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

from .data.common import read_jsonl
from .images import DEFAULT_MAX_PIXELS, load_image
from .model import DEFAULT_MODEL
from .prompts import build_messages

IGNORE_INDEX = -100
# Match q/k/v/o and MLP projections everywhere except inside the vision tower.
LLM_LORA_TARGETS = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


@dataclass
class TrainConfig:
    model_id: str = DEFAULT_MODEL
    train_file: str = "data/processed/train.jsonl"
    val_file: str = "data/processed/val.jsonl"
    output_dir: str = "outputs/cabinsense-lora"
    load_in_4bit: bool = True
    max_pixels: int = DEFAULT_MAX_PIXELS
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: str = LLM_LORA_TARGETS
    epochs: float = 1.0
    max_steps: int = -1
    learning_rate: float = 2e-4
    batch_size: int = 2
    grad_accum: int = 8
    warmup_ratio: float = 0.03
    eval_steps: int = 100
    logging_steps: int = 10
    max_val_samples: int = 200
    max_train_hours: float = 0.0  # stop cleanly and save after this long (0 = no limit)
    seed: int = 0
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str) -> "TrainConfig":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**raw)


def world_size() -> int:
    """Number of training processes (2 when launched with torchrun on 2 GPUs)."""
    return int(os.environ.get("WORLD_SIZE", "1"))


def warmup_steps(n_train: int, cfg: "TrainConfig", n_procs: int = 1) -> int:
    """Warmup as an integer step count.

    transformers 5.x dropped ``warmup_ratio``; an int ``warmup_steps`` works
    on every version, so the ratio is converted here.
    """
    if cfg.max_steps > 0:
        total = cfg.max_steps
    else:
        per_step = cfg.batch_size * cfg.grad_accum * n_procs
        total = math.ceil(math.ceil(n_train / per_step) * cfg.epochs)
    return max(1, round(total * cfg.warmup_ratio)) if cfg.warmup_ratio > 0 else 0


def answer_text(target: dict) -> str:
    return json.dumps(target, ensure_ascii=False)


class Collator:
    """Turns records into model inputs with prompt tokens masked out of the loss."""

    def __init__(self, processor, max_pixels: int = DEFAULT_MAX_PIXELS):
        self.processor = processor
        self.max_pixels = max_pixels
        self.processor.tokenizer.padding_side = "right"

    def __call__(self, batch: list[dict]) -> dict:
        images = [load_image(r["image"], self.max_pixels) for r in batch]
        full, prompts = [], []
        for r, img in zip(batch, images):
            prompt = self.processor.apply_chat_template(
                build_messages(r["task"], img), tokenize=False, add_generation_prompt=True
            )
            text = self.processor.apply_chat_template(
                build_messages(r["task"], img, answer_text(r["target"])), tokenize=False
            )
            if not text.startswith(prompt):
                raise ValueError("Chat template: full conversation does not start with the prompt; masking would be wrong.")
            full.append(text)
            prompts.append(prompt)

        enc = self.processor(text=full, images=images, padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = IGNORE_INDEX
        for i, (prompt, img) in enumerate(zip(prompts, images)):
            # Image placeholders expand to many tokens, so count with the image.
            n_prompt = self.processor(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
            labels[i, :n_prompt] = IGNORE_INDEX
        enc["labels"] = labels
        return dict(enc)


def time_budget_callback(hours: float):
    """Stop training cleanly once ``hours`` have passed, so a run never hits
    the platform's session limit and loses everything.

    With several processes (DDP) every rank must stop at the same step, or
    they deadlock; the decision is therefore all-reduced across ranks.
    """
    import torch
    import torch.distributed as dist
    from transformers import TrainerCallback

    class TimeBudget(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.start = time.time()

        def on_step_end(self, args, state, control, **kwargs):
            over = time.time() - self.start > hours * 3600
            if dist.is_available() and dist.is_initialized():
                flag = torch.tensor([float(over)], device=f"cuda:{torch.cuda.current_device()}")
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                over = bool(flag.item())
            if over:
                control.should_training_stop = True
                control.should_save = True
            return control

    return TimeBudget()


def train(cfg: TrainConfig) -> None:
    n_procs = world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if n_procs == 1:
        # Single process on a 2-GPU machine: keep the 4-bit model on one GPU,
        # or the Trainer wraps it in DataParallel and fails. Set before torch loads.
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments

    from .model import compute_dtype, load_model

    # With torchrun (DDP) each process holds a full copy of the model on its own GPU.
    model, processor = load_model(
        cfg.model_id, load_in_4bit=cfg.load_in_4bit, for_training=True, device_index=local_rank
    )
    if cfg.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_targets,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    train_ds = list(read_jsonl(cfg.train_file))
    val_ds = list(read_jsonl(cfg.val_file))[: cfg.max_val_samples] if cfg.val_file else None
    dtype = compute_dtype()
    args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps(len(train_ds), cfg, n_procs),
        logging_steps=cfg.logging_steps,
        eval_strategy="steps" if val_ds else "no",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.eval_steps,
        save_total_limit=2,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if cfg.load_in_4bit else "adamw_torch",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        ddp_find_unused_parameters=False if n_procs > 1 else None,
        report_to="none",
        seed=cfg.seed,
        **cfg.extra,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=Collator(processor, cfg.max_pixels),
        callbacks=[time_budget_callback(cfg.max_train_hours)] if cfg.max_train_hours > 0 else None,
    )
    trainer.train()
    final = Path(cfg.output_dir) / "final"
    trainer.save_model(str(final))  # main process only; saves the LoRA adapter
    if trainer.is_world_process_zero():
        processor.save_pretrained(final)
        summary = {
            "global_step": trainer.state.global_step,
            "max_steps": trainer.state.max_steps,
            "processes": n_procs,
            "effective_batch": cfg.batch_size * cfg.grad_accum * n_procs,
            "stopped_by_time_budget": trainer.state.global_step < trainer.state.max_steps,
        }
        (final / "train_config.json").write_text(json.dumps(asdict(cfg) | {"run": summary}, indent=2))
        (final / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
        print(f"Saved adapter to {final}: {summary}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--max-steps", type=int, help="override, e.g. for a quick smoke test")
    args = p.parse_args(argv)
    cfg = TrainConfig.from_yaml(args.config)
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    train(cfg)


if __name__ == "__main__":
    main()
