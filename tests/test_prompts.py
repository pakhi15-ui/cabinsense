from cabinsense.prompts import PROMPTS, build_messages
from cabinsense.schema import DRIVER_STATES, HAZARD_TYPES


def test_prompts_list_full_vocabulary():
    assert all(f'"{h}"' in PROMPTS["road"] for h in HAZARD_TYPES)
    assert all(f'"{s}"' in PROMPTS["cabin"] for s in DRIVER_STATES)


def test_messages_shape():
    msgs = build_messages("cabin", "img", answer="{}")
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["content"][0] == {"type": "image", "image": "img"}


def test_warmup_steps_from_ratio():
    from cabinsense.train import TrainConfig, warmup_steps

    cfg = TrainConfig(batch_size=2, grad_accum=8, epochs=1, warmup_ratio=0.03)
    assert warmup_steps(6000, cfg) == 11          # 375 steps * 0.03
    cfg.max_steps = 5
    assert warmup_steps(6000, cfg) == 1
    cfg.warmup_ratio = 0
    assert warmup_steps(6000, cfg) == 0


def test_warmup_counts_all_processes_and_configs_load():
    from cabinsense.train import TrainConfig, warmup_steps

    cfg = TrainConfig.from_yaml("configs/qlora_t4x2.yaml")
    assert cfg.batch_size * cfg.grad_accum * 2 == 16
    assert warmup_steps(6000, cfg, n_procs=2) == 11   # 375 steps * 0.03
    assert TrainConfig.from_yaml("configs/qlora_t4.yaml").max_train_hours == 6.5
