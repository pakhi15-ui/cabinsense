from cabinsense.prompts import PROMPTS, build_messages
from cabinsense.schema import DRIVER_STATES, HAZARD_TYPES


def test_prompts_list_full_vocabulary():
    assert all(f'"{h}"' in PROMPTS["road"] for h in HAZARD_TYPES)
    assert all(f'"{s}"' in PROMPTS["cabin"] for s in DRIVER_STATES)


def test_messages_shape():
    msgs = build_messages("cabin", "img", answer="{}")
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["content"][0] == {"type": "image", "image": "img"}
