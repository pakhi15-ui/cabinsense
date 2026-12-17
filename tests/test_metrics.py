import json

from cabinsense.labels import cabin_target
from cabinsense.metrics import score
from cabinsense.parsing import extract_json, is_strict_json

ROAD_GOLD = {
    "scene": {"weather": "clear", "time_of_day": "day"},
    "hazards": [{"type": "pedestrian", "position": "center", "urgency": "high"},
                {"type": "car", "position": "left", "urgency": "medium"}],
    "risk": "high",
    "alert": "Pedestrian ahead, slow down now.",
}


def test_extract_json_handles_chatter_and_fences():
    assert extract_json('Sure! ```json\n{"a": 1}\n``` hope it helps') == {"a": 1}
    assert extract_json('prefix {"a": {"b": 2}} suffix') == {"a": {"b": 2}}
    assert extract_json("no json here") is None
    assert is_strict_json('{"a": 1}') and not is_strict_json('ok {"a": 1}')


def test_perfect_road_prediction():
    m = score([{"task": "road", "target": ROAD_GOLD, "output": json.dumps(ROAD_GOLD)}])["road"]
    assert m["hazard_f1"] == 1.0 and m["hallucination_rate"] == 0.0 and m["risk_accuracy"] == 1.0


def test_road_hallucination_and_partial_match():
    pred = dict(ROAD_GOLD, hazards=[{"type": "pedestrian", "position": "left", "urgency": "high"},
                                    {"type": "bus", "position": "center", "urgency": "low"}])
    m = score([{"task": "road", "target": ROAD_GOLD, "output": json.dumps(pred)}])["road"]
    assert m["hazard_f1"] == 0.0          # no (type, position) match
    assert m["hazard_type_f1"] == 0.5     # pedestrian type matches: P=1/2, R=1/2
    assert m["hallucination_rate"] == 0.5  # bus is not in the scene


def test_invalid_output_counts_as_wrong():
    rows = [{"task": "road", "target": ROAD_GOLD, "output": "I see a road."},
            {"task": "cabin", "target": cabin_target("texting_left"), "output": '{"driver_state": "sleeping"}'}]
    m = score(rows)
    assert m["road"]["schema_valid_rate"] == 0.0 and m["road"]["hazard_recall"] == 0.0
    assert m["cabin"]["state_accuracy"] == 0.0 and m["cabin"]["distraction_recall"] == 0.0


def test_cabin_scores():
    rows = [
        {"task": "cabin", "target": cabin_target("texting_left"), "output": json.dumps(cabin_target("texting_left"))},
        {"task": "cabin", "target": cabin_target("safe_driving"), "output": json.dumps(cabin_target("drinking"))},
    ]
    m = score(rows)["cabin"]
    assert m["state_accuracy"] == 0.5
    assert m["distraction_recall"] == 1.0 and m["distraction_precision"] == 0.5
    assert m["confusion"]["safe_driving"] == {"drinking": 1}
