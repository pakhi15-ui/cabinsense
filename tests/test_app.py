import json

import pytest
from PIL import Image

from cabinsense.app import PlaceholderEngine, analyze, find_examples
from cabinsense.viz import alert_card, annotate

ROAD = {
    "scene": {"weather": "rain", "time_of_day": "night"},
    "hazards": [{"type": "pedestrian", "position": "center", "urgency": "high"},
                {"type": "car", "position": "left", "urgency": "medium"}],
    "risk": "high",
    "alert": "Pedestrian ahead, slow down now.",
}


def test_annotate_keeps_size_for_every_case():
    img = Image.new("RGB", (640, 360), (90, 90, 90))
    for task, result in [("road", ROAD), ("road", dict(ROAD, hazards=[], risk="low")),
                         ("cabin", {"driver_state": "texting_left", "distracted": True, "risk": "high", "alert": "x"}),
                         ("road", None), ("cabin", None)]:
        out = annotate(img, task, result)
        assert out.size == img.size and out.mode == "RGB"
        assert out.tobytes() != img.tobytes()  # something was drawn


def test_alert_card_escapes_and_colors():
    html = alert_card("road", dict(ROAD, alert="<b>hi</b>"), 1.23)
    assert "&lt;b&gt;hi&lt;/b&gt;" in html and "RISK HIGH" in html and "1.2 s" in html
    assert "INVALID" in alert_card("cabin", None)


def test_analyze_with_and_without_comparison():
    img = Image.new("RGB", (320, 180))
    eng = PlaceholderEngine()
    out = analyze(eng, img, "cabin", compare=False)
    assert json.loads(out["json"])["driver_state"] == "texting_right"
    assert out["base_visible"] is False
    out = analyze(eng, img, "road", compare=True)
    assert out["base_visible"] and "Base model" in out["base_card"]
    assert out["base_raw"].startswith("Here is the analysis")
    with pytest.raises(ValueError):
        analyze(eng, None, "road", compare=False)


def test_examples_come_from_test_side_only(fake_datasets):
    from cabinsense.data.statefarm import split_subjects

    ex = find_examples(str(fake_datasets["bdd_images"]), str(fake_datasets["statefarm"]), n_road=3)
    road = [e for e in ex if e[1] == "road"]
    cabin = [e for e in ex if e[1] == "cabin"]
    assert len(road) == 3 and len(cabin) == 4
    subjects = [f"p{s:03d}" for s in range(10)]
    test_subjects = {s for s, split in split_subjects(subjects).items() if split == "test"}
    for path, _ in cabin:
        subject = "p" + path.rsplit("img_", 1)[1].split("_")[0].zfill(3)
        assert subject in test_subjects


def test_ui_builds():
    pytest.importorskip("gradio")
    from cabinsense.app import build_ui

    demo = build_ui(PlaceholderEngine(), examples=None)
    assert demo is not None
