from cabinsense.labels import Box, cabin_target, road_hazards, road_target
from cabinsense.schema import validate_output

W, H = 1280, 720


def test_close_pedestrian_ahead_is_high_risk():
    t = road_target([Box("pedestrian", 560, 300, 720, 600)], W, H, "clear", "daytime")
    assert t["hazards"] == [{"type": "pedestrian", "position": "center", "urgency": "high"}]
    assert t["risk"] == "high"
    assert t["alert"].startswith("Pedestrian ahead, slow down")
    assert validate_output("road", t)


def test_far_side_cars_are_ignored_and_road_is_clear():
    t = road_target([Box("car", 0, 350, 60, 380)], W, H, "overcast", "daytime")
    assert t["hazards"] == []
    assert t["risk"] == "low"
    assert t["scene"]["weather"] == "cloudy"


def test_red_light_and_green_light():
    hz = road_hazards([Box("traffic light", 600, 50, 650, 150, "red"), Box("traffic light", 0, 0, 50, 90, "green")], W, H)
    assert [h["type"] for h in hz] == ["red_light"]


def test_bicycle_not_double_counted_with_rider():
    hz = road_hazards([Box("rider", 900, 300, 1000, 500), Box("bicycle", 900, 350, 1000, 520)], W, H)
    assert [h["type"] for h in hz] == ["cyclist"]
    assert hz[0]["position"] == "right"


def test_hazards_capped_and_sorted_by_urgency():
    boxes = [Box("pedestrian", 100 * i, 300, 100 * i + 20, 340) for i in range(8)]
    boxes.append(Box("truck", 450, 200, 850, 650))
    hz = road_hazards(boxes, W, H)
    assert len(hz) == 5
    assert hz[0] == {"type": "truck", "position": "center", "urgency": "high"}


def test_night_bumps_risk_when_hazards_present():
    t = road_target([Box("pedestrian", 50, 300, 80, 360)], W, H, "clear", "night")
    assert t["hazards"][0]["urgency"] == "low"
    assert t["risk"] == "medium"
    assert "night" in t["alert"]


def test_cabin_targets_validate():
    for state in ["safe_driving", "texting_left", "drinking"]:
        t = cabin_target(state)
        assert validate_output("cabin", t)
    assert cabin_target("safe_driving")["distracted"] is False
    assert cabin_target("texting_left")["risk"] == "high"
