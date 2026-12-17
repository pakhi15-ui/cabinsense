import json
from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def fake_datasets(tmp_path: Path) -> dict:
    """Tiny on-disk stand-ins for BDD100K and State Farm."""
    bdd_img = tmp_path / "bdd" / "images"
    bdd_img.mkdir(parents=True)
    frames = []
    for i in range(40):
        name = f"frame{i:03d}.jpg"
        Image.new("RGB", (64, 36)).save(bdd_img / name)
        labels = []
        if i % 2 == 0:  # big pedestrian in the middle -> high risk
            labels.append({"category": "pedestrian", "box2d": {"x1": 560, "y1": 300, "x2": 720, "y2": 600}})
        if i % 3 == 0:
            labels.append({"category": "traffic light", "box2d": {"x1": 100, "y1": 50, "x2": 140, "y2": 120},
                           "attributes": {"trafficLightColor": "red"}})
        frames.append({"name": name, "attributes": {"weather": "clear", "timeofday": "night" if i % 4 else "daytime"},
                       "labels": labels})
    bdd_labels = tmp_path / "bdd" / "labels.json"
    bdd_labels.write_text(json.dumps(frames))

    sf = tmp_path / "statefarm"
    rows = ["subject,classname,img"]
    for s in range(10):
        for c in range(10):
            d = sf / "imgs" / "train" / f"c{c}"
            d.mkdir(parents=True, exist_ok=True)
            name = f"img_{s}_{c}.jpg"
            Image.new("RGB", (64, 48)).save(d / name)
            rows.append(f"p{s:03d},c{c},{name}")
    (sf / "driver_imgs_list.csv").write_text("\n".join(rows) + "\n")
    return {"bdd_labels": bdd_labels, "bdd_images": bdd_img, "statefarm": sf}
