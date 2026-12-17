"""Deterministic rules that turn raw dataset annotations into target JSON.

Targets are derived from human ground-truth labels (boxes, classes), never
from another model, so the training signal is clean and the evaluation is
honest. Every threshold lives here so it can be documented and tuned.
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------- road ----

# BDD100K has used two category vocabularies over its releases; map both.
BDD_CATEGORY_MAP: dict[str, str | None] = {
    "pedestrian": "pedestrian",
    "person": "pedestrian",
    "rider": "cyclist",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "train": "train",
    "motorcycle": "motorcycle",
    "motor": "motorcycle",
    # A bicycle box overlaps its rider; the rider already carries the hazard.
    "bicycle": None,
    "bike": None,
    "traffic light": "traffic_light",
    "traffic sign": None,
}

WEATHER_MAP = {
    "clear": "clear",
    "partly cloudy": "cloudy",
    "overcast": "cloudy",
    "rainy": "rain",
    "snowy": "snow",
    "foggy": "fog",
}
TIME_MAP = {"daytime": "day", "night": "night", "dawn/dusk": "dawn_dusk"}

VULNERABLE = {"pedestrian", "cyclist", "motorcycle"}
VEHICLES = {"car", "truck", "bus", "train"}
URGENCY_RANK = {"high": 2, "medium": 1, "low": 0}
MAX_HAZARDS = 5
MIN_AREA = 0.0005  # ignore boxes smaller than 0.05% of the frame (except lights)


@dataclass(frozen=True)
class Box:
    category: str  # raw dataset category
    x1: float
    y1: float
    x2: float
    y2: float
    light_color: str | None = None  # "red" | "yellow" | "green" | None


def _position(cx: float) -> str:
    if cx < 1 / 3:
        return "left"
    if cx > 2 / 3:
        return "right"
    return "center"


def _urgency(kind: str, area: float, position: str) -> str:
    central = position == "center"
    if kind in VULNERABLE:
        if area >= 0.03 or (central and area >= 0.01):
            return "high"
        if area >= 0.003:
            return "medium"
        return "low"
    if kind in VEHICLES:
        if central and area >= 0.08:
            return "high"
        if (central and area >= 0.02) or area >= 0.05:
            return "medium"
        return "low"
    if kind == "red_light":
        return "high" if area >= 0.0015 else "medium"
    if kind == "yellow_light":
        return "medium"
    return "low"


def road_hazards(boxes: list[Box], width: float, height: float) -> list[dict]:
    """Rank and filter annotated boxes into at most MAX_HAZARDS hazards."""
    scored: list[tuple[int, float, dict]] = []
    frame = width * height
    for b in boxes:
        kind = BDD_CATEGORY_MAP.get(b.category)
        if kind is None:
            continue
        if kind == "traffic_light":
            if b.light_color not in ("red", "yellow"):
                continue
            kind = f"{b.light_color}_light"
        area = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1) / frame
        if area < MIN_AREA and not kind.endswith("_light"):
            continue
        pos = _position((b.x1 + b.x2) / 2 / width)
        urg = _urgency(kind, area, pos)
        # Low-urgency vehicles are background traffic; low-urgency vulnerable
        # road users are still worth reporting.
        if urg == "low" and kind not in VULNERABLE:
            continue
        scored.append((URGENCY_RANK[urg], area, {"type": kind, "position": pos, "urgency": urg}))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [h for _, _, h in scored[:MAX_HAZARDS]]


def road_risk(hazards: list[dict], weather: str, time_of_day: str) -> str:
    levels = {h["urgency"] for h in hazards}
    if "high" in levels:
        return "high"
    adverse = weather in {"rain", "snow", "fog"} or time_of_day == "night"
    if "medium" in levels or (adverse and hazards):
        return "medium"
    return "low"


_TYPE_PHRASE = {
    "pedestrian": "Pedestrian",
    "cyclist": "Cyclist",
    "motorcycle": "Motorcycle",
    "car": "Vehicle",
    "truck": "Truck",
    "bus": "Bus",
    "train": "Train",
    "red_light": "Red light",
    "yellow_light": "Yellow light",
}
_POS_PHRASE = {"left": "on the left", "center": "ahead", "right": "on the right"}


def road_alert(hazards: list[dict], risk: str, weather: str, time_of_day: str) -> str:
    conditions = []
    if time_of_day == "night":
        conditions.append("night")
    if weather in {"rain", "snow", "fog"}:
        conditions.append(weather)
    cond = f" Reduced visibility ({', '.join(conditions)})." if conditions else ""
    if not hazards:
        return f"Road ahead looks clear.{cond}".strip()
    top = hazards[0]
    what = f"{_TYPE_PHRASE[top['type']]} {_POS_PHRASE[top['position']]}"
    if top["type"] == "red_light":
        action = "prepare to stop."
    elif risk == "high":
        action = "slow down now."
    elif risk == "medium":
        action = "stay alert."
    else:
        action = "no action needed."
    extra = len(hazards) - 1
    more = f" {extra} more hazard{'s' if extra > 1 else ''} nearby." if extra else ""
    return f"{what}, {action}{more}{cond}"


def road_target(boxes: list[Box], width: float, height: float, weather_raw: str, time_raw: str) -> dict:
    weather = WEATHER_MAP.get(weather_raw, "unknown")
    tod = TIME_MAP.get(time_raw, "unknown")
    hazards = road_hazards(boxes, width, height)
    risk = road_risk(hazards, weather, tod)
    return {
        "scene": {"weather": weather, "time_of_day": tod},
        "hazards": hazards,
        "risk": risk,
        "alert": road_alert(hazards, risk, weather, tod),
    }


# --------------------------------------------------------------- cabin ----

# State Farm Distracted Driver Detection class ids.
STATEFARM_CLASSES = {
    "c0": "safe_driving",
    "c1": "texting_right",
    "c2": "phone_call_right",
    "c3": "texting_left",
    "c4": "phone_call_left",
    "c5": "operating_radio",
    "c6": "drinking",
    "c7": "reaching_behind",
    "c8": "hair_makeup",
    "c9": "talking_to_passenger",
}

CABIN_RISK = {
    "safe_driving": "low",
    "talking_to_passenger": "medium",
    "operating_radio": "medium",
    "drinking": "medium",
    "texting_right": "high",
    "texting_left": "high",
    "phone_call_right": "high",
    "phone_call_left": "high",
    "reaching_behind": "high",
    "hair_makeup": "high",
}

CABIN_ALERT = {
    "safe_driving": "Driver attentive.",
    "texting_right": "Put the phone down and keep your eyes on the road.",
    "texting_left": "Put the phone down and keep your eyes on the road.",
    "phone_call_right": "Hands-free calling is available. Please hang up the handheld call.",
    "phone_call_left": "Hands-free calling is available. Please hang up the handheld call.",
    "operating_radio": "Use voice control for media to keep your eyes on the road.",
    "drinking": "Keep both hands ready to steer.",
    "reaching_behind": "Face forward and keep your hands on the wheel.",
    "hair_makeup": "Grooming while driving is distracting. Eyes on the road.",
    "talking_to_passenger": "Keep your attention on the road while talking.",
}


def cabin_target(state: str) -> dict:
    return {
        "driver_state": state,
        "distracted": state != "safe_driving",
        "risk": CABIN_RISK[state],
        "alert": CABIN_ALERT[state],
    }
