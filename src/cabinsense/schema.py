"""Output schemas for the two CabinSense tasks.

The model must answer with a single JSON object that validates against one of
these schemas. Keeping the vocabulary closed (Literal types) is what makes the
output machine-checkable and lets us measure hallucinations precisely.
"""

from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError

Task = Literal["road", "cabin"]

HazardType = Literal[
    "pedestrian",
    "cyclist",
    "motorcycle",
    "car",
    "truck",
    "bus",
    "train",
    "red_light",
    "yellow_light",
]
Position = Literal["left", "center", "right"]
Level = Literal["low", "medium", "high"]
Weather = Literal["clear", "cloudy", "rain", "snow", "fog", "unknown"]
TimeOfDay = Literal["day", "night", "dawn_dusk", "unknown"]

DriverState = Literal[
    "safe_driving",
    "texting_right",
    "phone_call_right",
    "texting_left",
    "phone_call_left",
    "operating_radio",
    "drinking",
    "reaching_behind",
    "hair_makeup",
    "talking_to_passenger",
]

HAZARD_TYPES: tuple[str, ...] = get_args(HazardType)
DRIVER_STATES: tuple[str, ...] = get_args(DriverState)
LEVELS: tuple[str, ...] = get_args(Level)
WEATHERS: tuple[str, ...] = get_args(Weather)
TIMES_OF_DAY: tuple[str, ...] = get_args(TimeOfDay)
POSITIONS: tuple[str, ...] = get_args(Position)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Hazard(_Strict):
    type: HazardType
    position: Position
    urgency: Level


class Scene(_Strict):
    weather: Weather
    time_of_day: TimeOfDay


class RoadOutput(_Strict):
    scene: Scene
    hazards: list[Hazard] = Field(max_length=5)
    risk: Level
    alert: str = Field(min_length=1, max_length=200)


class CabinOutput(_Strict):
    driver_state: DriverState
    distracted: bool
    risk: Level
    alert: str = Field(min_length=1, max_length=200)


SCHEMAS: dict[str, type[BaseModel]] = {"road": RoadOutput, "cabin": CabinOutput}


def validate_output(task: str, obj: object) -> BaseModel | None:
    """Return the parsed model if ``obj`` matches the task schema, else None."""
    try:
        return SCHEMAS[task].model_validate(obj)
    except ValidationError:
        return None
