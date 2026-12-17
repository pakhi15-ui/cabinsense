"""Prompts shared by zero-shot evaluation, training and inference.

The same prompt is used everywhere, so the base-vs-LoRA comparison is fair:
the only thing that changes is the weights.
"""

from __future__ import annotations

from .schema import DRIVER_STATES, HAZARD_TYPES, LEVELS, POSITIONS, TIMES_OF_DAY, WEATHERS


def _opts(values) -> str:
    return " | ".join(f'"{v}"' for v in values)


ROAD_PROMPT = f"""You are the perception module of an in-car safety assistant. Look at this front dashcam image.
Reply with ONLY one JSON object, no other text, in exactly this format:
{{"scene": {{"weather": W, "time_of_day": T}}, "hazards": [{{"type": H, "position": P, "urgency": U}}], "risk": U, "alert": "<one short sentence for the driver>"}}
W: {_opts(WEATHERS)}
T: {_opts(TIMES_OF_DAY)}
H: {_opts(HAZARD_TYPES)}
P: {_opts(POSITIONS)}
U: {_opts(LEVELS)}
List at most 5 hazards, most urgent first. Use [] if there are none. Only list what is visible."""

CABIN_PROMPT = f"""You are the driver-monitoring module of an in-car safety assistant. Look at this in-cabin camera image of the driver.
Reply with ONLY one JSON object, no other text, in exactly this format:
{{"driver_state": S, "distracted": true | false, "risk": U, "alert": "<one short sentence for the driver>"}}
S: {_opts(DRIVER_STATES)}
U: {_opts(LEVELS)}"""

PROMPTS = {"road": ROAD_PROMPT, "cabin": CABIN_PROMPT}


def build_messages(task: str, image, answer: str | None = None) -> list[dict]:
    """Chat messages in the Hugging Face multimodal chat-template format."""
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPTS[task]}],
        }
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages
