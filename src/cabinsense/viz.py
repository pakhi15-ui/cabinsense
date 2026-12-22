"""Rendering model outputs for humans: an annotated frame and an alert card.

Pure Pillow + HTML strings, so it is testable without a GPU or a web server.
The model predicts zones (left / center / right), not boxes, so the road
overlay tints the zone a hazard is in rather than drawing a bounding box.
"""

from __future__ import annotations

import html

from PIL import Image, ImageDraw, ImageFont

RISK_COLORS = {"low": "#15803d", "medium": "#b45309", "high": "#b91c1c"}
INVALID_COLOR = "#475569"
_RGB = {k: tuple(int(v[i : i + 2], 16) for i in (1, 3, 5)) for k, v in {**RISK_COLORS, "invalid": INVALID_COLOR}.items()}
_RANK = {"low": 0, "medium": 1, "high": 2}
_ZONES = ("left", "center", "right")


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no scalable default font
        return ImageFont.load_default()


def _label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill, font, right: bool = False) -> None:
    """Text on a rounded chip; with ``right=True``, ``xy`` is the chip's top-right corner."""
    x, y = xy
    if right:
        l, _, r, _ = draw.textbbox((0, 0), text, font=font)
        x -= r - l
    l, t, r, b = draw.textbbox((x, y), text, font=font)
    pad = max(3, (b - t) // 4)
    draw.rounded_rectangle((l - pad, t - pad, r + pad, b + pad), radius=pad, fill=fill)
    draw.text((x, y), text, font=font, fill=(255, 255, 255))


def annotate(image: Image.Image, task: str, result: dict | None) -> Image.Image:
    """Return a copy of ``image`` with the model's findings drawn on it."""
    img = image.convert("RGB").copy()
    w, h = img.size
    font = _font(max(14, h // 20))
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if result is None:
        draw.rectangle((0, h - h // 8, w, h), fill=_RGB["invalid"] + (220,))
        img = Image.alpha_composite(img.convert("RGBA"), overlay)
        _label(ImageDraw.Draw(img), (w // 40, h - h // 10), "Model output was not valid JSON", _RGB["invalid"], font)
        return img.convert("RGB")

    if task == "road":
        by_zone: dict[str, list[dict]] = {z: [] for z in _ZONES}
        for hz in result["hazards"]:
            by_zone[hz["position"]].append(hz)
        for i, zone in enumerate(_ZONES):
            x0, x1 = i * w // 3, (i + 1) * w // 3
            if by_zone[zone]:
                worst = max(by_zone[zone], key=lambda hz: _RANK[hz["urgency"]])["urgency"]
                draw.rectangle((x0, 0, x1, h), fill=_RGB[worst] + (70,))
                draw.rectangle((x0, 0, x1, h), outline=_RGB[worst] + (255,), width=max(2, w // 300))
        for i in (1, 2):  # zone dividers
            draw.line((i * w // 3, 0, i * w // 3, h), fill=(255, 255, 255, 90), width=1)
        img = Image.alpha_composite(img.convert("RGBA"), overlay)
        d = ImageDraw.Draw(img)
        line_h = int(font.size * 1.6) if hasattr(font, "size") else 18
        for i, zone in enumerate(_ZONES):
            for j, hz in enumerate(by_zone[zone]):
                y = h - (len(by_zone[zone]) - j) * line_h - h // 30
                _label(d, (i * w // 3 + w // 60, y), f"{hz['type'].replace('_', ' ')} · {hz['urgency']}", _RGB[hz["urgency"]], font)
        # Top-left stack (the top-right corner is where image viewers put their buttons).
        scene = result["scene"]
        _label(d, (w // 60, h // 30), f"RISK {result['risk'].upper()}", _RGB[result["risk"]], font)
        _label(d, (w // 60, h // 30 + line_h), f"{scene['weather']} · {scene['time_of_day'].replace('_', '/')}", (15, 23, 42), font)
        return img.convert("RGB")

    # cabin
    color = _RGB[result["risk"]]
    draw.rectangle((0, h - h // 7, w, h), fill=color + (215,))
    if result["distracted"]:
        draw.rectangle((0, 0, w - 1, h - 1), outline=color + (255,), width=max(4, w // 120))
    img = Image.alpha_composite(img.convert("RGBA"), overlay)
    state = result["driver_state"].replace("_", " ")
    status = "DISTRACTED" if result["distracted"] else "ATTENTIVE"
    _label(ImageDraw.Draw(img), (w // 40, h - h // 9), f"{status} · {state} · risk {result['risk']}", color, font)
    return img.convert("RGB")


def alert_card(task: str, result: dict | None, seconds: float | None = None, title: str = "CabinSense") -> str:
    """HTML card with the driver-facing alert, colored by risk."""
    if result is None:
        color, badge, alert, details = INVALID_COLOR, "INVALID", "The model did not return valid JSON.", ""
    else:
        color, badge, alert = RISK_COLORS[result["risk"]], f"RISK {result['risk'].upper()}", result["alert"]
        if task == "road":
            n = len(result["hazards"])
            details = f"{n} hazard{'s' if n != 1 else ''} · {result['scene']['weather']} · {result['scene']['time_of_day'].replace('_', '/')}"
        else:
            details = ("Distracted" if result["distracted"] else "Attentive") + " · " + result["driver_state"].replace("_", " ")
    timing = f" · {seconds:.1f} s" if seconds is not None else ""
    return f"""
<div style="border-left:6px solid {color};border-radius:10px;padding:14px 16px;background:rgba(127,127,127,0.08)">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px">
    <span style="font-weight:600;opacity:0.8">{html.escape(title)}</span>
    <span style="background:{color};color:#fff;font-weight:700;font-size:0.8em;padding:3px 10px;border-radius:999px;letter-spacing:0.04em">{badge}</span>
  </div>
  <div style="font-size:1.25em;font-weight:600;line-height:1.35">{html.escape(alert)}</div>
  <div style="opacity:0.7;font-size:0.9em;margin-top:6px">{html.escape(details)}{timing}</div>
</div>"""
