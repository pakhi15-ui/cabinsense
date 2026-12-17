"""Compare metrics.json files side by side as a Markdown table.

    python -m cabinsense.report base=results/base/metrics.json lora=results/lora/metrics.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROWS = {
    "road": [
        ("strict_json_rate", "Strict JSON"),
        ("schema_valid_rate", "Schema-valid"),
        ("hazard_f1", "Hazard F1 (type+position)"),
        ("hazard_type_f1", "Hazard F1 (type)"),
        ("hallucination_rate", "Hallucinated hazards ↓"),
        ("risk_accuracy", "Risk accuracy"),
        ("weather_accuracy", "Weather accuracy"),
        ("time_of_day_accuracy", "Time-of-day accuracy"),
    ],
    "cabin": [
        ("strict_json_rate", "Strict JSON"),
        ("schema_valid_rate", "Schema-valid"),
        ("state_accuracy", "Driver-state accuracy"),
        ("state_macro_f1", "Driver-state macro-F1"),
        ("distraction_f1", "Distraction F1"),
        ("risk_accuracy", "Risk accuracy"),
    ],
}


def table(named: dict[str, dict]) -> str:
    names = list(named)
    lines = []
    for task, rows in ROWS.items():
        if not any(task in m for m in named.values()):
            continue
        lines += [f"\n**{task.title()}**\n", "| Metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for key, label in rows:
            vals = [named[n].get(task, {}).get(key) for n in names]
            lines.append(f"| {label} | " + " | ".join("–" if v is None else f"{v:.3f}" for v in vals) + " |")
    return "\n".join(lines)


def main(argv=None) -> None:
    named = {}
    for arg in argv if argv is not None else sys.argv[1:]:
        name, path = arg.split("=", 1)
        named[name] = json.loads(Path(path).read_text())
    print(table(named))


if __name__ == "__main__":
    main()
