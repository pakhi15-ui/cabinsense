"""Scoring model outputs against ground truth.

Input: a list of prediction rows ``{"task", "target", "output"}`` where
``output`` is the raw generated text. Invalid outputs are scored as wrong,
never skipped, so a model cannot look good by refusing to answer.
"""

from __future__ import annotations

from collections import Counter

from .parsing import extract_json, is_strict_json
from .schema import DRIVER_STATES, validate_output


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _multiset_tp(pred: list, gold: list) -> int:
    pc, gc = Counter(pred), Counter(gold)
    return sum(min(pc[k], gc[k]) for k in pc)


def score_road(rows: list[dict]) -> dict:
    n = len(rows)
    strict = valid = 0
    risk_ok = weather_ok = tod_ok = 0
    tp_tp = tp_t = n_pred = n_gold = 0  # (type,position) and type-only matches
    halluc = 0
    empty_ok = empty_total = 0
    for row in rows:
        gold = row["target"]
        gold_h = gold["hazards"]
        n_gold += len(gold_h)
        strict += is_strict_json(row["output"])
        parsed = validate_output("road", extract_json(row["output"]))
        pred = parsed.model_dump() if parsed else None
        if not gold_h:
            empty_total += 1
        if pred is None:
            continue
        valid += 1
        pred_h = pred["hazards"]
        n_pred += len(pred_h)
        risk_ok += pred["risk"] == gold["risk"]
        weather_ok += pred["scene"]["weather"] == gold["scene"]["weather"]
        tod_ok += pred["scene"]["time_of_day"] == gold["scene"]["time_of_day"]
        tp_tp += _multiset_tp([(h["type"], h["position"]) for h in pred_h], [(h["type"], h["position"]) for h in gold_h])
        tp_t += _multiset_tp([h["type"] for h in pred_h], [h["type"] for h in gold_h])
        gold_types = {h["type"] for h in gold_h}
        halluc += sum(h["type"] not in gold_types for h in pred_h)
        if not gold_h and not pred_h:
            empty_ok += 1
    p_tp, r_tp = _safe_div(tp_tp, n_pred), _safe_div(tp_tp, n_gold)
    p_t, r_t = _safe_div(tp_t, n_pred), _safe_div(tp_t, n_gold)
    return {
        "n": n,
        "strict_json_rate": _safe_div(strict, n),
        "schema_valid_rate": _safe_div(valid, n),
        "risk_accuracy": _safe_div(risk_ok, n),
        "weather_accuracy": _safe_div(weather_ok, n),
        "time_of_day_accuracy": _safe_div(tod_ok, n),
        "hazard_f1": _f1(p_tp, r_tp),
        "hazard_precision": p_tp,
        "hazard_recall": r_tp,
        "hazard_type_f1": _f1(p_t, r_t),
        "hallucination_rate": _safe_div(halluc, n_pred),
        "clear_road_accuracy": _safe_div(empty_ok, empty_total),
    }


def score_cabin(rows: list[dict]) -> dict:
    n = len(rows)
    strict = valid = correct = risk_ok = 0
    confusion: dict[str, Counter] = {s: Counter() for s in DRIVER_STATES}
    d_tp = d_fp = d_fn = 0
    for row in rows:
        gold = row["target"]
        strict += is_strict_json(row["output"])
        parsed = validate_output("cabin", extract_json(row["output"]))
        pred = parsed.model_dump() if parsed else None
        pred_state = pred["driver_state"] if pred else "<invalid>"
        confusion[gold["driver_state"]][pred_state] += 1
        if pred is None:
            d_fn += gold["distracted"]
            continue
        valid += 1
        correct += pred_state == gold["driver_state"]
        risk_ok += pred["risk"] == gold["risk"]
        d_tp += pred["distracted"] and gold["distracted"]
        d_fp += pred["distracted"] and not gold["distracted"]
        d_fn += (not pred["distracted"]) and gold["distracted"]

    per_class = {}
    for s in DRIVER_STATES:
        tp = confusion[s][s]
        fn = sum(confusion[s].values()) - tp
        fp = sum(confusion[g][s] for g in DRIVER_STATES if g != s)
        support = tp + fn
        if support:
            per_class[s] = _f1(_safe_div(tp, tp + fp), _safe_div(tp, support))
    d_p, d_r = _safe_div(d_tp, d_tp + d_fp), _safe_div(d_tp, d_tp + d_fn)
    return {
        "n": n,
        "strict_json_rate": _safe_div(strict, n),
        "schema_valid_rate": _safe_div(valid, n),
        "state_accuracy": _safe_div(correct, n),
        "state_macro_f1": _safe_div(sum(per_class.values()), len(per_class)),
        "risk_accuracy": _safe_div(risk_ok, n),
        "distraction_f1": _f1(d_p, d_r),
        "distraction_precision": d_p,
        "distraction_recall": d_r,
        "per_class_f1": per_class,
        "confusion": {g: dict(c) for g, c in confusion.items() if c},
    }


def score(rows: list[dict]) -> dict:
    out = {}
    for task, fn in (("road", score_road), ("cabin", score_cabin)):
        subset = [r for r in rows if r["task"] == task]
        if subset:
            out[task] = fn(subset)
    return out
