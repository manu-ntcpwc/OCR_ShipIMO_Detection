from typing import Dict
from rapidfuzz.distance import Levenshtein


def normalize_text(text: str) -> str:
    if text is None:
        return ""
    return "".join(str(text).strip().upper().split())


def exact_match(pred: str, gt: str) -> int:
    return int(normalize_text(pred) == normalize_text(gt))

def char_edit_distance(pred: str, gt: str) -> int:
    p = normalize_text(pred)
    g = normalize_text(gt)
    return Levenshtein.distance(p, g)

def normalized_char_error_rate(pred: str, gt: str) -> float:
    p = normalize_text(pred)
    g = normalize_text(gt)
    if len(g) == 0:
        return 0.0 if len(p) == 0 else 1.0
    return Levenshtein.distance(p,g) / float(len(g))


def score_sample(pred: str, gt: str, runtime_ms: float) -> Dict[str, float]:
    return {
        "exact_match": exact_match(pred, gt),
        "edit_distance": char_edit_distance(pred, gt),
        "char_error_rate": normalized_char_error_rate(pred,gt),
        "runtime_ms": float(runtime_ms)
    }

