from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable

ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
ARTICLES_PATTERN = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)


def extract_answer_span(text: str | None) -> str:
    if text is None:
        return ""
    match = ANSWER_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def normalize_answer(text: str | None) -> str:
    if text is None:
        return ""
    text = extract_answer_span(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = ARTICLES_PATTERN.sub(" ", text)
    return " ".join(text.split())


def _to_ground_truths(ground_truth: str | Iterable[str]) -> list[str]:
    if isinstance(ground_truth, str):
        return [ground_truth]
    return [str(item) for item in ground_truth]


def exact_match_score(prediction: str | None, ground_truth: str | Iterable[str]) -> float:
    normalized_prediction = normalize_answer(prediction)
    return float(any(normalized_prediction == normalize_answer(answer) for answer in _to_ground_truths(ground_truth)))


def f1_score(prediction: str | None, ground_truth: str | Iterable[str]) -> float:
    normalized_prediction = normalize_answer(prediction)
    prediction_tokens = normalized_prediction.split()
    if not prediction_tokens:
        return 0.0

    best_score = 0.0
    for answer in _to_ground_truths(ground_truth):
        answer_tokens = normalize_answer(answer).split()
        if not answer_tokens:
            continue
        common = Counter(prediction_tokens) & Counter(answer_tokens)
        overlap = sum(common.values())
        if overlap == 0:
            continue
        precision = overlap / len(prediction_tokens)
        recall = overlap / len(answer_tokens)
        best_score = max(best_score, (2 * precision * recall) / (precision + recall))
    return float(best_score)


def compute_hotpot_metrics(prediction: str | None, ground_truth: str | Iterable[str]) -> dict[str, float | str]:
    extracted_prediction = extract_answer_span(prediction or "")
    return {
        "prediction": extracted_prediction,
        "normalized_prediction": normalize_answer(extracted_prediction),
        "em": exact_match_score(extracted_prediction, ground_truth),
        "f1": f1_score(extracted_prediction, ground_truth),
    }

