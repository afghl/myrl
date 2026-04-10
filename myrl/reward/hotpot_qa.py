from __future__ import annotations

from typing import Any

from myrl.utils.answer_metrics import compute_hotpot_metrics

HOTPOT_DATA_SOURCE = "searchR1_hotpotqa"


def score_response(solution_str: str, ground_truth: str | list[str]) -> dict[str, float | str]:
    metrics = compute_hotpot_metrics(solution_str, ground_truth)
    metrics["score"] = metrics["em"]
    return metrics


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | list[str],
    extra_info: dict[str, Any] | None = None,
    sandbox_fusion_url: str | None = None,
    concurrent_semaphore: Any | None = None,
    memory_limit_mb: int | None = None,
    eval: bool = False,
    score_source: str = "em",
) -> float:
    del extra_info, sandbox_fusion_url, concurrent_semaphore, memory_limit_mb, eval
    if data_source != HOTPOT_DATA_SOURCE:
        raise NotImplementedError(f"Unsupported data_source for myrl reward: {data_source}")

    metrics = score_response(solution_str=solution_str, ground_truth=ground_truth)
    if score_source == "f1":
        return float(metrics["f1"])
    return float(metrics["em"])

