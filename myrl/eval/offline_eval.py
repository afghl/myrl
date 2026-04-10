from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from myrl.reward.hotpot_qa import score_response


def _load_ground_truth(row: pd.Series, ground_truth_key: str | None) -> str | list[str]:
    if ground_truth_key and ground_truth_key in row:
        return row[ground_truth_key]
    reward_model = row.get("reward_model")
    if isinstance(reward_model, dict) and "ground_truth" in reward_model:
        return reward_model["ground_truth"]
    raise KeyError("Ground truth not found. Provide --ground-truth-key or include reward_model.ground_truth.")


def _score_value(response: Any, ground_truth: str | list[str]) -> tuple[float, float]:
    if isinstance(response, list):
        if not response:
            return 0.0, 0.0
        em_scores = []
        f1_scores = []
        for item in response:
            metrics = score_response(solution_str=str(item), ground_truth=ground_truth)
            em_scores.append(float(metrics["em"]))
            f1_scores.append(float(metrics["f1"]))
        return sum(em_scores) / len(em_scores), sum(f1_scores) / len(f1_scores)

    metrics = score_response(solution_str=str(response), ground_truth=ground_truth)
    return float(metrics["em"]), float(metrics["f1"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline EM/F1 evaluation for HotpotQA generations.")
    parser.add_argument("--input-path", required=True, help="Input parquet file with model generations.")
    parser.add_argument("--response-key", default="responses", help="Column containing response strings or response lists.")
    parser.add_argument("--ground-truth-key", default=None, help="Optional top-level ground truth column.")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of rows to score.")
    parser.add_argument("--output-json", default=None, help="Optional path for JSON summary.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataframe = pd.read_parquet(args.input_path)
    if args.limit is not None:
        dataframe = dataframe.head(args.limit)

    em_total = 0.0
    f1_total = 0.0
    for _, row in dataframe.iterrows():
        ground_truth = _load_ground_truth(row=row, ground_truth_key=args.ground_truth_key)
        em_score, f1 = _score_value(response=row[args.response_key], ground_truth=ground_truth)
        em_total += em_score
        f1_total += f1

    count = max(len(dataframe), 1)
    summary = {
        "count": len(dataframe),
        "eval/em": em_total / count,
        "eval/f1": f1_total / count,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

