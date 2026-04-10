from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Sequence

import httpx

from myrl.utils.state_store import StateSnapshot

JUDGE_METRIC_KEYS = (
    "em",
    "f1",
    "process_reward_sum",
    "process_reward_mean",
    "judge_score_last",
    "judge_delta_mean",
    "state_commit_count",
    "judge_failure_count",
    "workspace_missing_count",
)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)

JUDGE_SYSTEM_PROMPT = (
    "You are a strict reward judge for HotpotQA intermediate state snapshots. "
    "Score how close the current state is to supporting the correct final answer. "
    "Return JSON only with keys `score` and `reason`. "
    "`score` must be a float between 0.0 and 1.0. "
    "Reward grounded evidence and concise task progress. "
    "Do not reward chain-of-thought or unsupported guesses."
)


class JudgeError(RuntimeError):
    """Base class for judge client failures."""


class JudgeProtocolError(JudgeError):
    """Raised when the judge response is malformed."""


@dataclass(frozen=True)
class JudgeResult:
    score: float
    reason: str


def _coerce_json_object(raw_text: str) -> dict[str, Any]:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if "\n" in stripped:
            stripped = stripped.split("\n", 1)[1]
        if stripped.endswith("```"):
            stripped = stripped[:-3]
        stripped = stripped.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = _JSON_BLOCK_RE.search(stripped)
        if not match:
            raise
        return json.loads(match.group(0))


def parse_judge_result(raw_text: str) -> JudgeResult:
    try:
        payload = _coerce_json_object(raw_text)
    except Exception as exc:
        raise JudgeProtocolError(f"Judge did not return valid JSON: {raw_text}") from exc

    if not isinstance(payload, dict):
        raise JudgeProtocolError(f"Judge response must be a JSON object: {payload!r}")

    score = payload.get("score")
    reason = payload.get("reason", "")
    if not isinstance(score, (float, int)):
        raise JudgeProtocolError(f"Judge score must be numeric: {payload!r}")
    score = float(score)
    if not 0.0 <= score <= 1.0:
        raise JudgeProtocolError(f"Judge score must be within [0, 1]: {payload!r}")
    if not isinstance(reason, str):
        reason = str(reason)
    return JudgeResult(score=score, reason=reason)


def build_judge_messages(
    snapshot: StateSnapshot,
    ground_truth: str | list[str],
) -> list[dict[str, str]]:
    gold_answer = ground_truth if isinstance(ground_truth, list) else [ground_truth]
    snapshot_json = json.dumps(snapshot.model_dump(), ensure_ascii=True, indent=2)
    user_content = (
        "Question:\n"
        f"{snapshot.question}\n\n"
        "Gold answer(s):\n"
        f"{json.dumps(gold_answer, ensure_ascii=True)}\n\n"
        "Current state snapshot:\n"
        f"{snapshot_json}\n\n"
        "Scoring rubric:\n"
        "- 0.0 means the state is empty, irrelevant, or misleading.\n"
        "- 0.5 means the state contains some useful evidence but is still insufficient.\n"
        "- 1.0 means the state already contains enough grounded information to support the correct answer.\n"
        "Return JSON only."
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def compute_delta_scores(scores: Sequence[float]) -> list[float]:
    if len(scores) < 2:
        return []
    return [float(curr - prev) for prev, curr in zip(scores[:-1], scores[1:], strict=True)]


def find_commit_state_reward_positions(token_strings: Sequence[str]) -> list[int]:
    joined = "".join(token_strings)
    token_end_offsets: list[int] = []
    total = 0
    for token in token_strings:
        total += len(token)
        token_end_offsets.append(total)

    positions: list[int] = []
    for match in _TOOL_CALL_RE.finditer(joined):
        tool_call_body = match.group(1).strip()
        try:
            payload = json.loads(tool_call_body)
        except json.JSONDecodeError:
            continue
        if payload.get("name") != "commit_state":
            continue
        im_end_char = joined.find("<|im_end|>", match.end())
        target_char = im_end_char if im_end_char != -1 else match.end() - 1
        for token_idx, token_end in enumerate(token_end_offsets):
            if token_end > target_char:
                positions.append(token_idx)
                break
    return positions


def build_token_level_rewards(
    valid_response_length: int,
    commit_positions: Sequence[int],
    delta_scores: Sequence[float],
    main_reward: float,
    process_reward_weight: float,
    judge_terminal_correction: bool,
    final_judge_score: float | None,
) -> list[float]:
    rewards = [0.0] * valid_response_length
    if valid_response_length == 0:
        return rewards

    if len(commit_positions) != len(delta_scores):
        raise JudgeProtocolError(
            "Commit-state reward positions do not match delta scores: "
            f"{len(commit_positions)} vs {len(delta_scores)}"
        )

    for position, delta_score in zip(commit_positions, delta_scores, strict=True):
        if position >= valid_response_length - 1:
            raise JudgeProtocolError(
                f"Commit-state reward position {position} collides with final token boundary "
                f"for response length {valid_response_length}"
            )
        rewards[position] += process_reward_weight * float(delta_score)

    rewards[valid_response_length - 1] += float(main_reward)
    if judge_terminal_correction and final_judge_score is not None and delta_scores:
        rewards[valid_response_length - 1] -= process_reward_weight * float(final_judge_score)
    return rewards


class OpenAIStyleJudgeClient:
    def __init__(self, api_base: str | None, model: str, timeout: float, api_key: str | None = None):
        resolved_api_base = api_base or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        self.api_base = resolved_api_base.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.api_key = api_key or os.getenv("JUDGE_API_KEY") or os.getenv("OPENAI_API_KEY")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        self._client = httpx.Client(timeout=timeout, headers=headers, trust_env=False)

    def close(self) -> None:
        self._client.close()

    def score_snapshot(self, snapshot: StateSnapshot, ground_truth: str | list[str]) -> JudgeResult:
        response = self._client.post(
            f"{self.api_base}/chat/completions",
            json={
                "model": self.model,
                "temperature": 0.0,
                "messages": build_judge_messages(snapshot=snapshot, ground_truth=ground_truth),
            },
        )
        response.raise_for_status()
        payload = response.json()
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise JudgeProtocolError(f"Unexpected judge response payload: {payload!r}") from exc
        if not isinstance(content, str):
            raise JudgeProtocolError(f"Judge message content must be a string: {payload!r}")
        return parse_judge_result(content)

    def score_snapshots(
        self,
        snapshots: Sequence[StateSnapshot],
        ground_truth: str | list[str],
        max_concurrency: int,
    ) -> list[JudgeResult]:
        if not snapshots:
            return []
        worker_count = max(1, min(int(max_concurrency), len(snapshots)))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(self.score_snapshot, snapshot, ground_truth) for snapshot in snapshots]
            return [future.result() for future in futures]
