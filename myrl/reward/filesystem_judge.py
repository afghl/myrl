from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch

from verl import DataProto
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager

from myrl.reward.filesystem_judge_utils import (
    JUDGE_METRIC_KEYS,
    JudgeError,
    JudgeProtocolError,
    OpenAIStyleJudgeClient,
    build_token_level_rewards,
    compute_delta_scores,
    find_commit_state_reward_positions,
)
from myrl.reward.hotpot_qa import compute_score as hotpot_compute_score
from myrl.reward.hotpot_qa import score_response
from myrl.utils.state_store import (
    WorkspaceMissingError,
    build_workspace_path,
    cleanup_workspace,
    get_state_root,
    load_snapshots,
)


@register("myrl_filesystem_judge")
class FilesystemJudgeRewardManager(AbstractRewardManager):
    def __init__(
        self,
        tokenizer: Any,
        num_examine: int,
        compute_score=None,
        eval: bool = False,
        reward_fn_key: str = "data_source",
        score_source: str = "em",
        state_root: str | None = None,
        process_reward_weight: float = 0.2,
        judge_api_base: str = "http://127.0.0.1:8001/v1",
        judge_model: str = "Qwen/Qwen2.5-7B-Instruct",
        judge_timeout: float = 30.0,
        judge_max_concurrency: int = 4,
        judge_terminal_correction: bool = True,
        judge_cleanup_workspace: bool = True,
        judge_keep_workspace_on_error: bool = True,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or hotpot_compute_score
        self.eval = eval
        self.reward_fn_key = reward_fn_key
        self.score_source = score_source
        self.state_root = get_state_root(state_root)
        self.process_reward_weight = float(process_reward_weight)
        self.judge_max_concurrency = max(1, int(judge_max_concurrency))
        self.judge_terminal_correction = bool(judge_terminal_correction)
        self.judge_cleanup_workspace = bool(judge_cleanup_workspace)
        self.judge_keep_workspace_on_error = bool(judge_keep_workspace_on_error)
        self.judge_client = OpenAIStyleJudgeClient(
            api_base=judge_api_base,
            model=judge_model,
            timeout=float(judge_timeout),
        )

    def __del__(self) -> None:
        try:
            self.judge_client.close()
        except Exception:
            pass

    def _decode_response(self, token_ids: torch.Tensor) -> tuple[str, list[str]]:
        response_text = self.tokenizer.decode(
            token_ids.tolist(),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        token_strings = [
            self.tokenizer.decode(
                [int(token_id)],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            for token_id in token_ids.tolist()
        ]
        return response_text, token_strings

    def _build_main_reward(
        self,
        data_source: str,
        response_str: str,
        ground_truth: str | list[str],
        extra_info: dict[str, Any],
    ) -> tuple[float, dict[str, float]]:
        metrics = score_response(solution_str=response_str, ground_truth=ground_truth)
        score = self.compute_score(
            data_source=data_source,
            solution_str=response_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
            eval=self.eval,
            score_source=self.score_source,
        )
        if isinstance(score, dict):
            main_reward = float(score["score"])
        else:
            main_reward = float(score)
        metrics["score"] = main_reward
        return main_reward, metrics

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            response_ids = data_item.batch["responses"]
            valid_response_length = int(data_item.batch["attention_mask"][prompt_length:].sum().item())
            valid_response_ids = response_ids[:valid_response_length]

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = str(data_item.non_tensor_batch[self.reward_fn_key])
            extra_info = dict(data_item.non_tensor_batch.get("extra_info", {}))
            request_id = str(data_item.non_tensor_batch.get("request_id", ""))
            qid = str(extra_info.get("qid", ""))

            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            main_reward, main_metrics = self._build_main_reward(
                data_source=data_source,
                response_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )

            metric_values: dict[str, float] = {
                "em": float(main_metrics.get("em", 0.0)),
                "f1": float(main_metrics.get("f1", 0.0)),
                "process_reward_sum": 0.0,
                "process_reward_mean": 0.0,
                "judge_score_last": 0.0,
                "judge_delta_mean": 0.0,
                "state_commit_count": 0.0,
                "judge_failure_count": 0.0,
                "workspace_missing_count": 0.0,
            }

            if valid_response_length > 0:
                reward_tensor[i, valid_response_length - 1] += main_reward

            if valid_response_length == 0 or not request_id or not qid:
                for key in JUDGE_METRIC_KEYS:
                    reward_extra_info[key].append(metric_values[key])
                continue

            _, token_strings = self._decode_response(valid_response_ids)
            commit_positions = find_commit_state_reward_positions(token_strings)
            workspace_path = build_workspace_path(
                state_root=self.state_root,
                data_source=data_source,
                qid=qid,
                request_id=request_id,
            )

            try:
                snapshots = load_snapshots(workspace_path)
                commit_count = max(0, len(snapshots) - 1)
                metric_values["state_commit_count"] = float(commit_count)

                if commit_count == 0:
                    for key in JUDGE_METRIC_KEYS:
                        reward_extra_info[key].append(metric_values[key])
                    if self.judge_cleanup_workspace:
                        cleanup_workspace(workspace_path)
                    continue

                judge_results = self.judge_client.score_snapshots(
                    snapshots=snapshots,
                    ground_truth=ground_truth,
                    max_concurrency=self.judge_max_concurrency,
                )
                judge_scores = [result.score for result in judge_results]
                delta_scores = compute_delta_scores(judge_scores)
                token_rewards = build_token_level_rewards(
                    valid_response_length=valid_response_length,
                    commit_positions=commit_positions,
                    delta_scores=delta_scores,
                    main_reward=main_reward,
                    process_reward_weight=self.process_reward_weight,
                    judge_terminal_correction=self.judge_terminal_correction,
                    final_judge_score=judge_scores[-1],
                )

                reward_tensor[i, :valid_response_length] = torch.tensor(
                    token_rewards,
                    dtype=torch.float32,
                    device=reward_tensor.device,
                )
                metric_values["process_reward_sum"] = float(sum(token_rewards[:-1]))
                metric_values["process_reward_mean"] = (
                    metric_values["process_reward_sum"] / len(delta_scores) if delta_scores else 0.0
                )
                metric_values["judge_score_last"] = float(judge_scores[-1])
                metric_values["judge_delta_mean"] = (
                    float(sum(delta_scores) / len(delta_scores)) if delta_scores else 0.0
                )

                if self.judge_cleanup_workspace:
                    cleanup_workspace(workspace_path)
            except WorkspaceMissingError:
                metric_values["judge_failure_count"] = 1.0
                metric_values["workspace_missing_count"] = 1.0
            except (JudgeError, JudgeProtocolError, ValueError) as exc:
                print(f"[myrl_filesystem_judge] sample {i} failed: {exc}")
                metric_values["judge_failure_count"] = 1.0
                if not self.judge_keep_workspace_on_error:
                    cleanup_workspace(workspace_path)

            for key in JUDGE_METRIC_KEYS:
                reward_extra_info[key].append(metric_values[key])

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        return reward_tensor
