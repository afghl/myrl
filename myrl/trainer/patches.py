from __future__ import annotations

from typing import Any

import numpy as np

from myrl.reward.filesystem_judge_utils import JUDGE_METRIC_KEYS


def install_verl_patches() -> None:
    import myrl.reward.registration  # noqa: F401
    import verl.trainer.ppo.metric_utils as metric_utils_mod
    import verl.trainer.ppo.reward as reward_mod
    from verl.workers.reward_manager import get_reward_manager_cls

    if getattr(reward_mod, "_myrl_reward_patch_installed", False):
        return

    original_load_reward_manager = reward_mod.load_reward_manager
    original_compute_data_metrics = metric_utils_mod.compute_data_metrics

    def patched_load_reward_manager(
        config,
        tokenizer: Any,
        num_examine: int,
        eval_mode: bool = False,
        **reward_kwargs: Any,
    ):
        reward_manager_name = config.reward_model.get("reward_manager", "naive")
        if reward_manager_name != "myrl_filesystem_judge":
            return original_load_reward_manager(
                config,
                tokenizer,
                num_examine,
                eval_mode=eval_mode,
                **reward_kwargs,
            )

        effective_reward_kwargs = dict(config.reward_model.get("reward_kwargs", {}))
        effective_reward_kwargs.update(reward_kwargs)

        reward_manager_cls = get_reward_manager_cls(reward_manager_name)
        compute_score = reward_mod.get_custom_reward_fn(config)
        return reward_manager_cls(
            tokenizer=tokenizer,
            num_examine=num_examine,
            compute_score=compute_score,
            reward_fn_key=config.data.reward_fn_key,
            eval=eval_mode,
            score_source=effective_reward_kwargs.get("score_source", "em"),
            **effective_reward_kwargs,
        )

    def patched_compute_data_metrics(batch, use_critic: bool = True):
        metrics = original_compute_data_metrics(batch=batch, use_critic=use_critic)
        for key in JUDGE_METRIC_KEYS:
            if key not in batch.non_tensor_batch:
                continue
            values = np.asarray(batch.non_tensor_batch[key], dtype=np.float32)
            if values.size == 0:
                continue
            metrics[f"reward/{key}"] = float(values.mean())
        return metrics

    reward_mod.load_reward_manager = patched_load_reward_manager
    reward_mod._myrl_reward_patch_installed = True
    metric_utils_mod.compute_data_metrics = patched_compute_data_metrics
