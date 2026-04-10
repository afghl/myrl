#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REWARD_FUNCTION_PATH="${PROJECT_DIR}/myrl/reward/hotpot_qa.py"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "run_hotpot_grpo_judge.sh is only supported on Linux training hosts."
  exit 1
fi

NUM_GPUS="${NUM_GPUS:-1}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
CONFIG_PATH="${CONFIG_PATH:-${PROJECT_DIR}/examples/config}"
CONFIG_NAME="${CONFIG_NAME:-hotpot_multiturn_grpo_judge}"
TOOL_CONFIG="${TOOL_CONFIG:-${PROJECT_DIR}/examples/config/tool_config/filesystem_judge_tool_config.yaml}"

TRAIN_DATA="${TRAIN_DATA:-}"
VAL_DATA="${VAL_DATA:-}"
if [[ -z "${TRAIN_DATA}" || -z "${VAL_DATA}" ]]; then
  echo "Please set TRAIN_DATA and VAL_DATA. These parquet files should be generated with --tool-mode filesystem_judge."
  exit 1
fi

WANDB_PROJECT="${WANDB_PROJECT:-myrl_hotpotqa_rl}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_EXPERIMENT_NAME="${WANDB_EXPERIMENT_NAME:-hotpotqa-grpo-filesystem-judge}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
SAVE_FREQ="${SAVE_FREQ:-50}"
TEST_FREQ="${TEST_FREQ:-100}"
ROLLOUT_N="${ROLLOUT_N:-4}"
MAX_ASSISTANT_TURNS="${MAX_ASSISTANT_TURNS:-6}"
STATE_ROOT="${STATE_ROOT:-/tmp/myrl_state}"
JUDGE_API_BASE="${JUDGE_API_BASE:-http://127.0.0.1:8001/v1}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
JUDGE_TIMEOUT="${JUDGE_TIMEOUT:-30}"
JUDGE_MAX_CONCURRENCY="${JUDGE_MAX_CONCURRENCY:-4}"
PROCESS_REWARD_WEIGHT="${PROCESS_REWARD_WEIGHT:-0.2}"
JUDGE_TERMINAL_CORRECTION="${JUDGE_TERMINAL_CORRECTION:-true}"
JUDGE_CLEANUP_WORKSPACE="${JUDGE_CLEANUP_WORKSPACE:-true}"
JUDGE_KEEP_WORKSPACE_ON_ERROR="${JUDGE_KEEP_WORKSPACE_ON_ERROR:-true}"

export WANDB_PROJECT
export STATE_ROOT
if [[ -n "${WANDB_ENTITY}" ]]; then
  export WANDB_ENTITY
fi
export HYDRA_FULL_ERROR=1

mkdir -p "${PROJECT_DIR}/slurm"
mkdir -p "${PROJECT_DIR}/rollout_data/${WANDB_EXPERIMENT_NAME}"
mkdir -p "${STATE_ROOT}"

cd "${PROJECT_DIR}"

uv run --extra train ray stop -f || true
uv run --extra train ray start --head --num-gpus "${NUM_GPUS}" --include-dashboard=True --dashboard-port 8265
sleep 3

uv run --extra train python -m myrl.trainer.main_ppo \
  --config-path="${CONFIG_PATH}" \
  --config-name="${CONFIG_NAME}" \
  algorithm.adv_estimator=grpo \
  data.max_prompt_length=4096 \
  data.max_response_length=4096 \
  data.filter_overlong_prompts=true \
  data.truncation=error \
  data.return_raw_chat=true \
  actor_rollout_ref.model.path="${BASE_MODEL}" \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.ppo_mini_batch_size=128 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size=64 \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.actor.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  actor_rollout_ref.rollout.max_model_len=12000 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
  actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns="${MAX_ASSISTANT_TURNS}" \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.ref.fsdp_config.param_offload=true \
  critic.ppo_micro_batch_size_per_gpu=4 \
  critic.model.path="${BASE_MODEL}" \
  reward_model.reward_manager=myrl_filesystem_judge \
  reward_model.reward_kwargs.score_source=em \
  reward_model.reward_kwargs.state_root="${STATE_ROOT}" \
  reward_model.reward_kwargs.process_reward_weight="${PROCESS_REWARD_WEIGHT}" \
  reward_model.reward_kwargs.judge_api_base="${JUDGE_API_BASE}" \
  reward_model.reward_kwargs.judge_model="${JUDGE_MODEL}" \
  reward_model.reward_kwargs.judge_timeout="${JUDGE_TIMEOUT}" \
  reward_model.reward_kwargs.judge_max_concurrency="${JUDGE_MAX_CONCURRENCY}" \
  reward_model.reward_kwargs.judge_terminal_correction="${JUDGE_TERMINAL_CORRECTION}" \
  reward_model.reward_kwargs.judge_cleanup_workspace="${JUDGE_CLEANUP_WORKSPACE}" \
  reward_model.reward_kwargs.judge_keep_workspace_on_error="${JUDGE_KEEP_WORKSPACE_ON_ERROR}" \
  custom_reward_function.path="${REWARD_FUNCTION_PATH}" \
  custom_reward_function.name=compute_score \
  trainer.critic_warmup=0 \
  trainer.val_before_train=false \
  trainer.logger='["console","wandb"]' \
  trainer.project_name="${WANDB_PROJECT}" \
  trainer.experiment_name="${WANDB_EXPERIMENT_NAME}" \
  trainer.n_gpus_per_node="${NUM_GPUS}" \
  trainer.nnodes=1 \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.test_freq="${TEST_FREQ}" \
  trainer.rollout_data_dir="./rollout_data/${WANDB_EXPERIMENT_NAME}" \
  trainer.total_epochs="${TOTAL_EPOCHS}" \
  data.train_files="${TRAIN_DATA}" \
  data.val_files="${VAL_DATA}" \
  trainer.log_val_generations=20

uv run --extra train ray stop -f
