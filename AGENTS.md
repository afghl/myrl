# Instructions for Coding Agents

## Project Summary

`myrl` is a lightweight research repo for HotpotQA multi-turn RL with search-tool use.

The repository is intentionally smaller than `tips`:

- Keep only the HotpotQA baseline path.
- Reuse `verl` as an external training dependency instead of vendoring the full trainer stack.
- Treat `/Users/juncjychen/Work/rl-on-agent/tips` as reference material only.
- Do not add runtime imports that depend on the sibling `tips` directory.

Current scope:

- HotpotQA only
- GRPO training only
- Native search tool only
- Naive final-answer reward only
- Local FAISS HTTP retriever

Out of scope for this repo unless explicitly requested:

- PPO variants beyond the current baseline
- `info_reward_llm`, execution reward, or MCP tools
- Megatron, multimodal, or multi-dataset support

## Repository Layout

- `myrl/`
  Core Python package.
- `myrl/retriever/`
  FAISS index build and HTTP retriever server.
- `myrl/tools/`
  Native `search` tool used by multi-turn rollout.
- `myrl/reward/`
  HotpotQA answer scoring logic.
- `myrl/eval/`
  Offline EM/F1 evaluation.
- `myrl/trainer/`
  Thin wrapper around `verl.trainer.main_ppo`.
- `examples/data_preprocess/`
  HotpotQA preprocessing and filtering scripts.
- `examples/config/`
  Hydra config and tool config.
- `examples/release/`
  Entry scripts for retriever and GRPO training.

## Environment Rules

- Use `uv` for dependency management and command execution.
- Prefer `uv run python ...` for Python commands.
- Keep edits ASCII unless the file already uses non-ASCII for a clear reason.
- The repo supports local preprocessing, indexing, retriever serving, and offline eval on macOS.
- The full training path is Linux-only today because the `verl` training dependency stack is not portable to the current macOS arm64 environment.

Training-specific rule:

- Do not remove the Linux guard in `examples/release/run_hotpot_grpo.sh` unless the dependency stack is genuinely made cross-platform and verified.

## Default Models and Data

- Default policy/reference model: `Qwen/Qwen2.5-3B-Instruct`
- Default retriever encoder: `intfloat/e5-base-v2`
- Default dataset: Hugging Face `hotpot_qa` with config `distractor`
- Default data source tag written into parquet: `searchR1_hotpotqa`

If you change any default model or dataset assumption, update:

- `README.md`
- release scripts under `examples/release/`
- config files under `examples/config/`

## Data Contract

Processed parquet is expected to include these columns:

- `data_source`
- `prompt`
- `reward_model`
- `extra_info`
- `metadata`

Minimum required nested fields:

- `reward_model.ground_truth`
- `extra_info.tools_kwargs.search.create_kwargs.question`
- `extra_info.tools_kwargs.search.create_kwargs.ground_truth`
- `extra_info.tools_kwargs.search.create_kwargs.data_source`
- `extra_info.tools_kwargs.search.create_kwargs.qid`

Keep this shape stable unless the training/eval stack is updated in the same change.

## Tool and Retriever Contract

The tool config should stay compatible with the current YAML shape:

- `tools[].class_name`
- `tools[].config.retrieval_service_url`
- `tools[].config.num_workers`
- `tools[].config.rate_limit`
- `tools[].config.timeout`
- `tools[].config.topk`
- `tools[].tool_schema.function.name = search`

The retriever HTTP API is intentionally simple:

- `GET /health`
- `POST /retrieve` with `{"query_list": [...], "topk": N}`

Do not change the response format casually. The search tool depends on it.

## Development Workflow

Install base dependencies:

```bash
uv sync
```

Install retriever dependencies:

```bash
uv sync --extra retriever
```

Install training dependencies on Linux:

```bash
uv sync --extra train
```

Useful commands:

```bash
uv run python examples/data_preprocess/preprocess_hotpotqa.py --help
uv run python examples/data_preprocess/filter_hotpotqa.py --help
uv run --extra retriever python -m myrl.retriever.build_index --help
uv run --extra retriever python -m myrl.retriever.server --help
uv run python -m myrl.eval.offline_eval --help
```

Training entrypoint:

```bash
bash examples/release/run_hotpot_grpo.sh
```

Retriever entrypoint:

```bash
bash examples/release/run_retriever.sh
```

## Verification Expectations

For most changes, run the smallest relevant checks instead of waiting for full training:

- `python3 -m compileall myrl examples/data_preprocess`
- reward smoke checks for correct / wrong / empty answers
- a mock parquet schema check when touching preprocessing
- retriever smoke test when touching retrieval code
- `uv run python -m myrl.eval.offline_eval --help` when touching eval CLI

If you change retriever behavior, verify both:

- `GET /health`
- `POST /retrieve`

If you change preprocessing or reward shape, make sure offline eval still works with generated parquet files.

## Change Guidelines

- Keep the repo independent from `tips` at runtime.
- Prefer thin, explicit wrappers over copying large chunks of `tips`.
- Preserve current public script names unless the user asks for a breaking rename.
- Document any new env vars in `README.md`.
- Do not widen scope toward generic framework work unless explicitly requested.

## Notes for Future Extensions

There are deliberate extension points for future work:

- richer reward functions in `myrl/reward/`
- new retrieval backends behind the same HTTP contract
- additional experiment configs under `examples/config/`

If implementing a future shaped reward, keep the naive EM path intact as a baseline for regression comparison.
