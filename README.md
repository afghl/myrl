# myrl

`myrl` 是一个面向 HotpotQA 的多轮 search-tool RL baseline。它沿用 `tips` 的实验组织方式，但只保留首版必须的骨架：

- `examples/data_preprocess/`：HotpotQA 预处理与长度过滤
- `examples/config/`：GRPO + SGLang + native search tool 配置
- `examples/release/`：训练和 retriever 启动脚本
- `myrl/retriever/`：本地 FAISS HTTP retriever
- `myrl/tools/`：给 `verl` rollout 使用的 `search` tool
- `myrl/reward/`：HotpotQA reward / metric 逻辑
- `myrl/eval/`：离线 EM / F1 评测
- `myrl/trainer/`：训练入口包装器

## Install

基础依赖：

```bash
uv sync
```

训练依赖：

```bash
uv sync --extra train
```

`train` extra 仅面向 Linux 训练环境；当前仓库的数据预处理、索引构建、retriever 和离线评测可在 macOS 上使用，但 `verl + sglang` 训练链路默认按 Linux/CUDA 准备。

构建检索索引与启动 retriever：

```bash
uv sync --extra retriever
```

训练 + retriever 全量环境：

```bash
uv sync --extra train --extra retriever
```

## Data Pipeline

1. 预处理 HotpotQA，并导出 RL parquet 与 paragraph corpus：

```bash
uv run python examples/data_preprocess/preprocess_hotpotqa.py \
  --output-dir ./data/hotpotqa_raw \
  --max-examples-per-split 500
```

如果要训练文件系统状态快照 + judge 过程奖励版本，需要重新生成一份带 `commit_state` prompt/tool 契约的数据：

```bash
uv run python examples/data_preprocess/preprocess_hotpotqa.py \
  --output-dir ./data/hotpotqa_judge_raw \
  --tool-mode filesystem_judge \
  --max-examples-per-split 500
```

2. 按 tokenizer 长度过滤：

```bash
uv run python examples/data_preprocess/filter_hotpotqa.py \
  --input-dir ./data/hotpotqa_raw \
  --output-dir ./data/hotpotqa_filtered \
  --tokenizer-name Qwen/Qwen2.5-3B-Instruct \
  --max-tokens 4096
```

3. 构建检索索引：

```bash
uv run --extra retriever python -m myrl.retriever.build_index \
  --corpus-path ./data/hotpotqa_raw/corpus.jsonl \
  --output-dir ./data/hotpotqa_index
```

## Retriever

```bash
INDEX_PATH=./data/hotpotqa_index/index.faiss \
CORPUS_PATH=./data/hotpotqa_index/documents.jsonl \
bash examples/release/run_retriever.sh
```

默认 health endpoint 为 [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)。

## Train

Naive baseline:

```bash
TRAIN_DATA=./data/hotpotqa_filtered/train.parquet \
VAL_DATA=./data/hotpotqa_filtered/validation.parquet \
TOOL_CONFIG=./examples/config/tool_config/search_tool_config.yaml \
bash examples/release/run_hotpot_grpo.sh
```

Filesystem snapshot + judge shaping:

```bash
TRAIN_DATA=./data/hotpotqa_judge_filtered/train.parquet \
VAL_DATA=./data/hotpotqa_judge_filtered/validation.parquet \
STATE_ROOT=/tmp/myrl_state \
JUDGE_API_BASE=http://127.0.0.1:8001/v1 \
JUDGE_MODEL=Qwen/Qwen2.5-7B-Instruct \
bash examples/release/run_hotpot_grpo_judge.sh
```

训练入口会调用：

```bash
uv run --extra train python -m myrl.trainer.main_ppo
```

默认 reward 为 HotpotQA final-answer EM，tool 路径为 `myrl.tools.search_tool.SearchTool`。
judge 路径会额外启用 `myrl.tools.commit_state_tool.CommitStateTool`，并在 `<state_root>/<data_source>/<qid>/<request_id>/` 下写入 `state.json` 和 `snapshots/*.json`。可选认证优先读取 `JUDGE_API_KEY`，其次读取 `OPENAI_API_KEY`。

## Offline Eval

```bash
uv run python -m myrl.eval.offline_eval \
  --input-path ./generated.parquet \
  --response-key responses
```

输出字段至少包含 `eval/em`、`eval/f1` 和样本数。

## API Smoke

如果当前机器不能跑 CUDA / `verl` 训练链路，可以先用 `.env` 里的 `OPENAI_API_KEY` 和 `OPENAI_BASE_URL` 跑一个 API-only 最小闭环：

```bash
uv run python -m myrl.eval.api_filesystem_judge_smoke
```

默认会用 `gpt-4o-mini` 完成一次 `search -> commit_state -> final answer -> judge scoring` smoke，并打印最终答案、EM/F1、judge scores 和 delta scores。

如果要在当前机器上直接验证真实本地检索闭环，可以让脚本自动自举一个 tiny CPU retriever：

```bash
uv run --extra retriever python -m myrl.eval.api_filesystem_judge_smoke \
  --retrieval-mode bootstrap_local
```

如果你已经有本地 retriever 服务，也可以直接指向它：

```bash
uv run python -m myrl.eval.api_filesystem_judge_smoke \
  --retrieval-mode http \
  --retrieval-service-url http://127.0.0.1:8000/retrieve
```
