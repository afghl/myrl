from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

DATA_SOURCE = "searchR1_hotpotqa"
DEFAULT_SYSTEM_CONTENT = "You are a careful multi-hop question answering assistant."
BASELINE_USER_CONTENT_PREFIX = (
    "Answer the HotpotQA question. Think inside <think> and </think>. "
    "If you need outside evidence, call the search tool with <tool_call>{\"query_list\": [\"...\"]}</tool_call>. "
    "The tool will reply inside <tool_response> and </tool_response>. "
    "You may search multiple times. When you are ready, output the final short answer inside "
    "<answer> and </answer>. Question: "
)
FILESYSTEM_JUDGE_USER_CONTENT_PREFIX = (
    "Answer the HotpotQA question. Think inside <think> and </think>. "
    "If you need outside evidence, call tools with JSON inside <tool_call> and </tool_call>. "
    "Use search as <tool_call>{\"name\":\"search\",\"arguments\":{\"query_list\":[\"...\"]}}</tool_call>. "
    "After every search, before searching again or answering, call "
    "<tool_call>{\"name\":\"commit_state\",\"arguments\":{\"summary\":\"...\",\"candidate_answer\":\"...\","
    "\"open_questions\":[\"...\"],\"evidence\":[{\"fact\":\"...\",\"source_query\":\"...\","
    "\"source_title\":\"...\",\"source_snippet\":\"...\"}]}}</tool_call>. "
    "Persist only concise factual state. Do not store hidden reasoning or chain-of-thought. "
    "The tool will reply inside <tool_response> and </tool_response>. "
    "You may search multiple times. When you are ready, output the final short answer inside "
    "<answer> and </answer>. Question: "
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess HotpotQA into a multi-turn RL parquet format.")
    parser.add_argument("--output-dir", required=True, help="Directory where train/validation parquet files are written.")
    parser.add_argument("--dataset-name", default="hotpot_qa", help="HF dataset name.")
    parser.add_argument("--dataset-config", default="distractor", help="HF dataset config.")
    parser.add_argument("--splits", nargs="+", default=["train", "validation"], help="Dataset splits to export.")
    parser.add_argument(
        "--max-examples-per-split",
        type=int,
        default=None,
        help="Optional split-local cap for a faster smoke dataset.",
    )
    parser.add_argument(
        "--tool-mode",
        choices=["baseline", "filesystem_judge"],
        default="baseline",
        help="Choose the prompt and tool contract to emit into the parquet.",
    )
    return parser.parse_args()


def _build_prompt(question: str, tool_mode: str) -> list[dict[str, str]]:
    if tool_mode == "filesystem_judge":
        user_prefix = FILESYSTEM_JUDGE_USER_CONTENT_PREFIX
    else:
        user_prefix = BASELINE_USER_CONTENT_PREFIX
    return [
        {"role": "system", "content": DEFAULT_SYSTEM_CONTENT},
        {"role": "user", "content": user_prefix + question},
    ]


def _hash_document(title: str, text: str) -> str:
    digest = hashlib.sha1(f"{title}\n{text}".encode("utf-8")).hexdigest()
    return digest[:16]


def _iter_context_documents(example: dict) -> list[dict]:
    context = example["context"]
    titles = context["title"]
    sentences = context["sentences"]
    documents = []
    for title, sentence_group in zip(titles, sentences, strict=False):
        text = " ".join(sentence_group).strip()
        if not text:
            continue
        documents.append(
            {
                "doc_id": _hash_document(title=title, text=text),
                "title": title,
                "text": text,
                "dataset": "hotpot_qa",
            }
        )
    return documents


def _build_record(example: dict, split: str, index: int, tool_mode: str) -> dict:
    question = example["question"]
    answer = example["answer"]
    qid = example["id"]
    reward_model = {"ground_truth": answer}
    prompt = _build_prompt(question=question, tool_mode=tool_mode)
    shared_create_kwargs = {
        "qid": qid,
        "question": question,
        "ground_truth": answer,
        "data_source": DATA_SOURCE,
    }
    tools_kwargs: dict[str, dict] = {
        "search": {
            "create_kwargs": shared_create_kwargs,
        }
    }
    if tool_mode == "filesystem_judge":
        tools_kwargs["commit_state"] = {"create_kwargs": shared_create_kwargs}
    extra_info = {
        "index": index,
        "qid": qid,
        "question": question,
        "split": split,
        "tool_mode": tool_mode,
        "need_tools_kwargs": True,
        "tools_kwargs": tools_kwargs,
    }
    metadata = {
        "answer": answer,
        "type": example["type"],
        "level": example["level"],
        "supporting_facts": example["supporting_facts"],
        "context_titles": example["context"]["title"],
    }
    return {
        "data_source": DATA_SOURCE,
        "prompt": prompt,
        "reward_model": reward_model,
        "extra_info": extra_info,
        "metadata": metadata,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_records: dict[str, dict] = {}

    for split in args.splits:
        dataset = load_dataset(args.dataset_name, args.dataset_config, split=split)
        if args.max_examples_per_split is not None:
            dataset = dataset.select(range(min(args.max_examples_per_split, len(dataset))))

        records = []
        for index, example in enumerate(tqdm(dataset, desc=f"preprocess-{split}")):
            records.append(_build_record(example=example, split=split, index=index, tool_mode=args.tool_mode))
            for document in _iter_context_documents(example):
                corpus_records.setdefault(document["doc_id"], document)

        pd.DataFrame(records).to_parquet(output_dir / f"{split}.parquet", index=False)

    with (output_dir / "corpus.jsonl").open("w", encoding="utf-8") as handle:
        for document in corpus_records.values():
            handle.write(json.dumps(document, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
