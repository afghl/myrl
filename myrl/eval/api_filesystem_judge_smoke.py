from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx

from myrl.reward.filesystem_judge_utils import OpenAIStyleJudgeClient, compute_delta_scores
from myrl.reward.hotpot_qa import score_response
from myrl.utils.env import load_repo_env
from myrl.utils.state_store import (
    cleanup_workspace,
    commit_state_snapshot,
    get_state_root,
    initialize_workspace,
    load_snapshots,
)

TOOL_CALL_PATTERN = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)

DEFAULT_QUESTION = "Who wrote Hamlet?"
DEFAULT_GROUND_TRUTH = "William Shakespeare"
DEFAULT_SEARCH_RESULT = (
    "Search results for: who wrote Hamlet\n"
    "[1] Hamlet (play): Hamlet is a tragedy written by William Shakespeare sometime between 1599 and 1601.\n"
    "[2] William Shakespeare: William Shakespeare was an English playwright and poet, widely regarded as the greatest writer in the English language."
)
DEMO_RETRIEVER_DOCS = [
    {
        "doc_id": "hamlet-play",
        "title": "Hamlet",
        "text": "Hamlet is a tragedy written by William Shakespeare sometime between 1599 and 1601.",
    },
    {
        "doc_id": "macbeth-play",
        "title": "Macbeth",
        "text": "Macbeth is a tragedy by William Shakespeare about a Scottish general.",
    },
    {
        "doc_id": "marlowe",
        "title": "Christopher Marlowe",
        "text": "Christopher Marlowe was an English playwright and poet of the Elizabethan era.",
    },
    {
        "doc_id": "shakespeare",
        "title": "William Shakespeare",
        "text": "William Shakespeare was an English playwright and poet, and the author of Hamlet, Macbeth, and Othello.",
    },
]


class OpenAIStyleChatClient:
    def __init__(self, api_base: str | None, model: str, timeout: float, api_key: str | None = None):
        resolved_api_base = api_base or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
        headers = {"Content-Type": "application/json"}
        if resolved_api_key:
            headers["Authorization"] = f"Bearer {resolved_api_key}"
        self._client = httpx.Client(
            base_url=resolved_api_base.rstrip("/"),
            timeout=timeout,
            headers=headers,
            trust_env=False,
        )
        self.model = model

    def close(self) -> None:
        self._client.close()

    def complete(self, messages: list[dict[str, str]], max_tokens: int = 400) -> str:
        response = self._client.post(
            "/chat/completions",
            json={
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "messages": messages,
            },
        )
        response.raise_for_status()
        payload = response.json()
        return str(payload["choices"][0]["message"]["content"])


class ManagedRetriever:
    def __init__(self, process: subprocess.Popen[str] | None, assets_dir: str | None, url: str):
        self.process = process
        self.assets_dir = assets_dir
        self.url = url

    def close(self, keep_assets: bool = False) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            with suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=10)
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=10)
        if self.assets_dir is not None and not keep_assets:
            cleanup_workspace(self.assets_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an API-only filesystem judge smoke test.")
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--ground-truth", default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--agent-model", default="gpt-4o-mini")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--state-root", default=None)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--keep-workspace", action="store_true")
    parser.add_argument(
        "--retrieval-mode",
        choices=["mock", "http", "bootstrap_local"],
        default="mock",
        help="Choose between fixed mock results, an existing HTTP retriever, or an auto-bootstrapped local retriever.",
    )
    parser.add_argument("--retrieval-service-url", default="http://127.0.0.1:8000/retrieve")
    parser.add_argument("--retriever-model", default="intfloat/e5-small-v2")
    parser.add_argument("--retriever-topk", type=int, default=3)
    parser.add_argument("--retriever-host", default="127.0.0.1")
    parser.add_argument("--retriever-port", type=int, default=18000)
    parser.add_argument("--keep-retriever-assets", action="store_true")
    return parser.parse_args()


def _extract_json_tool_call(content: str) -> dict[str, Any]:
    match = TOOL_CALL_PATTERN.search(content)
    if not match:
        raise ValueError(f"No <tool_call> found in model output:\n{content}")
    raw_payload = match.group(1).strip()
    start = raw_payload.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found inside <tool_call>:\n{content}")
    depth = 0
    end = None
    for index, char in enumerate(raw_payload[start:], start=start):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                end = index + 1
                break
    if end is None:
        raise ValueError(f"Unbalanced JSON object inside <tool_call>:\n{content}")
    return json.loads(raw_payload[start:end])


def _extract_answer(content: str) -> str:
    match = ANSWER_PATTERN.search(content)
    if not match:
        raise ValueError(f"No <answer>...</answer> found in model output:\n{content}")
    return match.group(1).strip()


def _format_retrieval_results(query_list: list[str], results: list[list[dict[str, Any]]]) -> str:
    sections: list[str] = []
    for query, documents in zip(query_list, results, strict=False):
        lines = [f"Search results for: {query}"]
        if not documents:
            lines.append("No relevant passages found.")
        for rank, document in enumerate(documents, start=1):
            title = str(document.get("title", "")).strip()
            text = " ".join(str(document.get("text", "")).split())
            score = document.get("score")
            prefix = f"[{rank}] {title}" if title else f"[{rank}]"
            if score is not None:
                prefix += f" (score={float(score):.4f})"
            lines.append(f"{prefix}: {text}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _retrieve_via_http(retrieval_service_url: str, query_list: list[str], topk: int, timeout: float) -> str:
    response = httpx.post(
        retrieval_service_url,
        json={"query_list": query_list, "topk": topk},
        timeout=timeout,
        trust_env=False,
    )
    response.raise_for_status()
    payload = response.json()
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("Retriever response must contain a list-valued `results` field.")
    return _format_retrieval_results(query_list=query_list, results=results)


def _bootstrap_demo_retriever_assets(assets_dir: Path, model_name: str) -> tuple[Path, Path]:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    corpus_path = assets_dir / "documents.jsonl"
    with corpus_path.open("w", encoding="utf-8") as handle:
        for document in DEMO_RETRIEVER_DOCS:
            handle.write(json.dumps(document, ensure_ascii=False) + "\n")

    model = SentenceTransformer(model_name)
    passages = [f"passage: {doc['title']}\n{doc['text']}" for doc in DEMO_RETRIEVER_DOCS]
    embeddings = model.encode(
        passages,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    index_path = assets_dir / "index.faiss"
    faiss.write_index(index, str(index_path))
    manifest_path = assets_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "document_count": len(DEMO_RETRIEVER_DOCS),
                "embedding_dim": int(embeddings.shape[1]),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return index_path, corpus_path


def _start_bootstrap_local_retriever(args: argparse.Namespace) -> ManagedRetriever:
    assets_dir = Path(tempfile.mkdtemp(prefix="myrl_demo_retriever_"))
    index_path, corpus_path = _bootstrap_demo_retriever_assets(assets_dir=assets_dir, model_name=args.retriever_model)
    cmd = [
        sys.executable,
        "-m",
        "myrl.retriever.server",
        "--index-path",
        str(index_path),
        "--corpus-path",
        str(corpus_path),
        "--model-name",
        args.retriever_model,
        "--topk",
        str(args.retriever_topk),
        "--host",
        args.retriever_host,
        "--port",
        str(args.retriever_port),
    ]
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    health_url = f"http://{args.retriever_host}:{args.retriever_port}/health"
    deadline = time.time() + 60
    last_error: Exception | None = None
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Local retriever exited early with code {process.returncode}")
        try:
            response = httpx.get(health_url, timeout=5.0, trust_env=False)
            if response.status_code == 200 and response.json().get("status") == "ok":
                return ManagedRetriever(
                    process=process,
                    assets_dir=str(assets_dir),
                    url=f"http://{args.retriever_host}:{args.retriever_port}/retrieve",
                )
        except Exception as exc:
            last_error = exc
        time.sleep(1.0)
    process.terminate()
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=5)
    raise RuntimeError(f"Timed out waiting for local retriever health check: {last_error}")


def _build_search_turn_messages(question: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a search-augmented QA agent. "
                "Return exactly one tool call wrapped in <tool_call>...</tool_call>. "
                "Use JSON with keys `name` and `arguments`. "
                "For this turn, you must call the `search` tool and nothing else."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                "Return exactly one search tool call in this format:\n"
                "<tool_call>{\"name\":\"search\",\"arguments\":{\"query_list\":[\"...\"]}}</tool_call>"
            ),
        },
    ]


def _build_commit_turn_messages(question: str, search_result: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a search-augmented QA agent. "
                "Return exactly one `commit_state` tool call wrapped in <tool_call>...</tool_call>. "
                "The JSON must have keys `name` and `arguments`. "
                "Inside arguments include `summary`, `candidate_answer`, `open_questions`, and `evidence`. "
                "Persist only concise grounded facts, not hidden reasoning."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Search result:\n<tool_response>\n{search_result}\n</tool_response>\n\n"
                "Now commit the key state. Return only one commit_state tool call."
            ),
        },
    ]


def _build_answer_turn_messages(question: str, search_result: str, commit_ack: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a search-augmented QA agent. "
                "Provide the final answer only, wrapped in <answer>...</answer>."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Search result:\n<tool_response>\n{search_result}\n</tool_response>\n\n"
                f"State tool acknowledgement:\n<tool_response>\n{commit_ack}\n</tool_response>\n\n"
                "Now give the final short answer in <answer>...</answer>."
            ),
        },
    ]


def main() -> None:
    args = parse_args()
    load_repo_env()

    state_root = get_state_root(args.state_root)
    request_id = str(uuid.uuid4())
    qid = f"api-smoke-{request_id[:8]}"
    workspace = initialize_workspace(
        state_root=state_root,
        data_source="searchR1_hotpotqa",
        qid=qid,
        request_id=request_id,
        question=args.question,
    )

    chat_client = OpenAIStyleChatClient(
        api_base=args.api_base,
        model=args.agent_model,
        timeout=args.timeout,
    )
    judge_client = OpenAIStyleJudgeClient(
        api_base=args.api_base,
        model=args.judge_model,
        timeout=args.timeout,
    )
    managed_retriever: ManagedRetriever | None = None

    try:
        search_turn = chat_client.complete(_build_search_turn_messages(args.question))
        search_tool_call = _extract_json_tool_call(search_turn)
        if search_tool_call.get("name") != "search":
            raise ValueError(f"Expected search tool call, got: {search_tool_call}")
        query_list = list(search_tool_call.get("arguments", {}).get("query_list", []))
        if not query_list:
            raise ValueError(f"Search tool call did not include a query_list: {search_tool_call}")

        if args.retrieval_mode == "mock":
            search_result_text = DEFAULT_SEARCH_RESULT
        else:
            if args.retrieval_mode == "bootstrap_local":
                managed_retriever = _start_bootstrap_local_retriever(args)
                retrieval_service_url = managed_retriever.url
            else:
                retrieval_service_url = args.retrieval_service_url
            search_result_text = _retrieve_via_http(
                retrieval_service_url=retrieval_service_url,
                query_list=query_list,
                topk=args.retriever_topk,
                timeout=args.timeout,
            )

        commit_turn = chat_client.complete(_build_commit_turn_messages(args.question, search_result_text))
        commit_tool_call = _extract_json_tool_call(commit_turn)
        if commit_tool_call.get("name") != "commit_state":
            raise ValueError(f"Expected commit_state tool call, got: {commit_tool_call}")
        snapshot = commit_state_snapshot(workspace, commit_tool_call.get("arguments", {}))

        commit_ack = (
            f"Saved state snapshot step={snapshot.step_index} "
            f"with {len(snapshot.evidence)} evidence items and {len(snapshot.open_questions)} open questions."
        )
        answer_turn = chat_client.complete(
            _build_answer_turn_messages(args.question, search_result_text, commit_ack),
            max_tokens=100,
        )
        final_answer = _extract_answer(answer_turn)

        snapshots = load_snapshots(workspace)
        judge_results = judge_client.score_snapshots(
            snapshots=snapshots,
            ground_truth=args.ground_truth,
            max_concurrency=1,
        )
        judge_scores = [result.score for result in judge_results]
        delta_scores = compute_delta_scores(judge_scores)
        answer_metrics = score_response(solution_str=f"<answer>{final_answer}</answer>", ground_truth=args.ground_truth)

        summary = {
            "question": args.question,
            "ground_truth": args.ground_truth,
            "agent_model": args.agent_model,
            "judge_model": args.judge_model,
            "workspace": str(workspace),
            "search_tool_call": search_tool_call,
            "retrieval_mode": args.retrieval_mode,
            "search_result_preview": search_result_text[:300],
            "commit_state_step": snapshot.step_index,
            "final_answer": final_answer,
            "answer_em": answer_metrics["em"],
            "answer_f1": answer_metrics["f1"],
            "judge_scores": judge_scores,
            "judge_delta_scores": delta_scores,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        chat_client.close()
        judge_client.close()
        if managed_retriever is not None:
            managed_retriever.close(keep_assets=args.keep_retriever_assets)
        if not args.keep_workspace:
            cleanup_workspace(workspace)


if __name__ == "__main__":
    main()
