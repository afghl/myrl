from __future__ import annotations

import logging
import os
import threading
from contextlib import ExitStack
from enum import Enum
from typing import Any, Callable, Optional, TypeVar

import httpx
import ray

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("MYRL_LOGGING_LEVEL", "INFO"))

T = TypeVar("T")


def _request_retrieval(
    retrieval_service_url: str,
    query_list: list[str],
    topk: int,
    timeout: float,
) -> list[list[dict[str, Any]]]:
    response = httpx.post(
        retrieval_service_url,
        json={"query_list": query_list, "topk": topk},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("Retriever response must contain a list-valued `results` field.")
    return results


def _format_results(query_list: list[str], results: list[list[dict[str, Any]]]) -> str:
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


class PoolMode(Enum):
    THREAD = "thread"


@ray.remote(concurrency_groups={"acquire": 1, "release": 16})
class TokenBucketWorker:
    def __init__(self, rate_limit: int):
        self._semaphore = threading.Semaphore(rate_limit)

    @ray.method(concurrency_group="acquire")
    def acquire(self):
        self._semaphore.acquire()

    @ray.method(concurrency_group="release")
    def release(self):
        self._semaphore.release()


class SearchExecutionWorker:
    def __init__(self, enable_global_rate_limit: bool = True, rate_limit: int = 16):
        self.rate_limit_worker = None
        if enable_global_rate_limit:
            self.rate_limit_worker = TokenBucketWorker.options(name="myrl-search-rate-limiter", get_if_exists=True).remote(
                rate_limit
            )

    def execute(self, fn: Callable[..., T], *fn_args, **fn_kwargs) -> T:
        if self.rate_limit_worker is None:
            return fn(*fn_args, **fn_kwargs)
        with ExitStack() as stack:
            stack.callback(self.rate_limit_worker.release.remote)
            ray.get(self.rate_limit_worker.acquire.remote())
            return fn(*fn_args, **fn_kwargs)


def init_search_execution_pool(
    num_workers: int,
    enable_global_rate_limit: bool = True,
    rate_limit: int = 16,
    mode: PoolMode = PoolMode.THREAD,
):
    if mode is not PoolMode.THREAD:
        raise NotImplementedError(f"Unsupported pool mode: {mode}")
    return (
        ray.remote(SearchExecutionWorker)
        .options(max_concurrency=num_workers)
        .remote(enable_global_rate_limit=enable_global_rate_limit, rate_limit=rate_limit)
    )


class SearchTool(BaseTool):
    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config=config, tool_schema=tool_schema)
        self.num_workers = int(config.get("num_workers", 16))
        self.rate_limit = int(config.get("rate_limit", 16))
        self.timeout = float(config.get("timeout", 30))
        self.topk = int(config.get("topk", 3))
        self.enable_global_rate_limit = bool(config.get("enable_global_rate_limit", True))
        self.retrieval_service_url = str(config.get("retrieval_service_url", "")).strip()
        if not self.retrieval_service_url:
            raise ValueError("SearchTool requires `retrieval_service_url`.")
        self.execution_pool = init_search_execution_pool(
            num_workers=self.num_workers,
            enable_global_rate_limit=self.enable_global_rate_limit,
            rate_limit=self.rate_limit,
        )

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        return await super().create(instance_id=instance_id, **kwargs)

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        del instance_id, kwargs
        query_list = parameters.get("query_list", [])
        if isinstance(query_list, str):
            query_list = [query_list]
        if not isinstance(query_list, list) or not query_list or not all(isinstance(item, str) for item in query_list):
            error_text = "Expected non-empty `query_list: list[str]`."
            logger.error(error_text)
            return ToolResponse(text=error_text), 0.0, {"error": error_text}

        try:
            results = ray.get(
                self.execution_pool.execute.remote(
                    _request_retrieval,
                    self.retrieval_service_url,
                    query_list,
                    self.topk,
                    self.timeout,
                )
            )
            return (
                ToolResponse(text=_format_results(query_list, results)),
                0.0,
                {
                    "query_count": len(query_list),
                    "result_count": sum(len(item) for item in results),
                },
            )
        except Exception as exc:
            logger.exception("SearchTool execution failed")
            return ToolResponse(text=f"Search failed: {exc}"), 0.0, {"error": str(exc)}

