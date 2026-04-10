from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from myrl.utils.state_store import (
    StateStoreError,
    build_workspace_path,
    commit_state_snapshot,
    get_state_root,
    initialize_workspace,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("MYRL_LOGGING_LEVEL", "INFO"))


@dataclass
class WorkspaceContext:
    data_source: str
    qid: str
    question: str


class CommitStateTool(BaseTool):
    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config=config, tool_schema=tool_schema)
        self.state_root = get_state_root(config.get("state_root"))
        self._instance_context: dict[str, WorkspaceContext] = {}

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        instance_id, tool_response = await super().create(instance_id=instance_id, **kwargs)
        qid = str(kwargs.get("qid", "")).strip()
        question = str(kwargs.get("question", "")).strip()
        data_source = str(kwargs.get("data_source", "")).strip()
        if not instance_id or not qid or not question or not data_source:
            raise ValueError("CommitStateTool.create requires instance_id, qid, question, and data_source.")

        initialize_workspace(
            state_root=self.state_root,
            data_source=data_source,
            qid=qid,
            request_id=instance_id,
            question=question,
        )
        self._instance_context[instance_id] = WorkspaceContext(
            data_source=data_source,
            qid=qid,
            question=question,
        )
        return instance_id, tool_response

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        del kwargs
        if instance_id not in self._instance_context:
            error_text = f"Unknown commit_state instance: {instance_id}"
            logger.error(error_text)
            return ToolResponse(text=error_text), 0.0, {"error": error_text}

        context = self._instance_context[instance_id]
        workspace_path = build_workspace_path(
            state_root=self.state_root,
            data_source=context.data_source,
            qid=context.qid,
            request_id=instance_id,
        )
        try:
            snapshot = commit_state_snapshot(workspace_path, parameters)
        except StateStoreError as exc:
            logger.error("commit_state failed for %s: %s", instance_id, exc)
            return ToolResponse(text=f"commit_state failed: {exc}"), 0.0, {"error": str(exc)}

        return (
            ToolResponse(
                text=(
                    f"Saved state snapshot step={snapshot.step_index} "
                    f"with {len(snapshot.evidence)} evidence items and "
                    f"{len(snapshot.open_questions)} open questions."
                )
            ),
            0.0,
            {"state_commit_count": snapshot.step_index},
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        del kwargs
        self._instance_context.pop(instance_id, None)
