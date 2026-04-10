from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

DEFAULT_STATE_ROOT = "/tmp/myrl_state"
STATE_FILENAME = "state.json"
SNAPSHOT_DIRNAME = "snapshots"
SUMMARY_MAX_CHARS = 800
SOURCE_SNIPPET_MAX_CHARS = 400
MAX_EVIDENCE_ITEMS = 12
MAX_OPEN_QUESTIONS = 5


class StateStoreError(RuntimeError):
    """Base class for state store failures."""


class StateValidationError(StateStoreError):
    """Raised when commit_state payload or on-disk state is invalid."""


class WorkspaceMissingError(StateStoreError):
    """Raised when the reward manager cannot find the expected workspace."""


class EvidenceItem(BaseModel):
    fact: str
    source_query: str = ""
    source_title: str = ""
    source_snippet: str = ""


class StateSnapshot(BaseModel):
    question: str
    qid: str
    step_index: int = Field(ge=0)
    summary: str = ""
    candidate_answer: str = ""
    open_questions: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)


class CommitStatePayload(BaseModel):
    summary: str
    candidate_answer: str = ""
    open_questions: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)


def _truncate(text: str, max_chars: int) -> str:
    return text[:max_chars]


def _sanitize_path_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned or "unknown"


def get_state_root(configured_root: str | None = None) -> Path:
    root = configured_root or os.getenv("MYRL_STATE_ROOT") or DEFAULT_STATE_ROOT
    return Path(root).expanduser().resolve()


def build_workspace_path(
    state_root: str | Path | None,
    data_source: str,
    qid: str,
    request_id: str,
) -> Path:
    root = get_state_root(str(state_root) if state_root is not None else None)
    return root / _sanitize_path_component(data_source) / _sanitize_path_component(qid) / _sanitize_path_component(request_id)


def get_snapshot_path(workspace_path: str | Path, step_index: int) -> Path:
    return Path(workspace_path) / SNAPSHOT_DIRNAME / f"{step_index:03d}.json"


def get_state_file_path(workspace_path: str | Path) -> Path:
    return Path(workspace_path) / STATE_FILENAME


def normalize_commit_payload(parameters: dict[str, Any]) -> CommitStatePayload:
    normalized_parameters = dict(parameters)
    raw_open_questions = normalized_parameters.get("open_questions", [])
    if isinstance(raw_open_questions, str):
        normalized_parameters["open_questions"] = [raw_open_questions]

    raw_evidence = normalized_parameters.get("evidence", [])
    normalized_evidence: list[dict[str, Any] | str] = []
    if isinstance(raw_evidence, list):
        for item in raw_evidence:
            if isinstance(item, str):
                normalized_evidence.append({"fact": item})
            else:
                normalized_evidence.append(item)
        normalized_parameters["evidence"] = normalized_evidence

    try:
        payload = CommitStatePayload.model_validate(normalized_parameters)
    except ValidationError as exc:
        raise StateValidationError(f"Invalid commit_state payload: {exc}") from exc

    evidence = [
        EvidenceItem(
            fact=item.fact,
            source_query=item.source_query,
            source_title=item.source_title,
            source_snippet=_truncate(item.source_snippet, SOURCE_SNIPPET_MAX_CHARS),
        )
        for item in payload.evidence[:MAX_EVIDENCE_ITEMS]
    ]
    open_questions = payload.open_questions[:MAX_OPEN_QUESTIONS]

    return CommitStatePayload(
        summary=_truncate(payload.summary, SUMMARY_MAX_CHARS),
        candidate_answer=payload.candidate_answer,
        open_questions=open_questions,
        evidence=evidence,
    )


def _write_snapshot(workspace_path: Path, snapshot: StateSnapshot) -> None:
    snapshots_dir = workspace_path / SNAPSHOT_DIRNAME
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    snapshot_payload = snapshot.model_dump()
    get_state_file_path(workspace_path).write_text(
        json.dumps(snapshot_payload, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    get_snapshot_path(workspace_path, snapshot.step_index).write_text(
        json.dumps(snapshot_payload, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )


def initialize_workspace(
    state_root: str | Path | None,
    data_source: str,
    qid: str,
    request_id: str,
    question: str,
) -> Path:
    workspace_path = build_workspace_path(
        state_root=state_root,
        data_source=data_source,
        qid=qid,
        request_id=request_id,
    )
    if workspace_path.exists():
        shutil.rmtree(workspace_path)
    workspace_path.mkdir(parents=True, exist_ok=True)
    initial_state = StateSnapshot(
        question=question,
        qid=qid,
        step_index=0,
        summary="",
        candidate_answer="",
        open_questions=[],
        evidence=[],
    )
    _write_snapshot(workspace_path, initial_state)
    return workspace_path


def load_current_state(workspace_path: str | Path) -> StateSnapshot:
    state_file = get_state_file_path(workspace_path)
    if not state_file.exists():
        raise WorkspaceMissingError(f"State file not found: {state_file}")
    try:
        return StateSnapshot.model_validate_json(state_file.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise StateValidationError(f"Invalid state.json at {state_file}: {exc}") from exc


def commit_state_snapshot(workspace_path: str | Path, parameters: dict[str, Any]) -> StateSnapshot:
    current_state = load_current_state(workspace_path)
    payload = normalize_commit_payload(parameters)
    next_state = StateSnapshot(
        question=current_state.question,
        qid=current_state.qid,
        step_index=current_state.step_index + 1,
        summary=payload.summary,
        candidate_answer=payload.candidate_answer,
        open_questions=payload.open_questions,
        evidence=payload.evidence,
    )
    _write_snapshot(Path(workspace_path), next_state)
    return next_state


def load_snapshots(workspace_path: str | Path) -> list[StateSnapshot]:
    workspace = Path(workspace_path)
    if not workspace.exists():
        raise WorkspaceMissingError(f"Workspace not found: {workspace}")
    snapshots_dir = workspace / SNAPSHOT_DIRNAME
    if not snapshots_dir.exists():
        raise WorkspaceMissingError(f"Snapshots directory not found: {snapshots_dir}")

    snapshots: list[StateSnapshot] = []
    for snapshot_path in sorted(snapshots_dir.glob("*.json")):
        try:
            snapshots.append(StateSnapshot.model_validate_json(snapshot_path.read_text(encoding="utf-8")))
        except ValidationError as exc:
            raise StateValidationError(f"Invalid snapshot at {snapshot_path}: {exc}") from exc

    if not snapshots:
        raise WorkspaceMissingError(f"No snapshots found under {snapshots_dir}")
    return snapshots


def cleanup_workspace(workspace_path: str | Path) -> None:
    shutil.rmtree(Path(workspace_path), ignore_errors=True)
