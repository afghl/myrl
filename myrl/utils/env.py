from __future__ import annotations

import os
from pathlib import Path


def load_env_file(env_path: str | Path, override: bool = False) -> dict[str, str]:
    path = Path(env_path)
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = value
        loaded[key] = value
    return loaded


def load_repo_env(repo_root: str | Path | None = None, override: bool = False) -> dict[str, str]:
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]
    env_path = Path(repo_root) / ".env"
    return load_env_file(env_path=env_path, override=override)
