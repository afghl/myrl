from __future__ import annotations

import os
from pathlib import Path

from myrl.trainer.patches import install_verl_patches


def _prepare_environment() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    os.environ.setdefault("MYRL_REPO_ROOT", str(repo_root))


def main():
    _prepare_environment()
    install_verl_patches()
    from verl.trainer.main_ppo import main as verl_main

    return verl_main()


if __name__ == "__main__":
    main()
