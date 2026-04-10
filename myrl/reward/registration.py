from __future__ import annotations

# Import custom reward managers so verl's registry sees them before trainer startup.
from myrl.reward.filesystem_judge import FilesystemJudgeRewardManager

__all__ = ["FilesystemJudgeRewardManager"]
