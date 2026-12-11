"""测试用的评测资格：一个假的游戏目录（只有主程序集，假宿主握手时报它的哈希）、定数试跑到 600 步留下的资格检查点，
和在它上面资格生成发布的通过记录。进程是真的，宿主是假宿主（tests/fake_host.py），都在 CPU 上。

常规评测和正式训练的训练段要过准入：起它们的测试都带上 Qualified.arguments() 和 Qualified.environment()。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from fake_host import make_fake_host
from neowmind.retention import ARCHIVE_VARIABLE, BACKUP_VARIABLE, DRIVE_RECEIPT_VARIABLE, LOCKSTEP_VARIABLE, WORKING_DISKS_VARIABLE

# 本机设的几处留存的地方：测试起的训练程序不碰它们，要用的测试自己给临时目录。
STORAGE_VARIABLES = (ARCHIVE_VARIABLE, BACKUP_VARIABLE, LOCKSTEP_VARIABLE, WORKING_DISKS_VARIABLE, DRIVE_RECEIPT_VARIABLE)

REPO_ROOT = Path(__file__).resolve().parents[1]
HOSTS = 4
GROUP = 4
INTERVAL = 600
# 假宿主的帧是 8 条实体记录、4 个候选动作：环境钥匙里帧的上限照它给。
FAKE_LIMITS = ("--entity-limit", "8", "--candidate-limit", "4")
PROCESS = ("--hosts", str(HOSTS), "--group-size", str(GROUP), "--device", "cpu", "--no-fp16", "--min-free-gb", "0", *FAKE_LIMITS)


def fake_game(directory: Path, content: bytes = b"fake main assembly") -> Path:
    """只有主程序集的假游戏目录：主控和假宿主都从它读主程序集的哈希。"""
    game = directory / "game"
    (game / "data_sts2_windows_x86_64").mkdir(parents=True)
    (game / "data_sts2_windows_x86_64" / "sts2.dll").write_bytes(content)
    return game


@dataclass(frozen=True)
class Qualified:
    game: Path
    host: Path
    checkpoint: Path  # 资格检查点：定数试跑 600 步的评测检查点
    records: Path  # 通过记录的目录，里面只有这把钥匙的一条

    def qualification(self, records: Path | None = None) -> list[str]:
        return ["--qualification-records", str(records or self.records), "--qualification-checkpoint", str(self.checkpoint)]

    def arguments(self, records: Path | None = None) -> list[str]:
        """训练和评测命令要加的：资格的两项，和假宿主的帧上限。"""
        return [*self.qualification(records), *FAKE_LIMITS]

    def environment(self, game: Path | None = None, **behaviour: object) -> dict[str, str]:
        """起训练程序的环境变量：游戏目录指向假的那一个，不碰本机设的存档、备份和对拍记录的目录。"""
        kept = {key: value for key, value in os.environ.items() if key not in STORAGE_VARIABLES}
        return {**kept, "NEOWMIND_GAME_DIR": str(game or self.game), "NEOWMIND_FAKE_HOST": json.dumps(behaviour)}

    def qualify(self, records: Path, work: Path, *extra: str, game: Path | None = None, **behaviour: object) -> subprocess.CompletedProcess:
        """在资格检查点上做一次资格生成，通过记录发布到 records。"""
        return subprocess.run(
            [sys.executable, "-m", "neowmind.qualify", "--host", str(self.host), *PROCESS, *self.qualification(records), "--work", str(work), *extra],
            cwd=REPO_ROOT,
            env=self.environment(game, **behaviour),
            timeout=600,
            capture_output=True,
            text=True,
        )


def build(directory: Path) -> Qualified:
    """定数试跑从零到 600 步，留下资格检查点；在它上面做资格生成，发布通过记录。"""
    host = make_fake_host(directory)
    qualified = Qualified(fake_game(directory), host, directory / "fixing" / "checkpoints" / "checkpoint-000001-evaluation.pt", directory / "records")
    fixing = subprocess.run(
        [
            sys.executable, "-m", "neowmind.train", "--host", str(host), *PROCESS,
            "--out", str(directory / "fixing"), "--stream", "qualification-stream", "--target-steps", str(INTERVAL), "--run-kind", "fixing",
            "--no-compile", "--network", "128x4", "--batch-decisions", "256", "--common-length", "10", "--evaluation-interval-steps", str(INTERVAL),
        ],  # fmt: skip
        cwd=REPO_ROOT,
        env=qualified.environment(),
        timeout=600,
        capture_output=True,
        text=True,
    )
    assert fixing.returncode == 0, fixing.stderr
    done = qualified.qualify(qualified.records, directory / "work")
    assert done.returncode == 0, done.stderr
    return qualified
