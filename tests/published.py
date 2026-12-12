"""测试用的"已公开的"检出：正式训练的每个训练段要过八条启动条件（neowmind/start_conditions.py），起它的测试在这样一份
检出里跑。

把训练程序的代码、种子文件、三份设计文档和一份公开的定数清单提交进一个临时的 git 仓库，本机记下的 origin/main 指向这个
提交。再在这个提交上备齐别的几样：在它上面"构建"的假宿主（旁边的 build-source.txt）、对拍重比和置换测试的通过记录、
当前环境钥匙的评测资格通过记录（把 Qualified 发布的那条改成这个提交的钥匙、重算摘要），以及另一块盘和备份目录的临时
目录。定数清单照测试里正式训练的配置写。这些都是受控的输入：真的对拍重比、置换测试和资格生成另有它们自己的验收。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from fake_host import make_fake_host
from neowmind.candidate import METHOD_CONTROL, CandidateSettings
from neowmind.learner import LearnerSettings
from neowmind.qualification import key_name, record_digest
from neowmind.retention import ARCHIVE_VARIABLE, BACKUP_VARIABLE
from neowmind.sampler import SamplerSettings, fixing_list, method_settings
from qualified import FAKE_LIMITS, GROUP, HOSTS, REPO_ROOT, STORAGE_VARIABLES, Qualified

# 检出里要有的：训练程序的代码和种子文件，三份设计文档，忽略规则（跑起来留下的 __pycache__ 不算没提交的改动）。路径照
# docs/training-design.md 的"正式训练的启动条件"写。
CHECKOUT_FILES = ("neowmind", "evaluation", ".gitignore", "docs/evaluation-protocol.md", "docs/training-design.md", "docs/experiment-design.md")
FIXING_LIST_FILE = "docs/fixing-list.json"
TRAINING_RATE = 5_000.0
# 固定档案四个文件的 SHA-256（docs/host-design.md 的"固定档案"）：对拍记录开局时的档案是它，清单的哈希才和宿主的一样。
FIXED_PROFILE = {
    "modded/profile.save": "9739ad8352e422cdd47c1bdd54cd0895cf37b5473bb0d7f9ba7f1aa0d5630829",
    "modded/profile1/saves/prefs.save": "7ed3034ad466f7925786a21fc365d43b9608a616e4a6022ab5eb9192e85b3f59",
    "modded/profile1/saves/progress.save": "31359b4b9084ec0107bbef11c4c57f01451a6c4bab2244022842e84241fc7d44",
    "settings.save": "d84625fa8cecfbfe6a4352c9dd23855238912e95e50456cb68a2ed4a00e1c295",
}
# 测试里正式训练的配置：每个训练段 4 台假宿主、每组 4 局、CPU、不开 fp16、不编译、一批 256 个网络决策、常用档 10。
FORMAL = (
    "--hosts", str(HOSTS), "--group-size", str(GROUP), "--device", "cpu", "--no-fp16", "--no-compile",
    "--network", "128x4", "--batch-decisions", "256", "--common-length", "10", "--min-free-gb", "0",
)  # fmt: skip


def published_fixing_list() -> dict:
    """照测试里正式训练的配置写的公开的定数清单。"""
    settings = SamplerSettings(
        stream="", segment=1, target_steps=0, hosts=HOSTS, network_size="128x4", common_length=10, group_size=GROUP, device="cpu", compiled=False, fp16=False
    )
    return {
        "fixing_list": {**fixing_list(settings), "network_size": settings.network_size, "entity_limit": 8, "candidate_limit": 4},
        "training_rate": TRAINING_RATE,
        "method_settings": {METHOD_CONTROL: method_settings(settings, LearnerSettings(batch_decisions=256), CandidateSettings())},
    }


def git(checkout: Path, *arguments: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(checkout), "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *arguments],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def commit(checkout: Path, *, push: bool) -> str:
    """把检出里的改动提交成一个新的 commit；push 为真时本机记下的 origin/main 也挪到它。返回它的 SHA。"""
    git(checkout, "add", "-A")
    git(checkout, "commit", "-q", "-m", "change")
    head = git(checkout, "rev-parse", "HEAD")
    if push:
        git(checkout, "update-ref", "refs/remotes/origin/main", head)
    return head


def make_checkout(directory: Path) -> Path:
    checkout = directory / "checkout"
    checkout.mkdir(parents=True)
    for relative in CHECKOUT_FILES:
        source, target = REPO_ROOT / relative, checkout / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copyfile(source, target)
    (checkout / FIXING_LIST_FILE).write_text(json.dumps(published_fixing_list(), indent=2) + "\n", encoding="utf-8")
    git(checkout, "init", "-q", "-b", "main")
    commit(checkout, push=True)
    return checkout


@dataclass(frozen=True)
class Published:
    checkout: Path
    commit: str
    host: Path  # 在这个 commit 上"构建"的假宿主
    game: Path
    checkpoint: Path  # 资格检查点
    records: Path  # 通过记录的目录：这个 commit 的钥匙的一条
    lockstep: Path  # 对拍重比的通过记录
    permutation: Path  # 置换测试的通过记录
    archive: Path
    backup: Path

    def arguments(self, records: Path | None = None) -> list[str]:
        """正式训练的命令要加的：资格的两项、对拍重比和置换测试的通过记录、假宿主的帧上限。"""
        return [
            "--qualification-records", str(records or self.records), "--qualification-checkpoint", str(self.checkpoint),
            "--lockstep-pass", str(self.lockstep), "--permutation-pass", str(self.permutation), *FAKE_LIMITS,
        ]  # fmt: skip

    def environment(self, **behaviour: object) -> dict[str, str]:
        """起训练程序的环境变量：游戏目录指向假的那一个，另一块盘和备份目录指向临时目录，不碰本机设的几处地方。"""
        kept = {key: value for key, value in os.environ.items() if key not in STORAGE_VARIABLES}
        return {
            **kept,
            "NEOWMIND_GAME_DIR": str(self.game),
            ARCHIVE_VARIABLE: str(self.archive),
            BACKUP_VARIABLE: str(self.backup),
            "NEOWMIND_FAKE_HOST": json.dumps(behaviour),
        }

    def command(self, out: Path, target: int, *extra: str, stream: str = "formal-stream", run_kind: str = "exploration") -> list[str]:
        return [
            sys.executable, "-m", "neowmind.train", "--host", str(self.host), "--out", str(out), "--stream", stream,
            "--target-steps", str(target), "--run-kind", run_kind, *FORMAL, *self.arguments(), *extra,
        ]  # fmt: skip

    def train(self, out: Path, target: int, *extra: str, environment: dict[str, str] | None = None, **options: str) -> subprocess.CompletedProcess:
        """在这份检出里跑一条训练命令到它收场。"""
        return subprocess.run(
            self.command(out, target, *extra, **options),
            cwd=self.checkout,
            env=environment or self.environment(),
            timeout=600,
            capture_output=True,
            text=True,
        )


def bind(qualified: Qualified, directory: Path, checkout: Path) -> Published:
    """在检出现在的 HEAD 上备齐启动条件要的别的几样（目录按 commit 分开）。"""
    head = git(checkout, "rev-parse", "HEAD")
    place = directory / head[:12]
    place.mkdir(parents=True)
    host = make_fake_host(place)
    (host.parent / "build-source.txt").write_text(f"commit {head}\ndirty false\n", encoding="utf-8")
    main = hashlib.sha256((qualified.game / "data_sts2_windows_x86_64" / "sts2.dll").read_bytes()).hexdigest()
    lockstep = place / "lockstep-pass.json"
    lockstep.write_text(
        json.dumps(
            {
                "check": "lockstep", "passed": True, "source_commit": head, "source_dirty": False, "comparer_commit": head, "comparer_dirty": False,
                "main_assembly_sha256": main, "game_version": "v0.111.1",
                "records": [{"role": role, "seed": f"SEED{index}", "profile_sha256": FIXED_PROFILE} for index, role in enumerate(("trial", "formal", "formal", "formal"))],
                "hard_floor": {"met": True, "conditions": []},
            }  # fmt: skip
        )
    )
    permutation = place / "permutation-pass.json"
    permutation.write_text(
        json.dumps({"check": "permutation", "passed": True, "source_commit": head, "source_dirty": False, "main_assembly_sha256": main, "decision_points": 100, "runs": []})
    )
    # 资格生成的那条通过记录改成这个 commit 的钥匙：别的各项（逐局的结果、第一组的分数、重走核对）照旧。
    key = json.loads(next(qualified.records.glob("*/*.json")).read_bytes())["key"]
    records = rekey(qualified.records, place / "records", {**key, "commit": head, "commit_dirty": False})
    return Published(checkout, head, host, qualified.game, qualified.checkpoint, records, lockstep, permutation, directory / "archive", directory / "backup")


def rekey(records: Path, destination: Path, key: dict) -> Path:
    """把 records 里那一条通过记录改成钥匙 key 的（别的各项照旧，重算摘要），放进 destination 下同一轮的子目录，返回
    destination。"""
    source = next(records.glob("*/*.json"))
    record = json.loads(source.read_bytes())
    record["key"] = key
    record["key_name"] = key_name(key)
    record["digest"] = record_digest(record)
    (destination / source.parent.name).mkdir(parents=True)
    (destination / source.parent.name / f"{record['key_name']}.json").write_text(json.dumps(record))
    return destination


def publish(qualified: Qualified, directory: Path) -> Published:
    return bind(qualified, directory, make_checkout(directory))
