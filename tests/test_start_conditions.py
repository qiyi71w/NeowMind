"""正式训练的启动条件：八条逐条造一个不满足的情形，每次都拒绝启动、说出是哪一条、什么都不写；受控的输入下全部满足时
放行，各条的核对结果记进训练段的记录和这一遍的说明；同样不满足的情形下试跑照常启动。

起正式训练的命令都在 tests/published.py 的"已公开的"检出里跑，进程是真的，宿主是假宿主。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from neowmind import retention, start_conditions
from neowmind.checkpoint import list_checkpoints, read_checkpoint, write_checkpoint
from neowmind.evaluation import RUN_EXPLORATION, RUN_FINAL
from neowmind.qualification import record_digest
from neowmind.retention import ARCHIVE_VARIABLE, BACKUP_VARIABLE, DRIVE_RECEIPT_VARIABLE, WORKING_DISKS_VARIABLE, DriveReceipt
from neowmind.start_conditions import session_target
from published import FORMAL, Published, bind, commit, git
from qualified import FAKE_LIMITS, Qualified

TARGET = 1_500


def on_the_runtime(published: Published, *, stream: str = "formal-stream", archive: Path | None = None, hours_ago: float = 0.0, receipt: bool = True) -> dict[str, str]:
    """像 Colab 运行时上那样起：不设备份目录，设服务器写的凭证（会话开了 hours_ago 小时，开满 23 小时换一台）。"""
    path = published.checkout.parent / "drive-check.json"
    if receipt:
        started = datetime.fromtimestamp(time.time() - hours_ago * 3600, timezone.utc).isoformat(timespec="seconds")
        path.write_text(json.dumps({"stream": stream, "archive": str(archive or published.archive), "drive": "drive:NeowMind/runs/formal-stream", "session_started": started, "session_hours": 23.0}))
    environment = {**published.environment(), DRIVE_RECEIPT_VARIABLE: str(path)}
    del environment[BACKUP_VARIABLE]
    return environment


def unmet(stderr: str) -> set[int]:
    """拒绝启动时报出的不满足的那几条。"""
    return {int(number) for number in re.findall(r"^第 (\d) 条（", stderr, re.MULTILINE)}


def rewrite(path: Path, change: Callable[[dict], None]) -> None:
    record = json.loads(path.read_text())
    change(record)
    path.write_text(json.dumps(record))


# ---- 每条造一个不满足的情形 ----
# 各情形改 published（或者在新的 commit 上重新备齐别的几样），给出要用的 Published、多加的参数和环境变量。

Case = Callable[[Published, Qualified], tuple[Published, list[str], dict[str, str]]]


def uncommitted(published: Published, qualified: Qualified):
    (published.checkout / "notes.txt").write_text("还没提交")
    return published, [], published.environment()


def untracked_hidden_by_git_config(published: Published, qualified: Qualified):
    # git 设成不列没跟踪的文件时，没跟踪的文件照样算没提交的改动。
    git(published.checkout, "config", "status.showUntrackedFiles", "no")
    (published.checkout / "notes.txt").write_text("还没提交")
    return published, [], published.environment()


def not_pushed(published: Published, qualified: Qualified):
    # 新的 commit 只加了一个文件，没推送；设计文档和定数清单还是已推送的那一版。在新的 commit 上重新备齐别的几样。
    (published.checkout / "notes.txt").write_text("没推送")
    commit(published.checkout, push=False)
    moved = bind(qualified, published.checkout.parent, published.checkout)
    return moved, [], moved.environment()


def host_built_elsewhere(published: Published, qualified: Qualified):
    (published.host.parent / "build-source.txt").write_text(f"commit {'0' * 40}\ndirty false\n")
    return published, [], published.environment()


def unreadable_build_stamp(published: Published, qualified: Qualified):
    (published.host.parent / "build-source.txt").write_bytes(b"\xff\xfe\x00")
    return published, [], published.environment()


def document_not_published(published: Published, qualified: Qualified):
    git(published.checkout, "rm", "-q", "docs/experiment-design.md")
    commit(published.checkout, push=True)
    moved = bind(qualified, published.checkout.parent, published.checkout)
    return moved, [], moved.environment()


def seed_file_not_published(name: str) -> Case:
    def case(published: Published, qualified: Qualified):
        git(published.checkout, "rm", "-q", f"evaluation/seeds/{name}.txt")
        commit(published.checkout, push=True)
        moved = bind(qualified, published.checkout.parent, published.checkout)
        return moved, [], moved.environment()

    case.__name__ = f"{name}_seeds_not_published"
    return case


def lockstep_missing(published: Published, qualified: Qualified):
    published.lockstep.unlink()
    return published, [], published.environment()


def lockstep_of_another_commit(published: Published, qualified: Qualified):
    rewrite(published.lockstep, lambda record: record.update(source_commit="0" * 40, comparer_commit="0" * 40))
    return published, [], published.environment()


def lockstep_of_another_profile(published: Published, qualified: Qualified):
    def change(record: dict) -> None:
        record["records"][1]["profile_sha256"] = {**record["records"][1]["profile_sha256"], "modded/profile1/saves/progress.save": "0" * 64}

    rewrite(published.lockstep, change)
    return published, [], published.environment()


def lockstep_below_the_floor(published: Published, qualified: Qualified):
    rewrite(published.lockstep, lambda record: record["hard_floor"].update(met=False))
    return published, [], published.environment()


def permutation_missing(published: Published, qualified: Qualified):
    published.permutation.unlink()
    return published, [], published.environment()


def no_record_for_the_key(published: Published, qualified: Qualified):
    empty = published.checkout.parent / "empty-records"
    empty.mkdir()
    return published, ["--qualification-records", str(empty)], published.environment()


def replay_check_failed(published: Published, qualified: Qualified):
    def change(record: dict) -> None:
        record["replay"]["passed"] = False
        record["digest"] = record_digest(record)

    rewrite(next(published.records.glob("*/*.json")), change)
    return published, [], published.environment()


def settings_differ_from_the_published(published: Published, qualified: Qualified):
    return published, ["--hosts", "3"], published.environment()


def disk_too_small(published: Published, qualified: Qualified):
    # procfs 报的可用空间是 0：训练目录"所在的盘"放不下估算的那么多。
    return published, [], {**published.environment(), WORKING_DISKS_VARIABLE: "/proc"}


def backup_not_set_up(published: Published, qualified: Qualified):
    environment = published.environment()
    del environment[BACKUP_VARIABLE]
    return published, [], environment


def backup_is_the_archive(published: Published, qualified: Qualified):
    return published, [], {**published.environment(), BACKUP_VARIABLE: str(published.archive)}


def backup_on_a_relative_path(published: Published, qualified: Qualified):
    # 不带盘符的 Windows 网络路径在 WSL 里不是绝对路径：照着写会写进当前目录下的一个子目录。
    return published, [], {**published.environment(), BACKUP_VARIABLE: "\\\\server\\share\\neowmind-backup"}


def backup_runs_unusable(published: Published, qualified: Qualified):
    # 备份目录本身写得进，备份真正写的 runs/ 却是个文件。
    published.backup.mkdir(parents=True)
    (published.backup / "runs").write_text("不是目录")
    return published, [], published.environment()


def backup_runs_into_the_archive(published: Published, qualified: Qualified):
    # 两个根不同，备份真正写的 runs/ 却链到存档里：轮换备份时会删掉存档里的检查点。
    (published.archive / "runs").mkdir(parents=True)
    published.backup.mkdir(parents=True)
    (published.backup / "runs").symlink_to(published.archive / "runs")
    return published, [], published.environment()


def archive_runs_into_the_backup(published: Published, qualified: Qualified):
    # 反过来：存档的 runs/ 链到备份的 runs/，两个根照样不同。
    (published.backup / "runs").mkdir(parents=True)
    published.archive.mkdir(parents=True)
    (published.archive / "runs").symlink_to(published.backup / "runs")
    return published, [], published.environment()


def backup_checkpoints_into_another_stream(published: Published, qualified: Qualified):
    # 备份这一条流的 checkpoints/ 链到存档里另一条流的：轮换时会删掉那条流存下的检查点。
    (published.archive / "runs" / "older-stream" / "checkpoints").mkdir(parents=True)
    (published.backup / "runs" / "formal-stream").mkdir(parents=True)
    (published.backup / "runs" / "formal-stream" / "checkpoints").symlink_to(published.archive / "runs" / "older-stream" / "checkpoints")
    return published, [], published.environment()


def backup_run_directory_read_only(published: Published, qualified: Qualified):
    # checkpoints/ 写得进，备份要写说明和训练段记录的 runs/<流名>/ 本身写不进。
    run = published.backup / "runs" / "formal-stream"
    (run / "checkpoints").mkdir(parents=True)
    run.chmod(0o555)
    return published, [], published.environment()


def another_archived_stream_unreadable(published: Published, qualified: Qualified):
    # 存档里另一条流的目录查不了：说不准备份是不是链到了它，不算过。
    older = published.archive / "runs" / "older-stream"
    (older / "checkpoints").mkdir(parents=True)
    older.chmod(0o000)
    return published, [], published.environment()


def archive_disk_too_small(published: Published, qualified: Qualified):
    # 训练目录放得下，另一块盘（在 procfs 上，可用空间是 0）放不下存档。
    return published, [], {**published.environment(), ARCHIVE_VARIABLE: "/proc/neowmind-archive"}


def runtime_without_receipt(published: Published, qualified: Qualified):
    # 服务器这个会话没试写通 Drive，没写凭证：Drive 那一份没配通，也算不出这个会话还剩多久。
    return published, [], on_the_runtime(published, receipt=False)


def runtime_receipt_of_another_stream(published: Published, qualified: Qualified):
    return published, [], on_the_runtime(published, stream="another-stream")


def runtime_receipt_for_another_archive(published: Published, qualified: Qualified):
    # 服务器从别的目录拉存档：训练程序归档的东西不会被转存。
    return published, [], on_the_runtime(published, archive=published.checkout.parent / "elsewhere")


def runtime_receipt_beside_a_backup_directory(published: Published, qualified: Qualified):
    return published, [], {**on_the_runtime(published), BACKUP_VARIABLE: str(published.backup)}


@pytest.mark.parametrize(
    ("case", "conditions", "code", "reason"),
    [
        # 环境钥匙里有工作区有没有改动：干净时取的资格放行不了有改动的工作区，第 5 条跟着不满足。
        (uncommitted, {1, 5}, 1, "没提交的改动"),
        (untracked_hidden_by_git_config, {1, 5}, 1, "没提交的改动"),
        (not_pushed, {1}, 1, "不在本机记下的 origin/main"),
        (host_built_elsewhere, {1}, 1, "宿主是在 commit"),
        (unreadable_build_stamp, {1}, 1, "宿主构建绑不上源码"),
        (document_not_published, {2}, 1, "docs/experiment-design.md"),
        (seed_file_not_published("sealed"), {2}, 1, "evaluation/seeds/sealed.txt"),
        # 资格这一轮由开发池的种子文件标识：它不在，第 5 条也找不到通过记录。
        (seed_file_not_published("development"), {2, 5}, 1, "evaluation/seeds/development.txt"),
        (lockstep_missing, {3}, 1, "对拍重比的通过记录读不出"),
        (lockstep_of_another_commit, {3}, 1, "重比用的宿主构建是 commit"),
        (lockstep_of_another_profile, {3}, 1, "不是固定档案：SEED1"),
        (lockstep_below_the_floor, {3}, 1, "没达到硬下限"),
        (permutation_missing, {4}, 1, "置换测试的通过记录读不出"),
        (no_record_for_the_key, {5}, 1, "没有与当前钥匙对应的通过记录"),
        (replay_check_failed, {5}, 5, "重走核对没过"),
        (settings_differ_from_the_published, {6}, 1, "fixing_list.hosts 公开的是 4，配置里是 3"),
        (disk_too_small, {7}, 1, "训练目录要"),
        (archive_disk_too_small, {7}, 1, "另一块盘要"),
        (backup_not_set_up, {8}, 1, BACKUP_VARIABLE),
        (backup_is_the_archive, {8}, 1, "另一块盘上的存档"),
        (backup_on_a_relative_path, {8}, 1, "绝对路径"),
        (backup_runs_unusable, {8}, 1, "往备份目录试写没成"),
        (backup_runs_into_the_archive, {8}, 1, "另一块盘上的存档"),
        (archive_runs_into_the_backup, {8}, 1, "另一块盘上的存档"),
        (backup_checkpoints_into_another_stream, {8}, 1, "另一块盘上的存档"),
        (backup_run_directory_read_only, {8}, 1, "往备份目录试写没成"),
        (another_archived_stream_unreadable, {8}, 1, "往备份目录试写没成"),
        (runtime_without_receipt, {7, 8}, 1, "没有凭证"),
        (runtime_receipt_of_another_stream, {8}, 1, "凭证是流名 another-stream 的"),
        (runtime_receipt_for_another_archive, {8}, 1, "拉存档，训练程序却归档到"),
        (runtime_receipt_beside_a_backup_directory, {8}, 1, "只能设一个"),
    ],
)
def test_formal_training_is_refused_naming_the_condition_that_does_not_hold(published, qualified, tmp_path, case, conditions, code, reason):
    used, extra, environment = case(published, qualified)
    out = tmp_path / "out"

    done = used.train(out, TARGET, *extra, environment=environment)

    assert done.returncode == code, done.stderr
    assert unmet(done.stderr) == conditions, done.stderr
    assert reason in done.stderr
    # 什么都不写：输出目录（命令一起来就建好、锁住）是空的。
    assert not any(out.iterdir())


# ---- 全部满足 ----


def test_formal_training_starts_when_all_eight_conditions_hold_and_records_what_was_checked(published, tmp_path):
    out = tmp_path / "out"

    done = published.train(out, TARGET)

    assert done.returncode == 0, done.stderr
    segment = json.loads((out / "segment-0001" / "segment.json").read_text())
    assert (segment["result"], segment["formal"], segment["simulation_steps"]) == ("target_reached", True, TARGET)
    checked = segment["start_conditions"]
    assert [entry["condition"] for entry in checked] == list(range(1, 9))
    assert published.commit in checked[0]["detail"] and "lockstep-pass.json" in checked[2]["detail"]
    assert segment["qualification"] in checked[4]["detail"]
    # 这一遍的说明里也有，和训练段记录里的一样（核对结果里没有本机路径）。
    description = json.loads((out / "run.json").read_text())
    assert description["segments"][0]["start_conditions"] == checked
    # 往备份目录试写的那个文件删掉了。
    assert not list(published.backup.rglob(".neowmind-probe-*"))


def test_formal_training_on_the_runtime_starts_with_the_servers_receipt_late_in_the_session(published, tmp_path):
    # 会话已经开了 20 小时（凭证早就写下了）：后面的训练段照样过第 8 条；第 7 条按这个会话剩下的 3 小时估存档。
    out = tmp_path / "out"

    done = published.train(out, TARGET, environment=on_the_runtime(published, hours_ago=20.0))

    assert done.returncode == 0, done.stderr
    checked = json.loads((out / "segment-0001" / "segment.json").read_text())["start_conditions"]
    assert "这个会话还剩 3.0 小时" in checked[6]["detail"]
    assert "drive:NeowMind/runs/formal-stream" in checked[7]["detail"]
    # 不放备份：备份目录没有被碰过。
    assert not published.backup.exists()


@pytest.mark.parametrize(
    ("name", "written", "reason"),
    [
        ("hosts", 3, "fixing_list.hosts 从 3 变成 4"),
        # 帧的上限由宿主握手时报、写进检查点；启动条件按配置（不给时是宿主的默认值）比，不等握手。
        ("entity_limit", 192, "fixing_list.entity_limit 从 192 变成 8"),
    ],
)
def test_formal_training_does_not_go_on_from_a_checkpoint_written_with_other_settings(published, tmp_path, name, written, reason):
    out = tmp_path / "out"
    assert published.train(out, TARGET).returncode == 0
    path = list_checkpoints(out / "checkpoints")[-1][2]
    saved = read_checkpoint(path)
    del saved["format"]
    saved["identity"]["written"]["fixing_list"][name] = written
    write_checkpoint(path.parent, path.name, saved)

    done = published.train(out, 2 * TARGET)

    assert done.returncode == 1 and unmet(done.stderr) == {6}, done.stderr
    assert reason in done.stderr
    assert not (out / "segment-0002").exists()


def test_a_host_given_by_bare_name_is_the_one_found_on_path_checked_and_run(published, tmp_path):
    # PATH 上有一份这个 commit 上构建的宿主；当前目录（检出）里另有一份同名的、一起来就退出、没有构建戳的。只给文件名时照
    # 起进程的规矩在 PATH 上找：查的、存下的和起的都是 PATH 上那一份。
    on_path = tmp_path / "on-path"
    on_path.mkdir()
    shutil.copy(published.host, on_path / "fake-host.exe")
    shutil.copy(published.host.parent / "build-source.txt", on_path / "build-source.txt")
    checkout = published.checkout
    (checkout / "fake-host.exe").write_text("#!/bin/sh\nexit 1\n")  # *.exe 不进仓库：工作区仍然干净
    (checkout / "fake-host.exe").chmod(0o755)
    environment = {**published.environment(), "PATH": f"{on_path}{os.pathsep}{os.environ['PATH']}"}
    out = tmp_path / "out"

    done = subprocess.run(published.command(out, TARGET, "--host", "fake-host.exe"), cwd=checkout, env=environment, timeout=600, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    segment = json.loads((out / "segment-0001" / "segment.json").read_text())
    assert (segment["result"], segment["host_build"]["commit"]) == ("target_reached", published.commit)


def test_a_host_given_by_bare_name_that_is_not_on_path_is_refused(published, tmp_path):
    # 当前目录里有一份这个 commit 上构建的宿主，PATH 上没有：起进程时只会到 PATH 上找，查当前目录那份不作数。
    checkout = published.checkout
    shutil.copy(published.host, checkout / "fake-host.exe")  # *.exe 不进仓库：工作区仍然干净
    shutil.copy(published.host.parent / "build-source.txt", checkout / "build-source.txt")
    with open(checkout / ".git" / "info" / "exclude", "a") as exclude:
        exclude.write("/build-source.txt\n")
    out = tmp_path / "out"

    done = subprocess.run(published.command(out, TARGET, "--host", "fake-host.exe"), cwd=checkout, env=published.environment(), timeout=600, capture_output=True, text=True)

    assert done.returncode == 1 and unmet(done.stderr) == {1}, done.stderr
    assert "PATH 上找不到宿主" in done.stderr
    assert not any(out.iterdir())


# ---- 试跑 ----


def test_a_trial_starts_as_usual_when_none_of_the_conditions_hold(published, tmp_path):
    # 八条都不满足：工作区有改动，origin/main 指到一个不相干的 commit（代码和文档都不在它的历史里），没给对拍重比和置换测试
    # 的通过记录，记录目录是空的，宿主数和公开的不一样，盘放不下，没设另一块盘和备份目录。
    (published.checkout / "notes.txt").write_text("还没提交")
    empty_tree = git(published.checkout, "hash-object", "-t", "tree", "/dev/null")
    git(published.checkout, "update-ref", "refs/remotes/origin/main", git(published.checkout, "commit-tree", empty_tree, "-m", "other"))
    empty = tmp_path / "records"
    empty.mkdir()
    environment = {key: value for key, value in published.environment().items() if key not in (ARCHIVE_VARIABLE, BACKUP_VARIABLE)}
    environment[WORKING_DISKS_VARIABLE] = "/proc"

    def command(out: Path, run_kind: str) -> list[str]:
        return [
            sys.executable, "-m", "neowmind.train", "--host", str(published.host), "--out", str(out), "--stream", "trial-stream",
            "--target-steps", str(TARGET), "--run-kind", run_kind, *FORMAL, "--hosts", "3", *FAKE_LIMITS,
            "--qualification-records", str(empty), "--qualification-checkpoint", str(published.checkpoint),
        ]  # fmt: skip

    def run(out: Path, run_kind: str) -> subprocess.CompletedProcess:
        return subprocess.run(command(out, run_kind), cwd=published.checkout, env=environment, timeout=600, capture_output=True, text=True)

    formal = run(tmp_path / "formal", RUN_EXPLORATION)
    assert formal.returncode == 1 and unmet(formal.stderr) == set(range(1, 9)), formal.stderr

    trial = run(tmp_path / "trial", "trial")

    assert trial.returncode == 0, trial.stderr
    segment = json.loads((tmp_path / "trial" / "segment-0001" / "segment.json").read_text())
    assert (segment["result"], segment["formal"], segment["simulation_steps"], segment["start_conditions"]) == ("target_reached", False, TARGET, None)


# ---- 第 7 条的估算 ----


def test_the_archive_on_the_runtime_is_estimated_for_what_is_left_of_the_session():
    # 会话开满 23 小时换一台：刚开时按 23 小时估，开了 22 小时只按剩下的 1 小时估，到点之后不再估；不超过目标。
    receipt = DriveReceipt("formal-stream", Path("/content/archive"), "drive:runs/formal-stream", session_started=1_000_000.0, session_hours=23.0)
    rate, start = 5_000.0, 100_000_000

    assert session_target(receipt, rate, start, 10**10, 1_000_000.0) == start + 23 * 3600 * 5_000
    assert session_target(receipt, rate, start, 10**10, 1_000_000.0 + 22 * 3600) == start + 3600 * 5_000
    assert session_target(receipt, rate, start, 10**10, 1_000_000.0 + 24 * 3600) == start
    assert session_target(receipt, rate, start, start + 1_000, 1_000_000.0) == start + 1_000


def final_stretch(tmp_path: Path, monkeypatch, free: int) -> str:
    """最终那一遍从 5 亿走到 10 亿、候选动作个数上限 256，训练目录只剩 free 字节时第 7 条的结论。"""
    monkeypatch.setattr(start_conditions, "read_published", lambda repository, commit: {"training_rate": 30_000.0})
    # 不设存档目录：训练目录（和另外几处限制它的盘）的余量由 free_bytes 量。
    monkeypatch.setattr(retention, "free_bytes", lambda paths: free)
    launch = SimpleNamespace(
        repository=tmp_path,
        environment={"commit": "c" * 40},
        fixing_list={"network_size": "192x4", "candidate_limit": 256},
        start_steps=500_000_000,
        target_steps=1_000_000_000,
        run_kind=RUN_FINAL,
        out=tmp_path,
        storage=retention.Storage(),
    )
    return start_conditions.space(launch)


def final_stretch_working_bytes() -> tuple[int, int]:
    """这一段训练目录要的：按最大的一次评测（1,000 + 8,000 局）算的，和按两次读封存池的局数合在一起（1,000 + 16,000 局）算的。"""
    needed = retention.estimate_run(rate=30_000.0, network_size="192x4", start_steps=500_000_000, target_steps=1_000_000_000, run_kind=RUN_FINAL, candidate_limit=256)
    per_game = retention.EVALUATION_STEPS_PER_GAME * (retention.RECORD_BYTES_PER_STEP + retention.STATE_BYTES_PER_STEP + retention.decision_bytes_per_step(256))
    return needed["working_bytes"], needed["working_bytes"] + 8_000 * per_game


def test_condition_7_lets_through_a_run_whose_largest_evaluation_fits(tmp_path, monkeypatch):
    largest, combined = final_stretch_working_bytes()
    assert "放得下" in final_stretch(tmp_path, monkeypatch, (largest + combined) // 2)


def test_condition_7_refuses_a_run_whose_largest_evaluation_does_not_fit(tmp_path, monkeypatch):
    largest, _ = final_stretch_working_bytes()
    with pytest.raises(start_conditions.Unmet, match="训练目录要"):
        final_stretch(tmp_path, monkeypatch, largest - 1)
