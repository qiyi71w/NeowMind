"""一遍训练留下的东西和它们放在哪。

- 训练目录（WSL 里）下的各遍的说明 `run.json`、曲线数字 `curves.jsonl`、作者给的几项 `annotations.json`、每个训练段开头存的
  宿主构建 `host-builds/`。
- 每个训练段结束后把整个训练目录归档到另一块盘作完整存档，WSL 里只留续训要用的；小而补不回来的部分往 Google Drive 放一份；
  对拍记录另放一份；外置硬盘接上时手动整个拷过去。
- 估这一遍要占多少盘；工作盘的余量。

放在哪由本机的环境变量定（见 Storage），代码里不写本机的盘符和目录。规矩写在 docs/training-design.md 的"一遍训练留下
什么"和"留存和归档"两节；改这里要同时改那里。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from neowmind.checkpoint import KIND_EVALUATION, KIND_MILESTONE, KIND_RESUME, RESUME_KEPT, CheckpointError, list_checkpoints, read_checkpoint
from neowmind.evaluation import (
    ASCENSIONS,
    DEVELOPMENT_PREFIX,
    EVALUATION_INTERVAL,
    EVALUATIONS,
    HISTORY_SEPARATOR,
    RUN_KINDS,
    RUN_TRIAL,
    checkpoint_run_kind,
    evaluation_pools,
    run_end,
)
from neowmind.evaluation_pools import DEVELOPMENT
from neowmind.files import PARTIAL_SUFFIX, sync_directory, write_json, write_json_lines
from neowmind.qualification import DEFAULT_CANDIDATE_LIMIT, ROUND_FILE
from neowmind.sampler import RESULT_PROBE, RESULT_REFUSED, RESULT_STOPPED, RESULT_TARGET

REPOSITORY = Path(__file__).resolve().parents[1]

# 训练目录里的文件和目录。
CHECKPOINTS_DIRECTORY = "checkpoints"
INTERRUPTIONS_FILE = "interruptions.jsonl"
SEGMENT_RECORD = "segment.json"
SEGMENT_CURVE = "curve.json"
RUN_DESCRIPTION = "run.json"
CURVES_FILE = "curves.jsonl"
ANNOTATIONS_FILE = "annotations.json"
ARCHIVE_STATE = "archive.json"
HOST_BUILDS = "host-builds"
SUMMARIES_FILE = "summaries.jsonl"
BATCHES_FILE = "batches.jsonl"
# 一个文件一局（或一次启动）的目录。归档时各打成一个 zstd 压缩的 tar：往另一块盘逐个拷，每个文件约 30 ms；对局记录
# 压缩后约为原来的 1/3.5。crashes/ 是宿主在一局当中出错停下时留下的半截对局记录，一次启动至多一份。
BULK_DIRECTORIES = ("records", "states", "decisions", "ledgers", "logs", "crashes")
_BULK_TAR = re.compile(rf"(?:{'|'.join(BULK_DIRECTORIES)})(?:\.\d+)?\.tar\.zst")
_SEGMENT = re.compile(r"segment-(\d{4})")

# 这几种收场之后不用补记意外中断。
NORMAL_RESULTS = (RESULT_TARGET, RESULT_STOPPED, RESULT_REFUSED, RESULT_PROBE)
DESCRIPTION_FORMAT = 1
ARCHIVE_FORMAT = 1
CURVE_WINDOW_STEPS = 1_000_000
# 累计训练时间每过这么久，往 Google Drive 放一份那之后的第一个里程碑检查点。
BACKUP_MILESTONE_PERIOD = 24 * 3600.0
# 宿主构建里不该有游戏文件：程序集从固定版本副本按需加载，不复制进构建输出。
GAME_FILE_NAMES = frozenset({"sts2.dll", "godotsharp.dll"})
GAME_FILE_SUFFIXES = (".pck",)
# 另一块盘上至少留这么多不用：归档写满一块盘会连带别的东西。
ARCHIVE_MARGIN_BYTES = 2**30

ARCHIVE_VARIABLE = "NEOWMIND_ARCHIVE_DIR"
BACKUP_VARIABLE = "NEOWMIND_BACKUP_DIR"
LOCKSTEP_VARIABLE = "NEOWMIND_LOCKSTEP_DIR"
WORKING_DISKS_VARIABLE = "NEOWMIND_WORKING_DISKS"
# 设成 1：存档的目录是暂存区，包会被别处拉走（Colab 运行时上），归档不核对归档索引列着的包都在这个目录里。
STAGING_VARIABLE = "NEOWMIND_ARCHIVE_STAGING"
# 暂存区里这一遍目录（runs/<流名>/）根下的保留文件：已经拉走的包名（目录内的相对路径，JSON 列表），控制端换会话放回
# 训练目录时写下。放回的训练目录可能是这些包打出来之前的样子，归档打新包时不再用这些名字，不会顶掉别处已经存着的同名包。
# 名字和 tools/colab_control.py 的 PULLED_PACKS 一样（控制端不引用 neowmind）；它不被拉走，训练目录里也没有同名的文件。
PULLED_PACKS = "pulled-packs.json"
DRIVE_RECEIPT_VARIABLE = "NEOWMIND_DRIVE_RECEIPT"


class RetentionError(Exception):
    """放不下、拷不过去、或者目录里的东西认不出来。"""


class BackupError(RetentionError):
    """往 Google Drive（或别的备份目录）的那一份没放成。"""


@dataclass(frozen=True)
class Storage:
    """本机的几处地方，都从环境变量读；没设的那一项就不做。

    archive：另一块盘上放完整存档的目录，要是 WSL 里看得到的路径（例如挂在 /mnt 下的那块盘）。
    backup：放备份的目录。可以是 Windows 路径（例如 Google Drive 桌面版那个盘下的一个目录）：这时经 Windows 一侧的
    robocopy 写，由 Google Drive 桌面版同步上去，WSL 里不存任何凭据；也可以是 WSL 里挂上的路径。
    lockstep：对拍记录和比对结果的目录。
    working_disks：另外几处限制训练目录可用空间的盘，例如 WSL 的虚拟磁盘文件所在的那个 Windows 盘。
    staging：archive 是暂存区（Colab 运行时上的存档目录），里面的包会被拉走：归档不核对索引列着的包都在那里，已经拉走的
    包名（见 PULLED_PACKS）不再用来打新包。
    drive_receipt：Colab 运行时上服务器写的凭证（见 DriveReceipt）。设了它，Drive 上那一份就是服务器从 archive 拉走、
    转存的完整存档，训练程序这里不放备份；和 backup 只能设一个。
    """

    archive: Path | None = None
    backup: str | None = None
    lockstep: Path | None = None
    working_disks: tuple[Path, ...] = ()
    staging: bool = False
    drive_receipt: Path | None = None

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] = os.environ) -> Storage:
        def path(name: str) -> Path | None:
            value = environ.get(name)
            return Path(value) if value else None

        disks = tuple(Path(part) for part in environ.get(WORKING_DISKS_VARIABLE, "").split(os.pathsep) if part)
        staging = environ.get(STAGING_VARIABLE) == "1"
        return cls(path(ARCHIVE_VARIABLE), environ.get(BACKUP_VARIABLE) or None, path(LOCKSTEP_VARIABLE), disks, staging, path(DRIVE_RECEIPT_VARIABLE))


@dataclass(frozen=True)
class DriveReceipt:
    """Colab 运行时上服务器写的凭证（tools/colab_control.py，docs/colab-runs.md）：这个会话起训练命令之前，服务器认定了
    Drive 上的 runs/<流名>/ 是这一遍的，并且往那里试写、删掉都成了。运行时每个会话销毁一次，凭证又不在训练目录的镜像里，
    在就说明是这个会话写的，整个会话里都算数。"""

    stream: str
    archive: Path  # 服务器从运行时上哪个存档目录拉走转存
    drive: str  # rclone 目标下这一遍的 runs/<流名>
    session_started: float  # 会话开始的时刻（运行时的时钟，Unix 秒）
    session_hours: float  # 会话开到多久，服务器按正常停下的方式换一台

    def remaining_hours(self, now: float) -> float:
        return max(0.0, self.session_started + self.session_hours * 3600 - now) / 3600


def read_drive_receipt(path: Path) -> DriveReceipt:
    """读服务器写的凭证；没有或者认不出时抛 BackupError。"""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise BackupError(f"没有凭证 {path}：服务器这个会话起训练命令之前没有试写通 Drive") from error
    except (OSError, ValueError) as error:
        raise BackupError(f"凭证 {path} 读不出：{error}") from error
    if not isinstance(raw, dict) or not all(isinstance(raw.get(name), str) and raw[name] for name in ("stream", "archive", "drive", "session_started")):
        raise BackupError(f"凭证 {path} 缺项：要有 stream、archive、drive、session_started")
    hours = raw.get("session_hours")
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not math.isfinite(hours) or hours <= 0:
        raise BackupError(f"凭证 {path} 的 session_hours 要是正数：{hours!r}")
    try:
        started = datetime.fromisoformat(raw["session_started"])
    except ValueError as error:
        raise BackupError(f"凭证 {path} 的 session_started 认不出：{raw['session_started']}") from error
    if started.tzinfo is None:
        raise BackupError(f"凭证 {path} 的 session_started 要带时区：{raw['session_started']}")
    return DriveReceipt(raw["stream"], Path(raw["archive"]), raw["drive"], started.timestamp(), float(hours))


# ---- 训练目录 ----

# 流名在存档和备份里是一层目录的名字；Windows 的目录名里不能有的字符也不行。
_STREAM_FORBIDDEN = set('/\\\n:*?"<>|')


def check_stream_name(stream: str) -> str:
    """流名能当一层目录的名字时原样返回，否则抛 RetentionError。"""
    if not stream or stream in (".", "..") or _STREAM_FORBIDDEN & set(stream):
        raise RetentionError(f"流名要能当一层目录的名字（不能为空、不能是 . 或 ..，不能带 / \\ : * ? \" < > | 和换行）：{stream!r}")
    return stream


def segment_directory(out: Path, segment: int) -> Path:
    return out / f"segment-{segment:04d}"


def segment_numbers(out: Path) -> list[int]:
    """输出目录里已有的训练段，按序号。建到一半的（`segment-<序号>.partial`）不算。"""
    if not out.is_dir():
        return []
    return sorted(int(match.group(1)) for path in out.iterdir() if (match := _SEGMENT.fullmatch(path.name)) and path.is_dir())


def read_record(out: Path, segment: int) -> dict | None:
    """训练段的记录；没有或者读不出来是 None。"""
    try:
        return json.loads((segment_directory(out, segment) / SEGMENT_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def ended_normally(record: dict | None) -> bool:
    return record is not None and record.get("result") in NORMAL_RESULTS


def read_interruptions(out: Path) -> list[dict]:
    path = out / INTERRUPTIONS_FILE
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append_interruptions(out: Path, entries: list[dict]) -> None:
    """补记意外中断，每个训练段至多一笔：已经记过的训练段不再记。整份重写，写到一半被杀不留下半行。"""
    existing = read_interruptions(out)
    recorded = {entry["segment"] for entry in existing}
    added = [entry for entry in entries if entry["segment"] not in recorded]
    if added:
        write_json_lines(out / INTERRUPTIONS_FILE, existing + added)


def accounted_segments(out: Path) -> list[int]:
    """已经收完账的训练段：正常收场的，和意外中断已经记下的。只有它们可以从训练目录里清掉。"""
    recorded = {entry["segment"] for entry in read_interruptions(out)}
    return [segment for segment in segment_numbers(out) if segment in recorded or ended_normally(read_record(out, segment))]


def _iso(seconds: float | None) -> str | None:
    return None if seconds is None else datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="seconds")


def _now() -> str:
    return _iso(time.time())


# ---- 作者给的几项 ----


def read_annotations(out: Path) -> dict:
    path = out / ANNOTATIONS_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def annotate(out: Path, *, purpose: str | None = None, void: str | None = None, note: str | None = None) -> dict:
    """用途、是否作废及原因、作者的判断（例如中途换了代码算不算作废、为什么）。写进 annotations.json，再重写各遍的说明。
    这几段原样进公开的说明，不改写：里面有本机的绝对路径时拒绝，什么都不写，说明是哪几段。"""
    found = [path for text in (purpose, void, note) if text for path in local_paths(text)]
    if found:
        raise RetentionError(f"作者写的内容原样进公开的说明，不能带本机的绝对路径，改成相对路径或 $HOME、<repo> 这类占位符再写：{'、'.join(found)}")
    annotations = read_annotations(out)
    if purpose is not None:
        annotations["purpose"] = purpose
    if void is not None:
        # 改原因时作废的时刻照第一次的：成绩报告拿它和最终那一遍开始的时刻比先后（ADR 0021）。
        earlier = annotations.get("void") or {}
        annotations["void"] = {"reason": void, "at": earlier.get("at") or _now()}
    if note is not None:
        annotations.setdefault("notes", []).append({"text": note, "at": _now()})
    write_json(out / ANNOTATIONS_FILE, annotations)
    write_run_description(out, read_state(out))
    return annotations


# ---- 归档的状态 ----
# checkpoints：检查点的索引。copied：拷进存档的单个文件和拷时的大小、修改时刻。packed：训练目录里每个要打包的目录（按路径）
# 现在这份内容打进的包：tars 是这份内容分几次打的全部包，tar 是最新的一个。pack_names：每个路径用过的包名，打新包按它
# 接着编号，不覆盖已有的包（评测结果改了名之后，同一个路径下又有新的一份内容；暂存区里已经拉走、索引却不知道的包名
# 也记在这里）。stale：改了名的评测结果在存档里留下、下次归档要删的单个文件。removed：从存档里删掉、之后没再拷过的
# 单个文件，往外置硬盘拷时在那边也删掉。backup_tail：Google Drive 上末尾的那一份检查点。


def read_state(out: Path) -> dict:
    """训练目录（或存档里）的归档索引。旧版本归档从存档放回来的训练目录时，把里面的包当单个文件记进过 copied：包名从
    copied、stale、removed 里去掉，包只按 packed 和 pack_names 记，不会当成过期的单个文件从存档里删掉。"""
    path = out / ARCHIVE_STATE
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    defaults = {"checkpoints": {}, "copied": {}, "packed": {}, "pack_names": {}, "stale": [], "removed": [], "backup_tail": None, "last_archive": None}
    state = {"format": ARCHIVE_FORMAT, **defaults, **state}
    packs = {name for names in state["pack_names"].values() for name in names} | {tar for entry in state["packed"].values() for tar in entry["tars"]}
    state["copied"] = {relative: value for relative, value in state["copied"].items() if relative not in packs}
    state["stale"] = [relative for relative in state["stale"] if relative not in packs]
    state["removed"] = [relative for relative in state["removed"] if relative not in packs]
    return state


def write_state(out: Path, state: dict) -> None:
    write_json(out / ARCHIVE_STATE, state)


def index_checkpoints(out: Path, state: dict) -> None:
    """训练目录里还没进索引的检查点各读一次（顺带核对校验码），记下种类、序号、运行类型、累计模拟步和累计训练时间。
    从训练目录清掉、或者被滚动删掉的检查点，索引里照留。主控靠索引里的评测检查点算出欠着哪些评测。"""
    for sequence, kind, path in list_checkpoints(out / CHECKPOINTS_DIRECTORY):
        if path.name in state["checkpoints"]:
            continue
        try:
            saved = read_checkpoint(path)
        except CheckpointError as error:
            raise RetentionError(str(error)) from error
        provenance = saved["identity"]["provenance"]
        state["checkpoints"][path.name] = {
            "name": path.name,
            "kind": kind,
            "sequence": sequence,
            "run_kind": checkpoint_run_kind(saved["identity"]),
            "segment": provenance["segment"],
            "written_at": provenance["written_at"],
            "simulation_steps": saved["state"]["simulation_steps"],
            "training_seconds": saved["state"]["training_seconds"],
        }


def backup_checkpoints(index: dict, period: float = BACKUP_MILESTONE_PERIOD) -> list[str]:
    """往 Google Drive 放的检查点：累计训练时间每过一个 period 之后的第一个里程碑检查点，和最新的一份（末尾）。"""
    entries = sorted(index.values(), key=lambda entry: entry["sequence"])
    chosen: list[str] = []
    reached: int | None = None
    for entry in entries:
        if entry["kind"] != KIND_MILESTONE:
            continue
        bucket = int(entry["training_seconds"] // period)
        if bucket >= 1 and (reached is None or bucket > reached):
            chosen.append(entry["name"])
        reached = bucket if reached is None else max(reached, bucket)
    if entries and entries[-1]["name"] not in chosen:
        chosen.append(entries[-1]["name"])
    return chosen


# ---- 曲线数字 ----

_COUNTS = ("runs", "victories", "step_limit_runs", "floors", "second_act", "third_act", "final_boss", "act_one_finished", "act_one_elites", "act_one_no_elite")


def _add(bucket: dict, summary: dict) -> None:
    bucket["runs"] += 1
    bucket["victories"] += summary["end_reason"] == "victory"
    bucket["step_limit_runs"] += summary["end_reason"] == "step_limit"
    bucket["floors"] += summary["total_floor"]
    bucket["second_act"] += bool(summary["entered_second_act"])
    bucket["third_act"] += bool(summary["entered_third_act"])
    bucket["final_boss"] += bool(summary["reached_final_boss"])
    if summary["entered_second_act"]:
        # 走完第一幕的局：第一幕打过几场精英（含事件里的精英战）。
        elites = summary["elites_fought"][0]
        bucket["act_one_finished"] += 1
        bucket["act_one_elites"] += elites
        bucket["act_one_no_elite"] += elites == 0


def segment_curve(summaries: Path, bound: int | None, window: int = CURVE_WINDOW_STEPS) -> dict:
    """一个训练段的每局摘要按局末的累计模拟步分窗口计数。bound 是这个训练段意外中断后回到的检查点的累计模拟步：
    比它晚结束的局随那一段作废，不计（同样的计数之后会再打一遍）。没有累计模拟步的局（旧的摘要）不计，只数个数。"""
    windows: dict[str, dict[str, dict]] = {}
    without_steps = voided = 0
    if summaries.exists():
        with open(summaries, encoding="utf-8") as file:
            for line in file:
                summary = json.loads(line)
                steps = summary.get("simulation_steps")
                if steps is None:
                    without_steps += 1
                    continue
                if bound is not None and steps > bound:
                    voided += 1
                    continue
                buckets = windows.setdefault(str((steps - 1) // window), {})
                for key in ("all", str(summary["ascension"])):
                    _add(buckets.setdefault(key, dict.fromkeys(_COUNTS, 0)), summary)
    return {"window_steps": window, "windows": windows, "runs_without_steps": without_steps, "runs_voided": voided}


def _segment_bound(entry: dict | None) -> int | None:
    return None if entry is None else entry.get("resumed_simulation_steps")


def _stored_or_computed_curve(out: Path, segment: int, interruptions: dict[int, dict], window: int) -> dict:
    stored = segment_directory(out, segment) / SEGMENT_CURVE
    if stored.exists():
        curve = json.loads(stored.read_text(encoding="utf-8"))
        if curve["window_steps"] == window:
            return curve
    return segment_curve(segment_directory(out, segment) / SUMMARIES_FILE, _segment_bound(interruptions.get(segment)), window)


def _rates(bucket: dict) -> dict:
    runs, finished = bucket["runs"], bucket["act_one_finished"]

    def share(count: int, total: int) -> float | None:
        return count / total if total else None

    return {
        "runs": runs,
        "win_rate": share(bucket["victories"], runs),
        "mean_total_floor": share(bucket["floors"], runs),
        "second_act_share": share(bucket["second_act"], runs),
        "third_act_share": share(bucket["third_act"], runs),
        "final_boss_share": share(bucket["final_boss"], runs),
        "step_limit_share": share(bucket["step_limit_runs"], runs),
        "act_one_finished_runs": finished,
        "act_one_elites_fought_mean": share(bucket["act_one_elites"], finished),
        "act_one_no_elite_share": share(bucket["act_one_no_elite"], finished),
    }


def _merge(target: dict[str, dict], buckets: dict[str, dict]) -> None:
    for key, bucket in buckets.items():
        total = target.setdefault(key, dict.fromkeys(_COUNTS, 0))
        for name in _COUNTS:
            total[name] += bucket[name]


def curve_rows(out: Path, window: int = CURVE_WINDOW_STEPS) -> list[dict]:
    """训练局的曲线数字：每 window 个累计模拟步一行，最后一行是整遍。各行分全部、进阶 0、进阶 10。
    只算收完账的训练段：没有正常收场、中断还没记下的那一段，还不知道它要回到哪份检查点，等下次启动记下了再算。"""
    interruptions = {entry["segment"]: entry for entry in read_interruptions(out)}
    merged: dict[int, dict[str, dict]] = {}
    for segment in accounted_segments(out):
        curve = _stored_or_computed_curve(out, segment, interruptions, window)
        for index, buckets in curve["windows"].items():
            _merge(merged.setdefault(int(index), {}), buckets)

    def row(scope: str, start: int, end: int, buckets: dict[str, dict]) -> dict:
        values = {("all" if key == "all" else f"ascension_{key}"): _rates(bucket) for key, bucket in sorted(buckets.items())}
        return {"scope": scope, "simulation_steps_from": start, "simulation_steps_to": end, **values}

    rows = [row("window", index * window, (index + 1) * window, merged[index]) for index in sorted(merged)]
    if merged:
        whole: dict[str, dict] = {}
        for buckets in merged.values():
            _merge(whole, buckets)
        rows.append(row("run", 0, (max(merged) + 1) * window, whole))
    return rows


def write_curves(out: Path) -> None:
    write_json_lines(out / CURVES_FILE, curve_rows(out))


# ---- 各遍的说明 ----


def _describe_segment(segment: int, record: dict) -> dict:
    return {
        "segment": segment,
        "result": record.get("result"),
        "detail": record.get("detail"),
        "stop_reason": record.get("stop_reason"),
        "started_at": _iso(record.get("started_at")),
        "ended_at": _iso(record.get("ended_at")),
        "commit": record.get("commit"),
        "commit_dirty": record.get("commit_dirty"),
        "started_from": record.get("started_from"),
        "simulation_steps": record.get("simulation_steps"),
        "segment_steps": record.get("segment_steps"),
        "training_seconds": record.get("training_seconds"),
        "training_seed_count": record.get("training_seed_count"),
        "host": record.get("host"),
        "host_build": record.get("host_build"),
        "hardware": record.get("hardware"),
        "software": record.get("software"),
        "settings": record.get("settings"),
        "settings_changed": record.get("settings_changed"),
        "start_conditions": record.get("start_conditions"),
    }


def describe_run(out: Path, state: dict) -> dict:
    """这一遍的说明。从训练目录里留着的小文件算出来，每次整份重写。"""
    numbers = segment_numbers(out)
    records = {segment: read_record(out, segment) or {} for segment in numbers}
    first = records[numbers[0]] if numbers else {}
    sampler = next((records[segment]["settings"]["sampler"] for segment in reversed(numbers) if records[segment].get("settings")), {})
    interruptions = read_interruptions(out)
    annotations = read_annotations(out)
    index = sorted(state["checkpoints"].values(), key=lambda entry: entry["sequence"])
    latest = index[-1] if index else None
    return {
        "format": DESCRIPTION_FORMAT,
        "stream": first.get("stream"),
        "formal": first.get("formal"),
        "run_kind": first.get("run_kind"),
        "method": sampler.get("method"),
        "network_size": sampler.get("network_size"),
        "purpose": annotations.get("purpose"),
        "void": annotations.get("void"),
        "notes": annotations.get("notes", []),
        "forked_from": next((records[segment]["forked_from"] for segment in numbers if records[segment].get("forked_from")), None),
        "latest_checkpoint": None if latest is None else {key: latest[key] for key in ("name", "simulation_steps", "training_seconds")},
        "segments": [_describe_segment(segment, records[segment]) for segment in numbers],
        "interruptions": {
            "count": len(interruptions),
            "lost_seconds": sum(entry["lost_seconds"] or 0.0 for entry in interruptions),
            "lost_simulation_steps": sum(entry["lost_simulation_steps"] for entry in interruptions),
            "entries": interruptions,
        },
        "milestone_checkpoints": [
            {key: entry[key] for key in ("name", "simulation_steps", "training_seconds")} for entry in index if entry["kind"] == KIND_MILESTONE
        ],
        "evaluation_checkpoints": [
            {key: entry[key] for key in ("name", "simulation_steps", "training_seconds")} for entry in index if entry["kind"] == KIND_EVALUATION
        ],
    }


# 本机的绝对路径：UNC 路径；Windows 盘符路径；两层以上的 POSIX 路径（紧跟在字母数字、占位符、. ~ $ 后面的是相对
# 路径；紧跟在文字后面、中间没有空格时只认常见的根目录开头的，例如"记录在/mnt/..."）。落在 URL 里的不算；file: 开头的
# 不当 URL。
_LOCAL_PATH = re.compile(
    r"\\\\[^\s\\\"'，。；：、）)]+\\[^\s\"'，。；：、）)]*"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"'，。；：、）)]*"
    r"|(?<![\w<>.~$])/[^\s/\"'，。；：、）)]+/[^\s\"'，。；：、）)]*"
    r"|(?<=\w)/(?:mnt|home|tmp|media|root|Users|var|opt|srv|run|proc|etc|usr)/[^\s\"'，。；：、）)]*"
)
_URL = re.compile(r"(?<![A-Za-z0-9+.-])(?!file:)[A-Za-z][A-Za-z0-9+.-]*://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+")
# 作者写的几段：写下时已经查过（见 annotate），原样写进说明，不做已知目录的替换；只按同一套规矩再过一遍，手改过的
# annotations.json 里的本机路径也进不去。
_AUTHOR_FIELDS = ("purpose", "void", "notes")


def _local_path_matches(text: str) -> list[re.Match]:
    urls = [url.span() for url in _URL.finditer(text)]
    return [match for match in _LOCAL_PATH.finditer(text) if not any(start <= match.start() < end for start, end in urls)]


def local_paths(text: str) -> list[str]:
    """text 里像本机绝对路径的几段。"""
    return [match.group() for match in _local_path_matches(text)]


def _without_local_paths(text: str) -> str:
    pieces, last = [], 0
    for match in _local_path_matches(text):
        pieces += [text[last : match.start()], "<path>"]
        last = match.end()
    return "".join(pieces) + text[last:]


def _public(value: object, places: dict[str, str]) -> object:
    """说明从生成时就按公开文件写：已知的几处本机目录换成占位符，其余的本机绝对路径换成 <path>。"""
    if isinstance(value, str):
        for place in sorted(places, key=len, reverse=True):
            value = value.replace(place, places[place])
        return _without_local_paths(value)
    if isinstance(value, dict):
        return {key: _public(item, places) for key, item in value.items()}
    if isinstance(value, list):
        return [_public(item, places) for item in value]
    return value


def write_run_description(out: Path, state: dict) -> None:
    places = {str(out.resolve()): "<out>", str(REPOSITORY): "<repo>", tempfile.gettempdir(): "<tmp>", str(Path.home()): "$HOME"}
    description = describe_run(out, state)
    public = {key: _public(value, {} if key in _AUTHOR_FIELDS else places) for key, value in description.items()}
    write_json(out / RUN_DESCRIPTION, public)


# ---- 宿主构建 ----


def _build_source(directory: Path) -> dict:
    """构建时写在程序集旁边的 build-source.txt：commit 和有没有没提交的改动。"""
    found: dict = {"commit": None, "dirty": None}
    path = directory / "build-source.txt"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(" ")
            if key == "commit":
                found["commit"] = value
            elif key == "dirty":
                found["dirty"] = value == "true"
    return found


def keep_host_build(out: Path, executable: Path) -> dict:
    """把宿主可执行文件所在的整个目录存进 host-builds/，同一份构建只存一次。构建里有游戏文件时拒绝。"""
    directory = executable.resolve().parent
    if out.resolve().is_relative_to(directory):
        raise RetentionError(f"训练目录在宿主的目录里，宿主构建存不了：{executable}")
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    game = [path.name for path in files if path.name.lower() in GAME_FILE_NAMES or path.suffix.lower() in GAME_FILE_SUFFIXES]
    if game:
        raise RetentionError(f"宿主的目录里有游戏文件（{', '.join(game)}），不存这份构建")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(directory).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little") + relative + path.stat().st_size.to_bytes(8, "little"))
        with open(path, "rb") as file:
            while chunk := file.read(1 << 20):
                digest.update(chunk)
    name = digest.hexdigest()[:16]
    target = out / HOST_BUILDS / name
    if not target.is_dir():
        partial = target.with_name(name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(directory, partial, symlinks=True)
        os.replace(partial, target)
    return {"digest": digest.hexdigest(), "directory": f"{HOST_BUILDS}/{name}", **_build_source(directory)}


# ---- 盘的余量和估算 ----


def _existing(path: Path) -> Path:
    path = path.absolute()
    while not path.exists():
        path = path.parent
    return path


def free_bytes(paths: list[Path]) -> int:
    return min(shutil.disk_usage(_existing(path)).free for path in paths)


def working_free_bytes(out: Path, storage: Storage) -> int:
    """训练目录还能写多少：它所在的盘和另外几处限制它的盘里最小的那个。"""
    return free_bytes([out, *storage.working_disks])


# 实测：128×4、32 台宿主、刚初始化的权重在真宿主上打的 15.6 万模拟步（3,689 局）。对局记录按每局约 800 字节加每步约
# 116 字节长，局变长摊到每步的也降不了多少；每局摘要摊到每步会少很多，这个数偏大。
RECORD_BYTES_PER_STEP = 134
STATE_BYTES_PER_STEP = 9
SUMMARY_BYTES_PER_STEP = 16
# 每批的统计、计步账本、日志，摊到每步都不到 0.1 字节。
OTHER_BYTES_PER_STEP = 1
# 存档里打成 zstd 包之后小了多少倍（同一批对局记录和状态摘要实测）。
RECORD_COMPRESSION = 3.5
STATE_COMPRESSION = 2.6
# 一份检查点、一份权重文件（weights.pt；averaged_weights.pt 只多 1–2 KB，按同样大算）：四档都实测，各在真宿主上
# 从零训到 8 万模拟步（32 台宿主、默认开关，学了 2 批）之后写的那份续训检查点和训练段末的权重文件。
CHECKPOINT_BYTES = {"128x4": 24_181_179, "192x4": 49_176_059, "256x4": 82_822_523, "256x6": 108_129_099}
WEIGHTS_BYTES = {"128x4": 6_041_411, "192x4": 12_290_115, "256x4": 20_701_699, "256x6": 27_027_727}
HOST_BUILD_BYTES = 80_000_000
EVALUATION_GAMES_PER_POINT = DEVELOPMENT_PREFIX * len(ASCENSIONS)  # 开发池前 500 个种子，两个进阶各一遍
# 评测局的数据还没有实测：按一局 1,000 步，每步的决策细节按候选动作的上限、每个分数和概率各 4 字节，加价值头 8 个数估，偏大。
EVALUATION_STEPS_PER_GAME = 1_000
VALUE_BYTES_PER_STEP = 8 * 4
EVALUATION_RESULT_BYTES_PER_GAME = 1_000


def decision_bytes_per_step(candidate_limit: int) -> int:
    """评测局每步的决策细节：每个候选动作的分数和概率各一个 float32（按候选动作的上限补齐），加价值头的 8 个 float32。"""
    return candidate_limit * 2 * 4 + VALUE_BYTES_PER_STEP


def end_pool_reads(kind: str, start: int, target: int) -> list[int]:
    """从累计模拟步 start（不含）走到 target（含）经过的每个评测点上，开发池之外另读的池的种子数（没另读的点是 0）。"""
    points = set(range((start // EVALUATION_INTERVAL + 1) * EVALUATION_INTERVAL, target + 1, EVALUATION_INTERVAL))
    end = run_end(kind)
    if end is not None and start < end <= target:
        points.add(end)
    return [sum(count for pool, count in evaluation_pools(kind, point) if pool != DEVELOPMENT) for point in sorted(points)]


def estimate_run(
    *,
    rate: float,
    network_size: str,
    target_steps: int,
    start_steps: int = 0,
    segment_hours: float = 8.0,
    run_kind: str = RUN_TRIAL,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
) -> dict:
    """估一遍训练（从 start_steps 到 target_steps）要占多少盘，单位字节。

    rate 是训练速率（模拟步/秒）；segment_hours 是一个训练段最长跑多久（训练目录里同时只有一个训练段的大文件）；
    run_kind 定各评测点另读哪些池（探索阶段那一遍的终点读探索池，最终那一遍各段终点和 7.5 亿步读封存池），两个进阶各打一遍。
    candidate_limit 是帧的候选动作个数上限，评测局的决策细节按它补齐。
    archive 是另一块盘上的完整存档，backup 是 Google Drive 上那一份，working 是训练目录里同时要有的。
    """
    if network_size not in CHECKPOINT_BYTES:
        raise RetentionError(f"不认得网络档位 {network_size}，认得的是 {', '.join(CHECKPOINT_BYTES)}")
    steps = target_steps - start_steps
    if rate <= 0 or steps <= 0 or segment_hours <= 0:
        raise RetentionError("训练速率、步数和训练段时长都要是正数")
    hours = steps / rate / 3600
    per_step = RECORD_BYTES_PER_STEP + STATE_BYTES_PER_STEP + SUMMARY_BYTES_PER_STEP + OTHER_BYTES_PER_STEP
    archived_per_step = RECORD_BYTES_PER_STEP / RECORD_COMPRESSION + STATE_BYTES_PER_STEP / STATE_COMPRESSION + SUMMARY_BYTES_PER_STEP + OTHER_BYTES_PER_STEP
    checkpoint, weights = CHECKPOINT_BYTES[network_size], WEIGHTS_BYTES[network_size]
    milestones = math.floor(hours)
    points = target_steps // EVALUATION_INTERVAL - start_steps // EVALUATION_INTERVAL
    evaluation_checkpoints = points + (1 if target_steps % EVALUATION_INTERVAL else 0)
    reads = end_pool_reads(run_kind, start_steps, target_steps)
    games = evaluation_checkpoints * EVALUATION_GAMES_PER_POINT + 2 * sum(reads)
    decision = decision_bytes_per_step(candidate_limit)
    per_game = EVALUATION_STEPS_PER_GAME * (RECORD_BYTES_PER_STEP + STATE_BYTES_PER_STEP + decision)
    archived_per_game = EVALUATION_STEPS_PER_GAME * (RECORD_BYTES_PER_STEP / RECORD_COMPRESSION + STATE_BYTES_PER_STEP / STATE_COMPRESSION + decision)
    segments = math.ceil(hours / segment_hours)
    segment_steps = min(steps, segment_hours * 3600 * rate)
    archive = (
        steps * archived_per_step
        + (RESUME_KEPT + milestones + evaluation_checkpoints) * checkpoint
        + segments * 2 * weights
        + games * archived_per_game
        + HOST_BUILD_BYTES
    )
    backup = steps * (SUMMARY_BYTES_PER_STEP + OTHER_BYTES_PER_STEP) + (math.floor(hours / 24) + 1) * checkpoint + games * EVALUATION_RESULT_BYTES_PER_GAME
    # 训练目录里同时有的：一个训练段的全部、留着的检查点（最近 3 份续训检查点、最新的一份、全部评测检查点）、宿主构建、
    # 最大的一次评测的数据。
    working = (
        segment_steps * per_step
        + (RESUME_KEPT + 1 + evaluation_checkpoints) * checkpoint
        + 2 * weights
        + HOST_BUILD_BYTES
        + (EVALUATION_GAMES_PER_POINT + 2 * max(reads, default=0)) * per_game
    )
    return {
        "rate": rate,
        "run_kind": run_kind,
        "network_size": network_size,
        "start_steps": start_steps,
        "target_steps": target_steps,
        "training_hours": hours,
        "segments": segments,
        "milestone_checkpoints": milestones,
        "evaluation_checkpoints": evaluation_checkpoints,
        "evaluation_games": games,
        "archive_bytes": int(archive),
        "backup_bytes": int(backup),
        "working_bytes": int(working),
    }


def space_shortfalls(estimate: dict, out: Path, storage: Storage) -> list[str]:
    """估算放不下的地方，一处一句；放得下是空的。Google Drive 的配额从这里看不到，不比。

    存档的目录和训练目录（或者另外几处限制它的盘）在同一块盘上（st_dev 相同，例如 Colab 运行时的 /content）时，那块盘
    要放下两样合起来的，同一份余量不算两遍。"""
    short = []
    working_paths = [out, *storage.working_disks]
    shared = False
    if storage.archive is not None:
        archive_device = os.stat(_existing(storage.archive)).st_dev
        apart = [path for path in working_paths if os.stat(_existing(path)).st_dev != archive_device]
        shared = len(apart) < len(working_paths)
        working_paths = apart
    if working_paths:
        working = free_bytes(working_paths)
        if estimate["working_bytes"] > working:
            short.append(f"训练目录要 {estimate['working_bytes'] / 2**30:.1f} GiB，只剩 {working / 2**30:.1f} GiB")
    if storage.archive is not None:
        archive = free_bytes([storage.archive]) - ARCHIVE_MARGIN_BYTES
        needed = estimate["archive_bytes"] + (estimate["working_bytes"] if shared else 0)
        if needed > archive and shared:
            short.append(
                f"存档和训练目录在同一块盘上，合起来要 {needed / 2**30:.1f} GiB（存档 {estimate['archive_bytes'] / 2**30:.1f}、"
                f"训练目录 {estimate['working_bytes'] / 2**30:.1f}），只剩 {max(0, archive) / 2**30:.1f} GiB（另留 1 GiB）"
            )
        elif needed > archive:
            short.append(f"另一块盘要 {estimate['archive_bytes'] / 2**30:.1f} GiB，只剩 {max(0, archive) / 2**30:.1f} GiB（另留 1 GiB）")
    return short


# ---- 拷文件 ----

_WINDOWS_PATH = re.compile(r"[A-Za-z]:[\\/]")


def is_windows_path(value: str) -> bool:
    return _WINDOWS_PATH.match(value) is not None


def _join(base: str, relative: str) -> str:
    if is_windows_path(base):
        return base.rstrip("\\/") + "\\" + relative.replace("/", "\\")
    return str(Path(base) / relative)


def _windows_path(path: Path) -> str:
    try:
        return subprocess.run(["wslpath", "-w", str(path.resolve())], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise BackupError(f"换不成 Windows 路径（要在 WSL 里）：{path}") from error


def _robocopy(source: Path, destination: str, names: list[str] | None) -> None:
    """经 Windows 一侧的 robocopy 拷：names 是 None 时整个目录树，否则这个目录里的这几个文件。只加和更新，不删。"""
    batches = [None] if names is None else [names[index : index + 40] for index in range(0, len(names), 40)]
    for batch in batches:
        command = ["robocopy.exe", _windows_path(source), destination, *(["/E"] if batch is None else batch)]
        command += ["/R:2", "/W:5", "/NP", "/NJH", "/NJS", "/NFL", "/NDL"]
        try:
            done = subprocess.run(command, capture_output=True, cwd="/")
        except OSError as error:
            raise BackupError(f"起不了 robocopy.exe（WSL 要能调 Windows 程序）：{error}") from error
        # robocopy 的退出码 0–7 都是成功（拷了、不用拷、有多出来的文件），8 起是失败。
        if done.returncode >= 8:
            output = (done.stdout + done.stderr).decode("utf-8", errors="replace").strip()
            raise BackupError(f"robocopy 拷到 {destination} 失败，退出码 {done.returncode}：{output[-500:]}")


# PowerShell 里单引号字符串的引号：ASCII 的和几种弯引号都算，写在字符串里要各自写两遍。
_POWERSHELL_QUOTES = "'\u2018\u2019\u201a\u201b"


def _powershell_literal(text: str) -> str:
    return "".join(character * 2 if character in _POWERSHELL_QUOTES else character for character in text)


def _remove(target: str, *, required: bool = False) -> None:
    """删掉一个文件。required 为真时文件得在，不在抛 BackupError；否则不在就算了。"""
    if not is_windows_path(target):
        if required and not Path(target).is_file():
            raise BackupError(f"{target} 不在")
        Path(target).unlink(missing_ok=True)
        return
    literal = _powershell_literal(target)
    missing = "exit 3" if required else ""
    script = f"if (Test-Path -LiteralPath '{literal}') {{ Remove-Item -LiteralPath '{literal}' -ErrorAction Stop }} else {{ {missing} }}"
    done = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True, cwd="/")
    if done.returncode == 3 and required:
        raise BackupError(f"{target} 不在")
    if done.returncode != 0:
        raise BackupError(f"删不掉 {target}：{(done.stdout + done.stderr).decode('utf-8', errors='replace').strip()}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def _keeps_subsecond_times(directory: Path) -> bool:
    """这个目录所在的盘记不记得住不到一秒的修改时刻：建一个探测文件设一下再读回来。"""
    directory.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=directory, prefix=".mtime-probe-")
    os.close(handle)
    try:
        os.utime(name, ns=(1_000_123_456_789, 1_000_123_456_789))
        return os.stat(name).st_mtime_ns % 1_000_000_000 != 0
    finally:
        os.unlink(name)


def _unchanged(source: os.stat_result, destination: Path, subsecond: bool) -> bool:
    """目标已有同样大小、同样修改时刻的文件（拷的时候原样设过修改时刻）。目标盘只记到整秒（FAT 一类记到 2 秒）时，差不出
    2 秒就算相同。"""
    try:
        target = destination.stat()
    except FileNotFoundError:
        return False
    tolerance = 1_000 if subsecond else 2_000_000_000
    return target.st_size == source.st_size and abs(target.st_mtime_ns - source.st_mtime_ns) <= tolerance


def _copy_file(source: Path, destination: Path, *, verify: bool) -> None:
    """verify 是存档的那一份：先落盘再改成正式的名字，读回来核对。它所在的目录由调用的一方同步。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + PARTIAL_SUFFIX)
    shutil.copyfile(source, partial)
    status = source.stat()
    os.utime(partial, ns=(status.st_atime_ns, status.st_mtime_ns))
    if verify:
        with open(partial, "rb") as file:
            os.fsync(file.fileno())
    os.replace(partial, destination)
    if verify and _sha256(source) != _sha256(destination):
        raise RetentionError(f"拷到 {destination} 的内容和原来的不一样")


def copy_tree(source: Path, destination: str) -> None:
    """把整个目录树拷到 destination 下：只加和更新，目标里多出来的不删。"""
    if is_windows_path(destination):
        _robocopy(source, destination, None)
        return
    subsecond = _keeps_subsecond_times(Path(destination))
    for path in sorted(source.rglob("*")):
        if path.is_file():
            target = Path(destination) / path.relative_to(source)
            if not _unchanged(path.stat(), target, subsecond):
                _copy_file(path, target, verify=False)


def copy_files(source: Path, destination: str, relatives: list[str]) -> None:
    """把 source 下的这几个文件按同样的相对位置拷到 destination 下。"""
    if is_windows_path(destination):
        groups: dict[str, list[str]] = {}
        for relative in relatives:
            groups.setdefault(str(PurePosixPath(relative).parent), []).append(PurePosixPath(relative).name)
        for parent, names in sorted(groups.items()):
            _robocopy(source / parent, destination if parent == "." else _join(destination, parent), names)
        return
    subsecond = _keeps_subsecond_times(Path(destination))
    for relative in relatives:
        path = source / relative
        target = Path(destination) / relative
        if not _unchanged(path.stat(), target, subsecond):
            _copy_file(path, target, verify=False)


class _HashingWriter:
    def __init__(self, file) -> None:
        self.file = file
        self.digest = hashlib.sha256()

    def write(self, data: bytes) -> int:
        self.digest.update(data)
        return self.file.write(data)


def _plain_owner(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def _directory_contents(directory: Path) -> tuple[list[Path], int, str]:
    """目录里的文件（排好序）、合计字节、文件清单的摘要（相对路径、大小、修改时刻）。清单变了，就有还没打进包的东西。
    写到一半的临时文件（宿主写半截对局记录时先写的 .tmp）不算：它们不是写完的文件，不进包。"""
    files = sorted(path for path in directory.rglob("*") if path.is_file() and not path.name.endswith(PARTIAL_SUFFIX))
    digest = hashlib.sha256()
    size = 0
    for path in files:
        status = path.stat()
        size += status.st_size
        digest.update(f"{path.relative_to(directory).as_posix()}\0{status.st_size}\0{status.st_mtime_ns}\n".encode())
    return files, size, digest.hexdigest()


def _in_pack(state: dict, relative: str, listing: str, destination: Path) -> bool:
    """这个目录现在的内容就是另一块盘上一个还在的包里打的那些。"""
    packed = state["packed"].get(relative)
    return packed is not None and packed["listing"] == listing and (destination / packed["tar"]).is_file()


def _still_in_directory(directory: Path, entry: dict, tar: str, listing: str) -> bool:
    """一个不在了的包里的文件都还在训练目录的这个目录里（这次整个目录另打一个包）：包里记了文件名的按名字看；没记的，只有
    它是这份内容最新的那个包、目录的文件清单和打它时一样才算。"""
    member = (entry.get("members") or {}).get(tar)
    if member is not None:
        return all((directory / name).is_file() for name in member["files"])
    return tar == entry["tar"] and entry["listing"] == listing


def _account_for_packs(out: Path, destination: Path, state: dict, bulks: list[tuple[str, list[Path], int, str]], carried: list[str]) -> None:
    """归档索引列着的包都要在另一块盘上，或者这次从训练目录照原名拷过去（训练目录是从完整副本放回来的）。不在的包里的
    文件都还在训练目录里、这次另打进新包的，从索引里去掉那个包名。剩下的就是换了一块没有它们的盘：不补，抛 RetentionError
    列出这块盘上缺的全部包，什么都不拷。"""
    listings = {relative: listing for relative, _, _, listing in bulks}
    absent: list[str] = []
    healed: dict[str, list[str]] = {}
    lost = False
    for relative, entry in state["packed"].items():
        for tar in entry["tars"]:
            if (destination / tar).is_file():
                continue
            absent.append(tar)
            if tar in carried:
                continue
            if relative in listings and _still_in_directory(out / relative, entry, tar, listings[relative]):
                healed.setdefault(relative, []).append(tar)
            else:
                lost = True
    if lost:
        raise RetentionError(
            f"存档的目录 {destination} 上没有归档索引列着的 {len(absent)} 个包：{'、'.join(sorted(absent))}。换了存档盘时，先把原来那块盘"
            "（或外置硬盘上的完整副本）上这一遍的目录整个拷过去，再归档"
        )
    for relative, tars in healed.items():
        entry = state["packed"][relative]
        entry["tars"] = [tar for tar in entry["tars"] if tar not in tars]
        if "members" in entry:
            entry["members"] = {tar: member for tar, member in entry["members"].items() if tar not in tars}


# ---- 归档 ----


def _bulk(relative: PurePosixPath) -> bool:
    """要打包的目录：一个文件一局的那几种，以及 host-builds/ 下的每一份构建。"""
    if relative.parts[0] == HOST_BUILDS:
        return len(relative.parts) == 2
    return relative.name in BULK_DIRECTORIES


def _moved_into_history(relative: str, packs: set[str]) -> bool:
    """训练目录里这个文件是存档自己的包，随评测结果改名进了历史目录（训练目录是从存档放回来的，之后重评过）：把历史目录名
    换回结果目录名，就是归档索引里的一个包名。存档里它还在原来的名字下，归档索引的历史项也按原来的名字找它。"""
    parts = PurePosixPath(relative).parts
    if len(parts) < 3 or parts[0] != EVALUATIONS or HISTORY_SEPARATOR not in parts[1]:
        return False
    return PurePosixPath(parts[0], parts[1].split(HISTORY_SEPARATOR, 1)[0], *parts[2:]).as_posix() in packs


def _plan(out: Path, destination: Path, state: dict) -> tuple[list[str], list[tuple[str, list[Path], int, str]], list[str]]:
    """这次要拷的：单个的文件（新的或改过的），要打包的目录（新的、里面变了的、包不在另一块盘上了的），以及训练目录里
    另一块盘上还没有的存档自己的包。训练目录是从存档放回来的时候，里面有存档自己的包：它们按归档索引是存档的包，不当作
    单个文件拷、不记进 copied；归档到一块没有它们的盘（例如换了新盘）时照原名拷过去，索引列着的包都在那块盘上。重评之后
    随结果目录改名进了历史目录的那些，按改名前的名字认，也不当作单个文件拷。"""
    packs = {name for names in state["pack_names"].values() for name in names} | {tar for entry in state["packed"].values() for tar in entry["tars"]}
    files: list[str] = []
    carried: list[str] = []
    bulks: list[tuple[str, list[Path], int, str]] = []
    for directory, names, filenames in os.walk(out):
        here = PurePosixPath(Path(directory).relative_to(out).as_posix())
        for name in list(names):
            relative = here / name
            if name.endswith(".partial"):
                names.remove(name)
            elif _bulk(relative):
                names.remove(name)
                members, size, listing = _directory_contents(out / relative)
                if members and not _in_pack(state, str(relative), listing, destination):
                    bulks.append((str(relative), members, size, listing))
        for name in filenames:
            relative = str(here / name)
            if name.endswith(PARTIAL_SUFFIX) or relative == ARCHIVE_STATE:
                continue
            if relative in packs:
                if not (destination / relative).is_file():
                    carried.append(relative)
                continue
            if _moved_into_history(relative, packs):
                continue
            status = (out / relative).stat()
            if state["copied"].get(relative) != [status.st_size, status.st_mtime_ns] or not (destination / relative).exists():
                files.append(relative)
    return sorted(files), bulks, sorted(carried)


def _pack_sequence(relative: str, name: str) -> int | None:
    """name 是 relative 这个路径的包名时的序号：<路径>.tar.zst 是 1，<路径>.<n>.tar.zst 是 n；别的名字是 None。"""
    stem = name.removesuffix(".tar.zst")
    if stem == name:
        return None
    if stem == relative:
        return 1
    path, _, number = stem.rpartition(".")
    return int(number) if path == relative and number.isascii() and number.isdigit() else None


def _pulled_packs(destination: Path) -> dict[str, list[str]]:
    """暂存区里已经拉走的包名（见 PULLED_PACKS），按它可能属于的路径分开；没有这个文件就是一个都没有。读不了、不是一列
    包名（有一项不是存档目录里的相对路径 <路径>.tar.zst 或 <路径>.<n>.tar.zst）时抛 RetentionError：当成没有，就可能用
    拉走过的名字打新包。"""
    path = destination / PULLED_PACKS
    try:
        names = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise RetentionError(f"暂存区里已经拉走的包名 {path} 读不了：{error}") from error
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise RetentionError(f"暂存区里已经拉走的包名 {path} 不是一列包名")
    by_path: dict[str, list[str]] = {}
    for name in names:
        stem = name.removesuffix(".tar.zst")
        # <路径>.<n>.tar.zst 也可能是名字带 .<n> 的路径的第一个包：两个路径下都算。
        owners = [candidate for candidate in {stem, stem.rpartition(".")[0]} if candidate and _pack_sequence(candidate, name) is not None]
        if not owners or any(part in ("", ".", "..") for part in name.split("/")):
            raise RetentionError(f"暂存区里已经拉走的包名 {path} 里有一项不是包名：{name!r}")
        for candidate in owners:
            by_path.setdefault(candidate, []).append(name)
    return by_path


def _pack(out: Path, relative: str, members: list[Path], size: int, listing: str, destination: Path, state: dict, pulled: list[str]) -> None:
    """把训练目录里的一个目录打成一个 zstd 压缩的 tar，写到另一块盘上，读回来核对。目录里又多了东西、或者包不在了时
    另打一个；这个路径打过包就带序号，序号接在这个路径用过的包名个数和其中最大的序号两者里大的那个之后（中间可以空号；
    搬进历史目录的路径记着的是原路径的包名，个数照算），不用这个路径用过的任何名字，不覆盖已有的包。
    pulled 是暂存区里这个路径已经拉走的包名：索引不知道的记进 pack_names，也不再用。评测结果下的目录另记每个包里的
    文件名和打包时刻（members）：同一组重评时每局文件的名字不变，Colab 控制端换会话时按打包时刻分清包里的是哪一次评测
    的，逐组核对评完的组的每局文件都进了存档。"""
    packed_at = time.time()
    packed = state["packed"].get(relative)
    tars = packed["tars"] if packed else []
    used = state["pack_names"].setdefault(relative, list(tars))
    used.extend(sorted(name for name in set(pulled) if name not in used))
    last = max([len(used), *(sequence for sequence in (_pack_sequence(relative, name) for name in used) if sequence is not None)])
    name = f"{relative}.tar.zst" if not last else f"{relative}.{last + 1}.tar.zst"
    target = destination / name
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + PARTIAL_SUFFIX)
    source = out / relative
    with open(partial, "wb") as file:
        writer = _HashingWriter(file)
        with tarfile.open(fileobj=writer, mode="w|zst", format=tarfile.PAX_FORMAT) as archive:
            for path in members:
                archive.add(path, arcname=(PurePosixPath(source.name) / path.relative_to(source).as_posix()).as_posix(), recursive=False, filter=_plain_owner)
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, target)
    if _sha256(target) != writer.digest.hexdigest():
        raise RetentionError(f"打到 {target} 的包读回来和写下的不一样")
    used.append(name)
    entry = {"files": len(members), "bytes": size, "listing": listing, "tar": name, "tars": [*tars, name]}
    if PurePosixPath(relative).parts[0] == EVALUATIONS:
        files = [path.relative_to(source).as_posix() for path in members]
        entry["members"] = {**(packed or {}).get("members", {}), name: {"packed_at": packed_at, "files": files}}
    state["packed"][relative] = entry


def _claim(destination: Path, first: dict) -> None:
    """另一块盘上同一个流名的目录要是同一遍的：比第一个训练段的开始时刻。"""
    existing = destination / "segment-0001" / SEGMENT_RECORD
    if existing.exists():
        theirs = json.loads(existing.read_text(encoding="utf-8"))
        if theirs.get("started_at") != first.get("started_at"):
            raise RetentionError(f"另一块盘上已经有流名 {first.get('stream')} 的另一遍（{destination}）；流名每一遍都要不同")


def _archived(state: dict, relative: str, path: Path) -> bool:
    status = path.stat()
    return state["copied"].get(relative) == [status.st_size, status.st_mtime_ns]


def _packed(state: dict, relative: str, directory: Path, destination: Path) -> bool:
    """这个目录的内容都已经打进另一块盘上还在的包里（空目录没什么要打的）。"""
    members, _, listing = _directory_contents(directory)
    return not members or _in_pack(state, relative, listing, destination)


def move_results(out: Path, source: Path, target: Path) -> None:
    """把训练目录里的一个评测结果目录整个改名成 target（target 要还不在）。

    归档索引里 source 下各目录现在这份内容打的包（可能已从训练目录清掉）整项改记到 target 名下：从 target 按归档索引找得到
    它们，source 名下不再有，之后 source 路径下的新内容另打新包。包名按路径记在 pack_names 里，source 路径用过的包名留着
    （升级前的索引没记 pack_names，就按搬走的包补上），新包接着编号，不覆盖已有的包。source 下拷进存档的单个文件下次归档时
    从存档里删掉（它们随 target 另拷一份）：存档里的 source 目录和训练目录里的一样，不留旧结果。"""
    if target.exists():
        raise RetentionError(f"{target} 已经在了：不覆盖")
    path = out / ARCHIVE_STATE
    before = path.read_bytes() if path.exists() else None
    state = read_state(out)
    prefix = f"{source.relative_to(out).as_posix()}/"
    base = target.relative_to(out).as_posix()
    for relative in [relative for relative in state["packed"] if relative.startswith(prefix)]:
        entry = state["packed"].pop(relative)
        state["pack_names"].setdefault(relative, list(entry["tars"]))
        state["packed"][f"{base}/{relative[len(prefix):]}"] = entry
    for relative in [relative for relative in state["copied"] if relative.startswith(prefix)]:
        del state["copied"][relative]
        state["stale"].append(relative)
    # 先记索引再改名：中途被杀，索引里多几项对不上目录的，不丢找包的路。改名出错时索引放回原样：重试另取的历史目录名下
    # 按索引找得到包，不挂在没建成的那个名字下。
    write_state(out, state)
    try:
        os.rename(source, target)
    except OSError:
        if before is None:
            path.unlink(missing_ok=True)
        else:
            write_state(out, json.loads(before))
        raise
    sync_directory(target.parent)


def _overlaps(first: Path, second: Path) -> bool:
    first, second = first.resolve(), second.resolve()
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)


def _sync_directories(directories: set[Path]) -> None:
    """这几个目录连同往上的每一层各同步一次：新建的目录（连同这次才建的存档的根和它上面几层）、改了名字的文件都落了盘，
    才能清训练目录。"""
    chain: set[Path] = set()
    for directory in directories:
        directory = directory.absolute()
        while directory not in chain:
            chain.add(directory)
            directory = directory.parent
    for directory in sorted(chain, key=lambda path: len(path.parts), reverse=True):
        sync_directory(directory)


def _prune(out: Path, state: dict, accounted: list[int], destination: Path) -> list[str]:
    """归档核对过之后，训练目录里只留续训和接着评要用的。清掉的：收完账的训练段里除记录和曲线计数以外的东西，
    除最新的一份以外的里程碑检查点，评测目录里一个文件一局的那几种。续训检查点、评测检查点、评测结果、宿主构建不动。"""
    removed: list[str] = []
    for segment in accounted:
        directory = segment_directory(out, segment)
        for child in sorted(directory.iterdir()):
            relative = child.relative_to(out).as_posix()
            if child.name in (SEGMENT_RECORD, SEGMENT_CURVE):
                continue
            if child.is_dir():
                if _bulk(PurePosixPath(relative)) and _packed(state, relative, child, destination):
                    shutil.rmtree(child)
                    removed.append(relative)
            elif _archived(state, relative, child):
                child.unlink()
                removed.append(relative)
    found = list_checkpoints(out / CHECKPOINTS_DIRECTORY)
    for _, kind, path in found[:-1]:
        relative = path.relative_to(out).as_posix()
        if kind == KIND_MILESTONE and _archived(state, relative, path):
            path.unlink()
            removed.append(relative)
    evaluations = out / EVALUATIONS
    if evaluations.is_dir():
        for directory in sorted(path for path in evaluations.rglob("*") if path.is_dir() and path.name in BULK_DIRECTORIES):
            relative = directory.relative_to(out).as_posix()
            if _packed(state, relative, directory, destination):
                shutil.rmtree(directory)
                removed.append(relative)
    return removed


def _roll_resume_checkpoints(out: Path, destination: Path, state: dict) -> None:
    """续训检查点在存档里也只留训练目录里还有的那几份：比它们都旧的删掉。训练目录里一份都没有时不删。"""
    kept = [sequence for sequence, kind, _ in list_checkpoints(out / CHECKPOINTS_DIRECTORY) if kind == KIND_RESUME]
    if not kept:
        return
    for sequence, kind, path in list_checkpoints(destination / CHECKPOINTS_DIRECTORY):
        if kind == KIND_RESUME and sequence < min(kept):
            path.unlink()
            state["copied"].pop(f"{CHECKPOINTS_DIRECTORY}/{path.name}", None)


def backup_selection(destination: Path, state: dict) -> list[str]:
    """往 Google Drive 放的：各遍的说明、意外中断的记录、曲线数字、作者给的几项、正式训练用的那一轮资格；每个训练段的
    记录、每局摘要、每批的统计、曲线的计数；评测结果（一个文件一局的那几种打的包不放）；累计训练时间每 24 小时的里程碑
    检查点和末尾的一份。"""
    chosen = [name for name in (RUN_DESCRIPTION, INTERRUPTIONS_FILE, CURVES_FILE, ANNOTATIONS_FILE, ROUND_FILE) if (destination / name).is_file()]
    for directory in sorted(path for path in destination.iterdir() if _SEGMENT.fullmatch(path.name)):
        for name in (SEGMENT_RECORD, SUMMARIES_FILE, BATCHES_FILE, SEGMENT_CURVE):
            if (directory / name).is_file():
                chosen.append(f"{directory.name}/{name}")
    if (destination / EVALUATIONS).is_dir():
        for path in sorted((destination / EVALUATIONS).rglob("*")):
            if path.is_file() and not _BULK_TAR.fullmatch(path.name) and not path.name.endswith(PARTIAL_SUFFIX):
                chosen.append(path.relative_to(destination).as_posix())
    for name in backup_checkpoints(state["checkpoints"]):
        if (destination / CHECKPOINTS_DIRECTORY / name).is_file():
            chosen.append(f"{CHECKPOINTS_DIRECTORY}/{name}")
    return chosen


def _backup_run(destination: Path, backup: str, stream: str, state: dict) -> None:
    target = _join(backup, f"runs/{stream}")
    if not is_windows_path(target):
        Path(target).mkdir(parents=True, exist_ok=True)
    selection = backup_selection(destination, state)
    copy_files(destination, target, selection)
    checkpoints = [relative for relative in selection if relative.startswith(f"{CHECKPOINTS_DIRECTORY}/")]
    tail = checkpoints[-1].split("/", 1)[1] if checkpoints else None
    previous = state["backup_tail"]
    # 末尾的那一份换了：上一份不是每 24 小时的那种就从备份里删掉，备份里只留一份末尾的。
    if previous and previous != tail and f"{CHECKPOINTS_DIRECTORY}/{previous}" not in selection:
        _remove(_join(target, f"{CHECKPOINTS_DIRECTORY}/{previous}"))
    state["backup_tail"] = tail


def backup_lockstep(storage: Storage) -> None:
    """对拍记录和比对结果整个目录放一份到备份目录的 lockstep/ 下。只加和更新，不删。"""
    if storage.lockstep is None or storage.backup is None:
        raise BackupError(f"要设 {LOCKSTEP_VARIABLE} 和 {BACKUP_VARIABLE}")
    if not storage.lockstep.is_dir():
        raise BackupError(f"对拍记录的目录不在：{storage.lockstep}")
    copy_tree(storage.lockstep, _join(storage.backup, "lockstep"))


def _present(path: Path) -> bool:
    """这个文件在不在；查不了（不是"不在"的那种错）时抛 OSError，不当成不在。"""
    try:
        path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def probe_backup(storage: Storage, stream: str) -> None:
    """这一遍的备份配通了没有：备份目录是绝对路径（Windows 路径带盘符）；往这一遍备份要写的 runs/<流名>/ 和写检查点的
    runs/<流名>/checkpoints/（轮换时删旧检查点的地方）下各试写一个小文件，走和备份同一条路（Windows 路径经 robocopy），
    确认写下了；写进 checkpoints/ 的那个不能在另一块盘上存档里任何一条流的 runs/*/checkpoints/ 下冒出来，冒出来就是
    两处其实是同一个目录（不管经哪个方向的链接、挂载还是目录联接），轮换备份会删掉存档里的检查点。查不了存档那一侧
    也不算过。最后都删掉。有一样不成抛 BackupError 或 OSError。"""
    backup = storage.backup
    if backup is None or storage.archive is None:
        raise BackupError(f"要设 {ARCHIVE_VARIABLE} 和 {BACKUP_VARIABLE}")
    if not is_windows_path(backup) and not Path(backup).is_absolute():
        raise BackupError(f"备份目录要是 WSL 里的绝对路径或者带盘符的 Windows 路径：{backup}")
    run = _join(backup, f"runs/{stream}")
    targets = (run, _join(run, CHECKPOINTS_DIRECTORY))
    name = f".neowmind-probe-{secrets.token_hex(8)}"
    written: list[str] = []
    try:
        with tempfile.TemporaryDirectory(prefix="neowmind-probe-") as scratch:
            (Path(scratch) / name).write_bytes(b"probe\n")
            for target in targets:
                try:
                    copy_files(Path(scratch), target, [name])
                except OSError as error:
                    raise BackupError(f"往 {target} 写不进：{error}") from error
                written.append(target)
        # 存档里每条流都查，查不了就抛（不像 glob 那样当成没有）。
        runs = storage.archive / "runs"
        streams = [entry.name for entry in os.scandir(runs)] if _present(runs) else []
        shared = [path for each in streams if _present(path := runs / each / CHECKPOINTS_DIRECTORY / name)]
    finally:
        for target in written:
            try:
                _remove(_join(target, name), required=True)
            except OSError as error:
                raise BackupError(f"删不掉试写的 {_join(target, name)}：{error}") from error
    if shared:
        raise BackupError(f"往 {targets[1]} 试写的文件在另一块盘上的存档里冒出来了（{shared[0]}）：两处是同一个目录，备份要是另一份")


def copy_to_external(storage: Storage, destination: str) -> None:
    """外置硬盘接上时手动执行：另一块盘上的完整存档整个拷过去，对拍记录拷到它下面的 lockstep/。只加和更新；各遍归档时从
    存档里删掉的单个文件（改了名的评测结果的旧拷贝，见各遍 archive.json 的 removed），外置硬盘上也先删掉。"""
    if storage.archive is None or not storage.archive.is_dir():
        raise RetentionError(f"要设 {ARCHIVE_VARIABLE}，并且那个目录在")
    for path in sorted(storage.archive.glob(f"runs/*/{ARCHIVE_STATE}")):
        run = path.parent.relative_to(storage.archive).as_posix()
        for relative in json.loads(path.read_text(encoding="utf-8")).get("removed", []):
            _remove(_join(destination, f"{run}/{relative}"))
    copy_tree(storage.archive, destination)
    if storage.lockstep is not None:
        copy_tree(storage.lockstep, _join(destination, "lockstep"))


def archive_run(out: Path, storage: Storage) -> dict:
    """一遍训练的归档，训练段之间做（训练和评测都没在跑）。

    1. 新的检查点进索引；收完账的训练段算好它的曲线计数；重写曲线数字和各遍的说明。
    2. 没设另一块盘就到此为止。设了：训练目录里新的和改过的文件拷到 <另一块盘>/runs/<流名>/ 下，一个文件一局的目录
       各打成一个 zstd 压缩的 tar，都读回来核对；放不下时一样都不拷、什么都不删。
    3. 设了备份目录：小而补不回来的部分放一份；没放成只记下，下次再放。设了对拍记录的目录也放一份。
    4. 训练目录里清掉已经核对过的大件，只留续训和接着评要用的。
    """
    state = read_state(out)
    index_checkpoints(out, state)
    interruptions = {entry["segment"]: entry for entry in read_interruptions(out)}
    accounted = accounted_segments(out)
    for segment in accounted:
        directory = segment_directory(out, segment)
        if not (directory / SEGMENT_CURVE).exists() and (directory / SUMMARIES_FILE).exists():
            write_json(directory / SEGMENT_CURVE, segment_curve(directory / SUMMARIES_FILE, _segment_bound(interruptions.get(segment))))
    write_curves(out)
    write_run_description(out, state)
    report: dict = {"at": _now(), "archived": False, "backup": None, "lockstep_backup": None, "pruned": []}
    numbers = segment_numbers(out)
    if storage.archive is None or not numbers:
        state["last_archive"] = report
        write_state(out, state)
        return report
    first = read_record(out, numbers[0])
    if first is None or not first.get("stream"):
        raise RetentionError("第一个训练段没有记录，认不出这是哪一遍")
    stream = check_stream_name(first["stream"])
    destination = storage.archive / "runs" / stream
    if _overlaps(destination, out):
        raise RetentionError(f"存档的目录 {destination} 和训练目录 {out} 是同一处或者套在一起")
    _claim(destination, first)
    files, bulks, carried = _plan(out, destination, state)
    if storage.staging:
        pulled = _pulled_packs(destination)
    else:
        pulled = {}
        _account_for_packs(out, destination, state, bulks, carried)
    needed = sum((out / relative).stat().st_size for relative in [*files, *carried]) + sum(size for _, _, size, _ in bulks)
    available = free_bytes([destination]) - ARCHIVE_MARGIN_BYTES
    if needed > available:
        raise RetentionError(f"另一块盘放不下：这次要拷 {needed / 2**30:.2f} GiB，只剩 {max(0, available) / 2**30:.2f} GiB（另留 1 GiB）")
    # 改了名的评测结果（见 move_results）在存档里的旧拷贝：新的那份（历史目录下的）先拷完，才删旧的、盖掉同名的。中途出错时
    # 上一份已发布的索引指着的那几个文件还在原处，或者已经拷到了历史目录下。删掉、这次又没拷回来的记进 removed。
    stale = set(state["stale"])
    for relative in sorted(files, key=lambda relative: relative in stale):
        _copy_file(out / relative, destination / relative, verify=True)
        status = (out / relative).stat()
        state["copied"][relative] = [status.st_size, status.st_mtime_ns]
    for relative in carried:
        _copy_file(out / relative, destination / relative, verify=True)
    for relative, members, size, listing in bulks:
        _pack(out, relative, members, size, listing, destination, state, pulled.get(relative, []))
    for relative in sorted(stale - set(files)):
        (destination / relative).unlink(missing_ok=True)
    state["removed"] = sorted((set(state["removed"]) | stale) - set(files))
    state["stale"] = []
    _roll_resume_checkpoints(out, destination, state)
    written = {(destination / relative).parent for relative in [*files, *carried]} | {(destination / relative).parent for relative, *_ in bulks}
    _sync_directories(written | {destination})
    report["archived"] = True
    write_state(out, state)
    if storage.backup is not None:
        try:
            _backup_run(destination, storage.backup, stream, state)
            report["backup"] = "ok"
        except (BackupError, OSError) as error:
            report["backup"] = str(error)
        if storage.lockstep is not None:
            try:
                backup_lockstep(storage)
                report["lockstep_backup"] = "ok"
            except (BackupError, OSError) as error:
                report["lockstep_backup"] = str(error)
    report["pruned"] = _prune(out, state, accounted, destination)
    state["last_archive"] = report
    write_state(out, state)
    _copy_file(out / ARCHIVE_STATE, destination / ARCHIVE_STATE, verify=True)
    return report


# ---- 命令行 ----


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="一遍训练留下的东西：归档、备份、作者给的几项、盘占用的估算")
    commands = parser.add_subparsers(dest="command", required=True)
    archive = commands.add_parser("archive", help="归档一遍训练（训练段结束时主控自己会做；评测之后或者补做时手动执行）")
    archive.add_argument("--out", type=Path, required=True, help="这一遍的输出目录")
    note = commands.add_parser("annotate", help="记下这一遍的用途、是否作废及原因、作者的判断，并重写各遍的说明")
    note.add_argument("--out", type=Path, required=True)
    note.add_argument("--purpose", help="这一遍的用途")
    note.add_argument("--void", metavar="REASON", help="这一遍作废，原因")
    note.add_argument("--note", help="追加一条作者的判断，例如中途换了代码算不算作废、为什么")
    estimate = commands.add_parser("estimate", help="估一遍训练要占多少盘，和设了的几处地方的余量比")
    estimate.add_argument("--rate", type=float, required=True, help="训练速率，模拟步/秒")
    estimate.add_argument("--network", required=True, help="网络档位")
    estimate.add_argument("--target-steps", type=int, required=True)
    estimate.add_argument("--start-steps", type=int, default=0)
    estimate.add_argument("--segment-hours", type=float, default=8.0, help="一个训练段最长跑多久")
    estimate.add_argument(
        "--run-kind", choices=RUN_KINDS, default=RUN_TRIAL, help="运行类型：定各评测点另读哪些池（探索阶段的终点、最终那一遍各段终点和 7.5 亿步）"
    )
    estimate.add_argument(
        "--candidate-limit", type=int, default=DEFAULT_CANDIDATE_LIMIT, help="帧的候选动作个数上限（定数清单里的）：评测局的决策细节按它补齐"
    )
    estimate.add_argument("--out", type=Path, default=Path("."), help="训练目录要放在哪（只用来看余量）")
    external = commands.add_parser("external", help="外置硬盘接上时：另一块盘上的完整存档和对拍记录整个拷过去")
    external.add_argument("destination", help="外置硬盘上的目录；Windows 路径（E:\\...）经 robocopy 拷")
    commands.add_parser("lockstep", help="对拍记录和比对结果放一份到备份目录")
    arguments = parser.parse_args(argv)
    storage = Storage.from_environment()
    try:
        if arguments.command == "archive":
            print(json.dumps(archive_run(arguments.out, storage), ensure_ascii=False, indent=2))
        elif arguments.command == "annotate":
            annotations = annotate(arguments.out, purpose=arguments.purpose, void=arguments.void, note=arguments.note)
            print(json.dumps(annotations, ensure_ascii=False, indent=2))
        elif arguments.command == "estimate":
            found = estimate_run(
                rate=arguments.rate,
                network_size=arguments.network,
                target_steps=arguments.target_steps,
                start_steps=arguments.start_steps,
                segment_hours=arguments.segment_hours,
                run_kind=arguments.run_kind,
                candidate_limit=arguments.candidate_limit,
            )
            short = space_shortfalls(found, arguments.out, storage)
            print(json.dumps({**found, "shortfalls": short}, ensure_ascii=False, indent=2))
            return 1 if short else 0
        elif arguments.command == "external":
            copy_to_external(storage, arguments.destination)
        else:
            backup_lockstep(storage)
    except RetentionError as error:
        print(f"没做成：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
