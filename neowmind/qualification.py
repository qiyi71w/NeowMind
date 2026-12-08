"""评测资格：环境钥匙、通过记录（资格生成时发布、准入时核对）、两遍逐局互比、重走核对抽哪几局，以及复评的比对。

评测按用途分三种，规矩不混用（docs/evaluation-protocol.md 的"评测资格"一节）：

- 定数采样评测：定数试跑写的评测检查点上的评测。不经准入，不做复评，不产生通过记录，结果不进任何成绩。
- 资格生成（neowmind/qualify.py）：在资格检查点上先后两次冷启动，各评一遍开发池前 500 个种子的两个进阶，两遍直接互比；
  相同再做重走核对，都过了才按环境钥匙原子发布通过记录。它自己不经准入。
- 准入（admit）：正式训练的每个训练段、每次常规评测启动之前，找与当前环境钥匙对应、完好的通过记录。常规评测过了准入
  还要复评：重评一组，和存下的每步分数逐位比。

这里不起进程：评测端在 neowmind/evaluator.py，主控在 neowmind/train.py。改这里要同时改评测协议。
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import pickle
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch

from neowmind.evaluation import ASCENSIONS, DECISIONS, DEVELOPMENT_PREFIX, FIRST_GROUP, Group, first_groups, read_group, run_name
from neowmind.evaluation_pools import DEVELOPMENT, pool_file
from neowmind.files import PARTIAL_SUFFIX, sync_directory

RECORD_FORMAT = 1
GAME_DIR_VARIABLE = "NEOWMIND_GAME_DIR"  # 宿主也从它找游戏目录
MAIN_ASSEMBLY = Path("data_sts2_windows_x86_64") / "sts2.dll"
# 命令行上不给帧的上限时宿主用的值，和 host/NeowMind.Protocol/Wire.cs 里的一样。评测端和采样端握手时拿宿主报的核对。
HOST_ENTITY_LIMIT = 192
HOST_CANDIDATE_LIMIT = 128
REPLAYS_PER_ASCENSION = 10  # 重走核对：每个进阶抽这么多局
# 通过记录里必须有的项。digest 是其余各项的校验摘要。
RECORD_FIELDS = (
    "format",
    "key",
    "key_name",
    "qualification_checkpoint",
    "development_seeds_sha256",
    "settings",
    "runs",
    "counts",
    "first_group",
    "replay",
    "published_at",
    "digest",
)


class QualificationError(Exception):
    """资格这一关没过。stop 为真的（坏件、复评或两遍不同、重走不同、同名记录已在）停下找作者，不自动覆盖、重做或放行。"""

    stop = True


class NoRecord(QualificationError):
    """没有与当前环境钥匙对应的通过记录，或者凑不齐环境钥匙：不放行。可以先单独做一次资格生成，过了再启动。"""

    stop = False


class BrokenRecord(QualificationError):
    """通过记录读不出、缺项、摘要不符、钥匙不同，或者资格检查点、开发池种子文件的哈希与记录不符。"""


class Different(QualificationError):
    """两遍互比、复评或重走核对有不同的地方。"""


class RecordExists(QualificationError):
    """同一把钥匙的通过记录已经在了：不覆盖。"""


# ---- 环境钥匙 ----


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main_assembly_sha256() -> str | None:
    """游戏目录（宿主读的那一个）里主程序集的 SHA-256；读不到时是 None。"""
    directory = os.environ.get(GAME_DIR_VARIABLE)
    if not directory:
        return None
    try:
        return file_sha256(Path(directory) / MAIN_ASSEMBLY)
    except OSError:
        return None


def environment_key(
    environment: dict,
    *,
    network_size: str,
    group_size: int,
    entity_limit: int | None,
    candidate_limit: int | None,
    step_limit: int,
    device: str,
    fp16: bool,
) -> dict:
    """启动时读出的环境钥匙。environment 是主控读的环境各项（train.read_environment）；帧的上限不给时是宿主的默认值。
    读不出 commit 或主程序集的哈希时抛 NoRecord：凑不齐钥匙就没法找记录。"""
    main = main_assembly_sha256()
    if main is None:
        raise NoRecord(f"读不出主程序集的哈希，凑不齐环境钥匙：把环境变量 {GAME_DIR_VARIABLE} 设成固定版本副本的游戏目录")
    if environment["commit"] is None:
        raise NoRecord("读不出启动用的 commit，凑不齐环境钥匙")
    return {
        "commit": environment["commit"],
        # 有没提交的改动时同一个 commit 下的代码不止一种：这样的钥匙和干净的那把不同。
        "commit_dirty": environment["commit_dirty"],
        "main_assembly_sha256": main,
        "torch": environment["torch"],
        "triton": environment["triton"],
        "gpu_driver": environment["gpu_driver"],
        "network_size": network_size,
        "group_size": group_size,
        "entity_limit": HOST_ENTITY_LIMIT if entity_limit is None else entity_limit,
        "candidate_limit": HOST_CANDIDATE_LIMIT if candidate_limit is None else candidate_limit,
        "step_limit": step_limit,
        "device": torch.device(device).type,
        "fp16": fp16,
    }


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def key_name(key: dict) -> str:
    """以钥匙命名：钥匙各项的 SHA-256。通过记录的文件名是它加 .json。"""
    return hashlib.sha256(_canonical(key)).hexdigest()


def expected_host(key: dict) -> dict:
    """钥匙里由宿主定的几项。评测端和采样端拿第一台宿主握手时报的核对，对不上就不开打。"""
    return {name: key[name] for name in ("main_assembly_sha256", "entity_limit", "candidate_limit")}


def host_mismatch(expected: dict, hello) -> str | None:
    reported = {
        "main_assembly_sha256": hello.main_assembly_sha256.hex(),
        "entity_limit": hello.entity_limit,
        "candidate_limit": hello.candidate_limit,
    }
    changed = [f"{name} 钥匙里是 {value!r}，宿主报的是 {reported[name]!r}" for name, value in expected.items() if reported[name] != value]
    return "；".join(changed) or None


# ---- 记录目录 ----


@dataclass(frozen=True)
class Round:
    """一轮资格：一份资格检查点加开发池的种子文件。这一轮的通过记录都在 directory 下，一把钥匙一条。"""

    checkpoint_sha256: str
    seeds_sha256: str
    directory: Path

    def record_path(self, key: dict) -> Path:
        return self.directory / f"{key_name(key)}.json"


def qualification_round(records: Path, checkpoint: Path) -> Round:
    """记录目录由资格检查点和开发池种子文件的哈希标识：<记录目录>/<两个哈希各取前 16 位>/。这里不建目录。"""
    if not checkpoint.is_file():
        raise NoRecord(f"资格检查点 {checkpoint} 不在")
    checkpoint_sha256 = file_sha256(checkpoint)
    seeds_sha256 = file_sha256(pool_file(DEVELOPMENT))
    return Round(checkpoint_sha256, seeds_sha256, records / f"{checkpoint_sha256[:16]}-{seeds_sha256[:16]}")


# ---- 每一步的分数 ----


@dataclass(frozen=True)
class Trace:
    """一局每个网络决策的模拟步序、选的动作，和各候选动作分数的原始字节（一行一个网络决策，逐位比）。"""

    steps: list[int]
    actions: list[int]
    dtype: str
    scores: torch.Tensor  # uint8，形状（网络决策数，每行分数的字节数）


def trace_of(steps: list[int], actions: list[int], scores: torch.Tensor) -> Trace:
    raw = scores.contiguous()
    return Trace(list(steps), list(actions), str(raw.dtype), raw.view(torch.uint8).reshape(raw.shape[0], -1))


def read_trace(results: Path, identifier: int) -> Trace | None:
    """评测端存下的一局的决策细节；这一局一个网络决策都没走到（开局前宿主就崩了）时没有文件，是 None。"""
    try:
        saved = torch.load(results / DECISIONS / f"{run_name(identifier)}.decisions")
    except FileNotFoundError:
        return None
    return trace_of(saved["steps"].tolist(), saved["actions"].tolist(), saved["scores"])


def encode_trace(trace: Trace | None) -> dict | None:
    if trace is None:
        return None
    return {
        "steps": trace.steps,
        "actions": trace.actions,
        "dtype": trace.dtype,
        "width": trace.scores.shape[1],
        "scores": base64.b64encode(bytes(trace.scores.flatten().tolist())).decode("ascii"),
    }


def decode_trace(encoded: dict | None) -> Trace | None:
    """记录里的一局。格式不对时抛 ValueError。"""
    if encoded is None:
        return None
    try:
        steps, actions, dtype, width = encoded["steps"], encoded["actions"], encoded["dtype"], encoded["width"]
        data = base64.b64decode(encoded["scores"], validate=True)
    except (KeyError, TypeError, binascii.Error) as error:
        raise ValueError(f"读不出：{error}") from error
    if not (isinstance(steps, list) and isinstance(actions, list) and isinstance(width, int)) or len(actions) != len(steps) or len(data) != len(steps) * width:
        raise ValueError("步数、动作和分数的长度对不上")
    scores = torch.frombuffer(bytearray(data), dtype=torch.uint8) if data else torch.empty(0, dtype=torch.uint8)
    return Trace(steps, actions, dtype, scores.reshape(len(steps), width))


def first_difference(a: Trace | None, b: Trace | None) -> int | None:
    """两局第一处不同的网络决策的下标（模拟步序、动作或分数的任一位不同）；逐位相同时是 None。"""
    if a is None or b is None:
        return None if a is b else 0
    if a.dtype != b.dtype or a.scores.shape[1] != b.scores.shape[1]:
        return 0
    count = min(len(a.steps), len(b.steps))
    differing = [index for index in range(count) if (a.steps[index], a.actions[index]) != (b.steps[index], b.actions[index])][:1]
    differing += (a.scores[:count] != b.scores[:count]).any(dim=1).nonzero().flatten()[:1].tolist()
    if differing:
        return min(differing)
    return count if len(a.steps) != len(b.steps) else None


def describe(run: dict, trace: Trace | None, index: int, what: str) -> str:
    """第一处不同在哪：种子、进阶、第几个网络决策（和它的模拟步序）。"""
    step = trace.steps[index] if trace is not None and index < len(trace.steps) else None
    where = f"第 {index} 个网络决策" + ("" if step is None else f"（模拟步序 {step}）")
    return f"种子 {run['seed']}（开发池第 {run['seed_index']} 个）、进阶 {run['ascension']}、{where}：{what}"


# ---- 两遍互比 ----


def compare_passes(first: Path, second: Path, groups: list[Group]) -> str | None:
    """资格生成的两遍逐局互比：每一局的动作序列和每一步的候选动作分数逐位相同，结局也相同。返回第一处不同的说明；
    全都相同时是 None。"""
    for group in groups:
        left, right = read_group(first, group), read_group(second, group)
        if left is None or right is None:
            return f"{group.name} 有一遍没评完"
        for run, other in zip(left["runs"], right["runs"]):
            a, b = read_trace(first, run["run_id"]), read_trace(second, other["run_id"])
            index = first_difference(a, b)
            if index is not None:
                return describe(run, a, index, "动作或候选动作的分数不同")
            if run != other:
                changed = "，".join(f"{name} {run.get(name)!r} 和 {other.get(name)!r}" for name in sorted(run.keys() | other.keys()) if run.get(name) != other.get(name))
                return describe(run, a, len(a.steps) if a else 0, f"结局不同：{changed}")
    return None


def replay_sample() -> list[tuple[int, int]]:
    """重走核对抽的局：每个进阶按种子序号等距抽 10 局（开发池第 0、50、…、450 个种子），给出（进阶，种子序号）。"""
    spacing = DEVELOPMENT_PREFIX // REPLAYS_PER_ASCENSION
    return [(ascension, index * spacing) for ascension in ASCENSIONS for index in range(REPLAYS_PER_ASCENSION)]


# ---- 通过记录 ----


def record_digest(record: dict) -> str:
    """校验摘要：除摘要这一项之外全部内容的 SHA-256。"""
    return hashlib.sha256(_canonical({name: value for name, value in record.items() if name != "digest"})).hexdigest()


def build_record(*, key: dict, current: Round, checkpoint_name: str, first: Path, groups: list[Group], replay: list[dict]) -> dict:
    """通过记录：环境钥匙、资格检查点和开发池种子文件的哈希、第一遍逐局的结局、到达层数、动作序列、触顶和溢出，第一组
    两个进阶逐步的候选动作分数，重走核对的结果。"""
    runs, first_group = [], []
    counts = {str(ascension): {"runs": 0, "step_limit_runs": 0, "overflow_frames": 0, "host_crashes": 0} for ascension in ASCENSIONS}
    settings = None
    for group in groups:
        found = read_group(first, group)
        settings = found["settings"]
        for run in found["runs"]:
            trace = read_trace(first, run["run_id"])
            runs.append(
                {
                    **{name: run.get(name) for name in ("run_id", "seed", "seed_index", "ascension", "end_reason", "total_floor", "steps", "overflow_frames")},
                    "actions": [] if trace is None else list(trace.actions),
                }
            )
            tally = counts[str(run["ascension"])]
            tally["runs"] += 1
            tally["step_limit_runs"] += run["end_reason"] == "step_limit"
            tally["host_crashes"] += run["end_reason"] == "host_crash"
            tally["overflow_frames"] += run.get("overflow_frames") or 0
            if group.index == 0:
                first_group.append({name: run[name] for name in ("run_id", "seed", "seed_index", "ascension")} | {"trace": encode_trace(trace)})
    record = {
        "format": RECORD_FORMAT,
        "key": key,
        "key_name": key_name(key),
        "qualification_checkpoint": {"name": checkpoint_name, "sha256": current.checkpoint_sha256},
        "development_seeds_sha256": current.seeds_sha256,
        "settings": settings,
        "runs": runs,
        "counts": counts,
        "first_group": first_group,
        "replay": {"passed": True, "runs": replay},
        "published_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    record["digest"] = record_digest(record)
    return record


def publish(current: Round, key: dict, record: dict, *, pause: float = 0.0) -> Path:
    """按钥匙原子发布：先写成临时文件、落盘，再以钥匙命名。正式文件不覆盖：已经在就抛 RecordExists，临时文件删掉。
    改名之前被杀只留下临时文件，准入时按"没有"处理。pause 只给验收和测试：临时文件写完之后停这么久再发布。"""
    current.directory.mkdir(parents=True, exist_ok=True)
    final = current.record_path(key)
    partial = final.with_name(final.name + PARTIAL_SUFFIX)
    with open(partial, "wb") as file:
        file.write(_canonical(record) + b"\n")
        file.flush()
        os.fsync(file.fileno())
    if pause:
        time.sleep(pause)
    try:
        # 链接不覆盖已有的文件：和改名一样一步出现，正式名字下的始终是完整的内容。
        os.link(partial, final)
    except FileExistsError:
        raise RecordExists(f"钥匙 {final.stem} 的通过记录已经在了：不覆盖，停下找作者") from None
    finally:
        partial.unlink()
        sync_directory(current.directory)
    return final


def read_record(path: Path, key: dict, current: Round) -> dict:
    """读一条通过记录并核对它完好：读得出、不缺项、摘要相符、钥匙相同、资格检查点和开发池种子文件的哈希相符、第一组的
    分数读得出、重走核对过了。有一样不对就抛 BrokenRecord。"""
    try:
        record = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise BrokenRecord(f"通过记录 {path} 读不出：{error}") from error
    if not isinstance(record, dict):
        raise BrokenRecord(f"通过记录 {path} 不是一条记录")
    missing = [name for name in RECORD_FIELDS if name not in record]
    if missing:
        raise BrokenRecord(f"通过记录 {path} 缺 {'、'.join(missing)}")
    if record["digest"] != record_digest(record):
        raise BrokenRecord(f"通过记录 {path} 的校验摘要和内容不符")
    if record["format"] != RECORD_FORMAT:
        raise BrokenRecord(f"通过记录 {path} 的格式版本是 {record['format']!r}，这里认的是 {RECORD_FORMAT}")
    if record["key"] != key or record["key_name"] != path.stem:
        raise BrokenRecord(f"通过记录 {path} 里的钥匙和当前的不同")
    checkpoint = record["qualification_checkpoint"]
    if not isinstance(checkpoint, dict) or checkpoint.get("sha256") != current.checkpoint_sha256:
        raise BrokenRecord(f"通过记录 {path} 里资格检查点的哈希和当前的资格检查点不符")
    if record["development_seeds_sha256"] != current.seeds_sha256:
        raise BrokenRecord(f"通过记录 {path} 里开发池种子文件的哈希和当前的不符")
    if not isinstance(record["replay"], dict) or record["replay"].get("passed") is not True:
        raise BrokenRecord(f"通过记录 {path} 里没有通过的重走核对")
    try:
        record_traces(record)
    except (ValueError, KeyError, TypeError) as error:
        raise BrokenRecord(f"通过记录 {path} 里第一组的分数读不出：{error}") from error
    return record


def admit(records: Path | None, checkpoint: Path | None, key: dict) -> tuple[Path, dict]:
    """准入：在记录目录里找与当前钥匙同名的通过记录。没有抛 NoRecord；有但坏了抛 BrokenRecord；有且完好返回（路径，
    记录）。只读，什么都不写。"""
    if records is None or checkpoint is None:
        raise NoRecord("没有与当前钥匙对应的通过记录：没给 --qualification-records 和 --qualification-checkpoint")
    current = qualification_round(records, checkpoint)
    path = current.record_path(key)
    if not path.is_file():
        raise NoRecord(f"没有与当前钥匙对应的通过记录（{path}）：可以先单独做一次资格生成（neowmind.qualify），过了再启动")
    return path, read_record(path, key, current)


def record_traces(record: dict) -> dict[int, Trace | None]:
    """通过记录里第一组两个进阶逐局的分数：局编号到这一局的决策细节。"""
    return {int(run["run_id"]): decode_trace(run["trace"]) for run in record["first_group"]}


def stored_first_group(results: Path) -> dict[int, Trace | None]:
    """一份过了准入评过的评测检查点存下的开发池第一组（两个进阶）逐局的分数。读不出或者缺了抛 Different。"""
    traces: dict[int, Trace | None] = {}
    for group in first_groups(1):
        path = results / FIRST_GROUP / f"{group.name}.pt"
        try:
            for identifier, run in torch.load(path).items():
                traces[int(identifier)] = None if run is None else trace_of(run["steps"].tolist(), run["actions"].tolist(), run["scores"])
        except (RuntimeError, EOFError, OSError, KeyError, TypeError, AttributeError, pickle.UnpicklingError) as error:
            raise Different(f"存下的第一组分数读不出（{path}）：{error}") from error
    return traces


def compare_recheck(rechecked: Path, groups: list[Group], reference: dict[int, Trace | None], source: str) -> None:
    """复评：重评的这几组和存下的每步分数逐位比。reference 是上一个评测检查点存下的第一组，或者通过记录里的第一组。
    不同，或者要比的局缺了，抛 Different。"""
    for group in groups:
        found = read_group(rechecked, group)
        if found is None:
            raise Different(f"复评的 {group.name} 没评完")
        for run in found["runs"]:
            if run["run_id"] not in reference:
                raise Different(f"复评：{source}里缺了种子 {run['seed']}（开发池第 {run['seed_index']} 个）、进阶 {run['ascension']} 这一局")
            trace = read_trace(rechecked, run["run_id"])
            index = first_difference(trace, reference[run["run_id"]])
            if index is not None:
                raise Different(f"复评和{source}不同，第一处：{describe(run, trace, index, '动作或候选动作的分数不同')}")
