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
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch

from neowmind.evaluation import (
    ASCENSIONS,
    DECISIONS,
    DEVELOPMENT_PREFIX,
    END_HOST_CRASH,
    FIRST_GROUP,
    RECORDS,
    Group,
    ascension_key,
    development_groups,
    first_groups,
    read_group,
    run_id,
    run_name,
)
from neowmind.evaluation_pools import DEVELOPMENT, pool_file
from neowmind.files import PARTIAL_SUFFIX, sync_directory, write_json

RECORD_FORMAT = 1
GAME_DIR_VARIABLE = "NEOWMIND_GAME_DIR"  # 宿主也从它找游戏目录
MAIN_ASSEMBLY = Path("data_sts2_windows_x86_64") / "sts2.dll"
# Colab 运行时镜像的标识：Colab 在每个运行时里设的这个变量。换了镜像（驱动和各包的版本可能都没变）也是另一个环境。
# Colab 只把它设在运行时的 1 号进程里，经 SSH 起的进程继承不到，所以进程自己的环境里没有时读 1 号进程的环境。
IMAGE_VARIABLE = "COLAB_RELEASE_TAG"
INIT_ENVIRONMENT = Path("/proc/1/environ")
# 正式训练的一遍记下自己用的是哪一轮资格（资格检查点和开发池种子文件的哈希）：在输出目录里。
ROUND_FILE = "qualification-round.json"
PASS_NUMBERS = (1, 2)  # 资格生成的两遍
# 训练、单独评测和资格生成共用的帧上限默认值，见 docs/fixing-list.json。
DEFAULT_ENTITY_LIMIT = 192
DEFAULT_CANDIDATE_LIMIT = 176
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


def runtime_image() -> str | None:
    """Colab 运行时镜像的标识：先看进程自己的环境变量，没有再看 1 号进程的环境；都没有（不在 Colab 上，或者 1 号进程的
    环境读不了）时是 None。"""
    value = os.environ.get(IMAGE_VARIABLE)
    if value:
        return value
    try:
        entries = INIT_ENVIRONMENT.read_bytes().split(b"\0")
    except OSError:
        return None
    prefix = IMAGE_VARIABLE.encode("ascii") + b"="
    found = next((entry[len(prefix) :] for entry in entries if entry.startswith(prefix)), b"")
    return found.decode("utf-8", "replace") or None


def environment_key(
    environment: dict,
    *,
    network_size: str,
    group_size: int,
    entity_limit: int,
    candidate_limit: int,
    step_limit: int,
    device: str,
    fp16: bool,
) -> dict:
    """启动时读出的环境钥匙。environment 是主控读的环境各项（train.read_environment）；帧的上限取传给宿主的数。
    读不出 commit、主程序集的哈希，或者用显卡时读不出驱动的版本，抛 NoRecord：凑不齐钥匙就没法找记录。"""
    main = main_assembly_sha256()
    if main is None:
        raise NoRecord(f"读不出主程序集的哈希，凑不齐环境钥匙：把环境变量 {GAME_DIR_VARIABLE} 设成固定版本副本的游戏目录")
    if environment["commit"] is None:
        raise NoRecord("读不出启动用的 commit，凑不齐环境钥匙")
    if torch.device(device).type == "cuda" and environment["gpu_driver"] is None:
        raise NoRecord("读不出显卡驱动的版本，凑不齐环境钥匙")
    return {
        "commit": environment["commit"],
        # 有没提交的改动时同一个 commit 下的代码不止一种：这样的钥匙和干净的那把不同。
        "commit_dirty": environment["commit_dirty"],
        "main_assembly_sha256": main,
        "torch": environment["torch"],
        "triton": environment["triton"],
        "gpu_driver": environment["gpu_driver"],
        "image": runtime_image(),  # 不在 Colab 上时是 None
        "network_size": network_size,
        "group_size": group_size,
        "entity_limit": entity_limit,
        "candidate_limit": candidate_limit,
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
    """步数、动作和分数的行数对不上时抛 ValueError。"""
    if scores.dim() != 2 or not len(steps) == len(actions) == scores.shape[0]:
        raise ValueError("步数、动作和分数的行数对不上")
    raw = scores.contiguous()
    return Trace(list(steps), list(actions), str(raw.dtype), raw.view(torch.uint8).reshape(raw.shape[0], -1))


# 存下的分数文件读不出、格式不对时 torch.load 和取值会抛的。
_UNREADABLE = (RuntimeError, EOFError, OSError, KeyError, TypeError, ValueError, AttributeError, pickle.UnpicklingError)


def read_trace(results: Path, identifier: int) -> Trace | None:
    """评测端存下的一局的决策细节；这一局一个网络决策都没走到（开局前宿主就崩了）时没有文件，是 None。读不出抛 Different。"""
    path = results / DECISIONS / f"{run_name(identifier)}.decisions"
    try:
        saved = torch.load(path, weights_only=True)
        return trace_of(saved["steps"].tolist(), saved["actions"].tolist(), saved["scores"])
    except FileNotFoundError:
        return None
    except _UNREADABLE as error:
        raise Different(f"决策细节读不出（{path}）：{error}") from error


def run_record(results: Path, identifier: int) -> bytes | None:
    """宿主写的一局的对局记录：每一步选的动作（宿主自己走的、Crystal Sphere 代打的也在）和帧的哈希，还有结局。宿主
    崩溃的局没有记录，是 None。"""
    try:
        return (results / RECORDS / f"{run_name(identifier)}.record").read_bytes()
    except FileNotFoundError:
        return None


def record_actions(record: bytes) -> list[int]:
    """对局记录里的动作序列：每一步选的是截断前候选动作里的第几个（"step 步序 方式 候选个数 选的 帧哈希 描述"）。"""
    return [int(line.split(b" ")[4]) for line in record.split(b"\n") if line.startswith(b"step ")]


def record_difference(a: bytes, b: bytes) -> tuple[int | None, str] | None:
    """两遍同一局的对局记录第一处不同：（那一行记的模拟步序，说明）；不同的不是记一步的那一行时步序是 None。逐字节相同
    时是 None。"""
    left, right = a.split(b"\n"), b.split(b"\n")
    for number, (x, y) in enumerate(zip(left, right), 1):
        if x != y:
            fields = x.split(b" ", 2)
            step = int(fields[1]) if fields[0] == b"step" and len(fields) > 1 and fields[1].isdigit() else None
            return step, f"对局记录第 {number} 行不同"
    return None if len(left) == len(right) else (None, f"对局记录的行数不同（{len(left)} 和 {len(right)}）")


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


def _where(run: dict) -> str:
    return f"种子 {run['seed']}（开发池第 {run['seed_index']} 个）、进阶 {run['ascension']}"


def describe(run: dict, trace: Trace | None, index: int, what: str) -> str:
    """第一处不同在哪：种子、进阶、第几个网络决策（和它的模拟步序）。"""
    step = trace.steps[index] if trace is not None and index < len(trace.steps) else None
    where = f"第 {index} 个网络决策" + ("" if step is None else f"（模拟步序 {step}）")
    return f"{_where(run)}、{where}：{what}"


def group_runs(found: dict, group: Group, what: str) -> list[dict]:
    """一组的结果里逐局的那几项，按种子序号排。要正好是这一组的 G 局：缺了、多了或者对不上抛 Different。"""
    expected = [run_id(group.pool, group.ascension, index) for index in group.seed_indexes]
    runs = found.get("runs")
    if not isinstance(runs, list) or not all(isinstance(run, dict) for run in runs) or sorted(run.get("run_id", -1) for run in runs) != expected:
        raise Different(f"{what}的 {group.name} 里逐局的结果和这一组的 {group.size} 局对不上")
    return sorted(runs, key=lambda run: run["run_id"])


# ---- 两遍互比 ----


def compare_passes(first: Path, second: Path, groups: list[Group]) -> str | None:
    """资格生成的两遍逐局互比：每一局的对局记录逐字节相同（每一步选的动作，宿主自己走的、Crystal Sphere 代打的也在；
    每一步的帧），每个网络决策的候选动作分数逐位相同，结局也相同。返回第一处不同的说明；全都相同时是 None。一组的
    结果缺局、决策细节读不出抛 Different。"""
    for group in groups:
        left, right = read_group(first, group), read_group(second, group)
        if left is None or right is None:
            return f"{group.name} 有一遍没评完"
        for run, other in zip(group_runs(left, group, "第一遍"), group_runs(right, group, "第二遍")):
            difference = _run_difference(first, second, run, other)
            if difference is not None:
                return difference
    return None


def _run_difference(first: Path, second: Path, run: dict, other: dict) -> str | None:
    """同一局两遍的第一处不同：对局记录和网络决策里先出现的那一处。宿主崩溃的局没有完整的对局记录，宿主走的动作比不全：
    哪一遍有这样的局都抛 Different，有宿主崩溃的资格生成不算过。"""
    records = run_record(first, run["run_id"]), run_record(second, other["run_id"])
    for number, record, found in zip(PASS_NUMBERS, records, (run, other)):
        if found.get("end_reason") == END_HOST_CRASH:
            raise Different(f"{_where(run)}：第 {number} 遍宿主崩溃，这一局的动作比不全")
        if record is None:
            raise Different(f"{_where(run)}：第 {number} 遍没有对局记录，宿主走的动作比不了")
    a, b = read_trace(first, run["run_id"]), read_trace(second, other["run_id"])
    index = first_difference(a, b)
    recorded = record_difference(*records)
    traced = a.steps[index] if index is not None and a is not None and index < len(a.steps) else None
    if recorded is not None and recorded[0] is not None and (index is None or traced is None or recorded[0] < traced):
        return f"{_where(run)}、模拟步序 {recorded[0]}：{recorded[1]}（选的动作或帧不同）"
    if index is not None:
        return describe(run, a, index, "动作或候选动作的分数不同")
    if run != other:
        changed = "，".join(f"{name} {run.get(name)!r} 和 {other.get(name)!r}" for name in sorted(run.keys() | other.keys()) if run.get(name) != other.get(name))
        return describe(run, a, len(a.steps) if a else 0, f"结局不同：{changed}")
    if recorded is not None:
        return f"{_where(run)}：{recorded[1]}"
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
    """通过记录：环境钥匙、资格检查点和开发池种子文件的哈希、第一遍逐局的结局、到达层数、动作序列（和对局记录的
    SHA-256）、触顶和溢出，第一组两个进阶逐步的候选动作分数，重走核对的结果。"""
    runs, first_group = [], []
    counts = {ascension_key(ascension): {"runs": 0, "step_limit_runs": 0, "overflow_frames": 0, "host_crashes": 0} for ascension in ASCENSIONS}
    settings = None
    for group in groups:
        found = read_group(first, group)
        settings = found["settings"]
        for run in group_runs(found, group, "第一遍"):
            trace = read_trace(first, run["run_id"])
            record = run_record(first, run["run_id"])
            runs.append(
                {
                    **{name: run.get(name) for name in ("run_id", "seed", "seed_index", "ascension", "end_reason", "total_floor", "steps", "overflow_frames")},
                    "actions": record_actions(record),
                    "record_sha256": hashlib.sha256(record).hexdigest(),
                }
            )
            tally = counts[ascension_key(run["ascension"])]
            tally["runs"] += 1
            tally["step_limit_runs"] += run["end_reason"] == "step_limit"
            tally["host_crashes"] += run["end_reason"] == END_HOST_CRASH  # 过了两遍互比的都是 0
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
    # 每次发布独占地建自己的临时文件（名字里有随机的一段），权限照操作者的 umask：同一把钥匙同时有两次发布，谁也写不到
    # 对方要链接的那一个。
    partial = current.directory / f"{final.name}.{secrets.token_hex(8)}{PARTIAL_SUFFIX}"
    descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(descriptor, "wb") as file:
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
    """读一条通过记录并核对它完好：读得出、不缺项、摘要相符、钥匙相同、资格检查点和开发池种子文件的哈希相符、该有的局
    都在（逐局的结果、第一组的分数、重走核对过了的那 20 局）。有一样不对就抛 BrokenRecord。"""
    try:
        record = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise BrokenRecord(f"通过记录 {path} 读不出：{error}") from error
    if not isinstance(record, dict):
        raise BrokenRecord(f"通过记录 {path} 不是一条记录")
    missing = [name for name in RECORD_FIELDS if name not in record]
    if missing:
        raise BrokenRecord(f"通过记录 {path} 缺 {'、'.join(missing)}")
    try:
        digest = record_digest(record)
    except UnicodeEncodeError as error:
        raise BrokenRecord(f"通过记录 {path} 读不出：{error}") from error
    if record["digest"] != digest:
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
    try:
        _check_contents(record)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise BrokenRecord(f"通过记录 {path} 缺项或者格式不对：{error}") from error
    return record


def _check_contents(record: dict) -> None:
    """通过记录里该有的局都在：逐局的结果是开发池前 500 个种子两个进阶的全部局，第一组的分数是两个进阶各 G 局、读得出，
    重走核对过了、重走的是抽的那 20 局。缺了抛 ValueError；格式不对时取值会抛 KeyError、TypeError 或 AttributeError。"""
    size = record["key"]["group_size"]
    if [run["run_id"] for run in record["runs"]] != [run_id(DEVELOPMENT, group.ascension, index) for group in development_groups(size) for index in group.seed_indexes]:
        raise ValueError("逐局的结果不是开发池前 500 个种子两个进阶的全部局")
    if [run["run_id"] for run in record["first_group"]] != [run_id(DEVELOPMENT, group.ascension, index) for group in first_groups(size) for index in group.seed_indexes]:
        raise ValueError("第一组不是两个进阶各 G 局")
    record_traces(record)
    replay = record["replay"]
    if replay.get("passed") is not True:
        raise ValueError("重走核对没过")
    if [run["run_id"] for run in replay["runs"]] != [run_id(DEVELOPMENT, ascension, index) for ascension, index in replay_sample()]:
        raise ValueError("重走核对的局不是抽的那 20 局")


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
            for identifier, run in torch.load(path, weights_only=True).items():
                traces[int(identifier)] = None if run is None else trace_of(run["steps"].tolist(), run["actions"].tolist(), run["scores"])
        except _UNREADABLE as error:
            raise Different(f"存下的第一组分数读不出（{path}）：{error}") from error
    return traces


def compare_recheck(rechecked: Path, groups: list[Group], reference: dict[int, Trace | None], source: str) -> None:
    """复评：重评的这几组和存下的每步分数逐位比。reference 是上一个评测检查点存下的第一组，或者通过记录里的第一组。
    两边的局要一样：重评的每一局存下的里都有，存下的每一局也都重评了（每组局数 G 和存下时不同就对不上）。不同、
    缺了或者对不上抛 Different。"""
    rechecked_runs: set[int] = set()
    for group in groups:
        found = read_group(rechecked, group)
        if found is None:
            raise Different(f"复评的 {group.name} 没评完")
        for run in group_runs(found, group, "复评"):
            if run["run_id"] not in reference:
                raise Different(f"复评：{source}里缺了{_where(run)}这一局")
            trace = read_trace(rechecked, run["run_id"])
            index = first_difference(trace, reference[run["run_id"]])
            if index is not None:
                raise Different(f"复评和{source}不同，第一处：{describe(run, trace, index, '动作或候选动作的分数不同')}")
            rechecked_runs.add(run["run_id"])
    left = len(reference.keys() - rechecked_runs)
    if left:
        raise Different(f"复评：{source}里有 {left} 局这次没有重评（每组局数和存下时不同），比不全")


def check_round_kept(out: Path, *, first: bool) -> None:
    """准入之前查：正式训练这一遍已经有训练段（first 为假），却没有记下用的是哪一轮资格（例如从备份恢复时没放回），抛
    QualificationError（停下找作者）。在准入之前查，环境同时换了、新钥匙还没有通过记录时，报的也是这个原因。"""
    path = out / ROUND_FILE
    if not first and not path.exists():
        raise QualificationError(f"这一遍已经开训过，却没有记下用的是哪一轮资格（{path}）：从备份或存档放回这份文件再接着训")


def check_kept_round(out: Path, record: dict) -> None:
    """这一遍已经记下了用哪一轮资格时，这次放行的通过记录要是同一轮的；不是抛 QualificationError（停下找作者）。还没记下
    时什么都不查。只读，不写。换资格检查点只有整套定数重做，那是新的一遍。"""
    path = out / ROUND_FILE
    if not path.exists():
        return
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise QualificationError(f"这一遍记下的资格 {path} 读不出：{error}") from error
    current = _round_of(record)
    if kept != current:
        raise QualificationError(
            f"这一遍用的资格检查点（SHA-256 {kept.get('qualification_checkpoint_sha256')}）和这次放行的通过记录里的"
            f"（{current['qualification_checkpoint_sha256']}）不同：换 commit 不换资格检查点，在原来那一份上按新钥匙重做资格生成"
        )


def keep_round(out: Path, record: dict) -> None:
    """正式训练的一遍只用一份资格检查点（和开发池的种子文件）：第一个训练段（输出目录里还没有训练段时）建之前把它们的
    哈希记在输出目录里，所以有训练段就一定有这份记录（准入之前由 check_round_kept 查）；之后换 commit、换环境，也要
    在这一份上按新钥匙重做资格。这次放行的通过记录是另一轮资格的，抛 QualificationError（见 check_kept_round）。"""
    check_kept_round(out, record)
    path = out / ROUND_FILE
    if not path.exists():
        write_json(path, _round_of(record))


def _round_of(record: dict) -> dict:
    return {"qualification_checkpoint_sha256": record["qualification_checkpoint"]["sha256"], "development_seeds_sha256": record["development_seeds_sha256"]}
