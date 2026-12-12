"""主控：一条命令起采样端、学习端和一组无界面宿主训练，到评测点时停下训练、起评测模式评那一份评测检查点，评完接着训，
累计模拟步走到目标或者收到停下的命令时停下。

    uv run python -m neowmind.train --host <neowmind-host> --out <目录> --stream <流名> --target-steps <目标> [--method ...]

输出目录里已经有检查点时，先把欠着的评测补完，再从最新的一份接着训；没有时从零起。--fork-from 从另一条运行的检查点
分出这一次运行。--method 选组别（对照组、候选做法的首选或备选）；--probe 在分出的冻结权重上打候选做法的试跑。
正式训练（--run-kind exploration 或 final）的每个训练段起进程之前逐条核对八条启动条件（neowmind/start_conditions.py），
任一条不满足就拒绝启动；试跑不查。

主控只管进程：定这个训练段从哪里起，起、停、认定宿主退出、在采样端或评测端结清之后重启那一台。计步、批位和权重都
不经过它。进程结构、停下的顺序、检查点和评测模式写在 docs/training-design.md 的"训练程序的进程""停下""检查点"
"评测模式"几节，评测的规矩写在 docs/evaluation-protocol.md。
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import importlib.metadata
import json
import os
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from multiprocessing.connection import Client, Connection
from pathlib import Path

import torch

from neowmind.candidate import (
    METHOD_ALTERNATIVE,
    METHOD_CONTROL,
    METHOD_PREFERRED,
    METHODS,
    PROBE_PRE_CHECK,
    PROBES,
    CandidateSettings,
)
from neowmind.checkpoint import (
    KIND_EVALUATION,
    CheckpointError,
    CheckpointRefused,
    check_start,
    clear_partial,
    latest_checkpoint,
    list_checkpoints,
    prune_resume_checkpoints,
    read_checkpoint,
)
from neowmind.evaluation import (
    EVALUATION_INTERVAL,
    EXPLORATION_END,
    RECHECKS,
    RECORDS,
    RUN_EXPLORATION,
    RUN_FINAL,
    RUN_FIXING,
    RUN_KINDS,
    RUN_TRIAL,
    STATES,
    EvaluationRefused,
    Group,
    admitted_evaluation_before,
    again_directory,
    checkpoint_run_kind,
    final_stage_block,
    first_groups,
    group_size_problem,
    history_directory,
    is_formal,
    next_stop,
    owed_evaluations,
    owed_groups,
    other_admissions,
    played_otherwise,
    results_directory,
    run_end,
    write_missing_summaries,
)
from neowmind.evaluator import RESULT_COMPLETED, EvaluationSettings
from neowmind.evaluation_pools import PoolError
from neowmind.files import sync_directory, write_json
from neowmind.learner import LearnerSettings
from neowmind.qualification import (
    DEFAULT_CANDIDATE_LIMIT,
    DEFAULT_ENTITY_LIMIT,
    QualificationError,
    admit,
    check_round_kept,
    compare_recheck,
    environment_key,
    expected_host,
    keep_round,
    record_traces,
    stored_first_group,
)
from neowmind.retention import (
    CHECKPOINTS_DIRECTORY,
    SEGMENT_RECORD,
    RetentionError,
    Storage,
    append_interruptions,
    archive_run,
    check_stream_name,
    ended_normally,
    index_checkpoints,
    keep_host_build,
    move_results,
    read_interruptions,
    read_record,
    read_state,
    segment_directory,
    segment_numbers,
    working_free_bytes,
    write_run_description,
    write_state,
)
from neowmind.sampler import (
    RESULT_AMBIGUOUS,
    RESULT_ERROR,
    RESULT_PROBE,
    RESULT_STOPPED,
    RESULT_TARGET,
    SamplerSettings,
    fixing_list,
    ledger_name,
    method_settings,
)
from neowmind.start_conditions import Launch, StartRefused, Unmet, check_start_conditions, committed
from neowmind.step_account import LedgerError, read_ledger

REPOSITORY = Path(__file__).resolve().parents[1]
# 退出码：正常停下（走到目标或收到停下的命令）是 0；留下没法认定的在途动作是 3，这个训练段不产生新的训练状态；最终那一遍
# 有一段的放行评测没过（或者没评完、评不出来）是 4，不跑下一段；评测资格这一关要停下找作者（通过记录坏了、复评不同、
# 资格生成两遍不同或重走不同、同名的通过记录已在）是 5，正式训练的启动条件里第 5 条这样不满足的也是。没有通过记录、
# 别的启动条件不满足是拒绝启动，和别的拒绝一样是 1。
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_AMBIGUOUS = 3
EXIT_RELEASE = 4
EXIT_QUALIFICATION = 5
# 采样端和学习端各占一个专用的物理核（它的全部逻辑核），宿主和主控用其余的。物理核不到这么多时不绑。
MINIMUM_PHYSICAL_CORES_FOR_PINNING = 4
TELEMETRY_INTERVAL = 10.0
# 同一个位置在这么长的时间里启动超过这么多次（头一次启动也算），就当作起不来，整个训练段停下。
RESTART_WINDOW = 60.0
RESTART_LIMIT = 5
SHUTDOWN_WAIT = 60.0
_PR_SET_PDEATHSIG = 1
# 训练目录所在的盘（和 NEOWMIND_WORKING_DISKS 列的几处）至少留这么多：启动时不到就拒绝，训练当中到了就停下。
DEFAULT_MIN_FREE_GB = 10.0


def physical_cores(available: set[int]) -> list[set[int]]:
    """可用的逻辑核按物理核分组，按组里最小的编号排。读不到拓扑的逻辑核自成一组。"""
    groups: dict[frozenset[int], None] = {}
    for cpu in sorted(available):
        siblings = {cpu}
        try:
            listed = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
            for part in listed.split(","):
                first, _, last = part.partition("-")
                siblings.update(range(int(first), int(last or first) + 1))
        except (OSError, ValueError):
            pass
        groups.setdefault(frozenset(siblings & available))
    return [set(group) for group in groups]


def _enter_child(cores: set[int] | None) -> None:
    """子进程 exec 之前：自成一个会话（终端上的 Ctrl+C 只到主控，由主控按顺序停），主控一死就跟着结束，绑到给它的核上。"""
    os.setsid()
    ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
    if cores is not None:
        os.sched_setaffinity(0, cores)


@dataclass
class _HostProcess:
    slot: int
    launch: int = 0
    process: subprocess.Popen | None = None
    pidfd: int | None = None
    starts: list[float] = field(default_factory=list)
    exit_codes: list[int] = field(default_factory=list)


@dataclass
class _Telemetry:
    """每隔一段读一次的机器状态：显卡温度、功率和利用率，CPU 频率。"""

    samples: int = 0
    sums: dict[str, float] = field(default_factory=dict)
    maxima: dict[str, float] = field(default_factory=dict)

    def add(self, readings: dict[str, float]) -> None:
        self.samples += 1
        for key, value in readings.items():
            self.sums[key] = self.sums.get(key, 0.0) + value
            self.maxima[key] = max(self.maxima.get(key, value), value)

    def summary(self) -> dict[str, object]:
        return {
            "samples": self.samples,
            "mean": {key: total / self.samples for key, total in self.sums.items()},
            "max": dict(self.maxima),
        }


def read_machine_state(gpu: bool) -> dict[str, float]:
    readings: dict[str, float] = {}
    try:
        speeds = [float(line.split(":")[1]) for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("cpu MHz")]
        if speeds:
            readings["cpu_mhz"] = sum(speeds) / len(speeds)
    except (OSError, ValueError):
        pass
    if gpu and shutil.which("nvidia-smi"):
        try:
            output = subprocess.run(
                ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout
            temperature, power, utilization = (float(value) for value in output.splitlines()[0].split(","))
            readings.update(gpu_temperature_c=temperature, gpu_power_w=power, gpu_utilization_percent=utilization)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
    return readings


def read_environment(gpu: bool) -> dict:
    """写进检查点和训练段记录的环境各项：启动用的 commit、工作区有没有没提交的改动、torch 和 triton 的版本、显卡驱动的版本。
    读不到的项是 None。"""
    dirty = _output("git", "-C", str(REPOSITORY), "status", "--porcelain", "--untracked-files=normal")
    try:
        triton = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        triton = None
    driver = _output("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader") if gpu and shutil.which("nvidia-smi") else None
    return {
        "commit": _output("git", "-C", str(REPOSITORY), "rev-parse", "HEAD"),
        "commit_dirty": None if dirty is None else bool(dirty),
        "torch": torch.__version__,
        "triton": triton,
        "gpu_driver": driver.splitlines()[0] if driver else None,
    }


def read_hardware(gpu: bool) -> dict:
    """各遍的说明里机器只记硬件型号：CPU 和显卡的型号名。"""
    cpu = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as file:
            cpu = next((line.split(":", 1)[1].strip() for line in file if line.startswith("model name")), None)
    except OSError:
        pass
    names = _output("nvidia-smi", "--query-gpu=name", "--format=csv,noheader") if gpu and shutil.which("nvidia-smi") else None
    return {"cpu": cpu, "gpus": names.splitlines() if names else []}


def _output(*command: str) -> str | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass(frozen=True)
class _Start:
    """这个训练段从哪里起。"""

    segment: int  # 训练段序号：输出目录里已有的最大序号加 1
    checkpoint: Path | None = None  # 从哪份检查点起；None 是从零起
    fork: bool = False
    simulation_steps: int = 0
    training_seed_count: int = 0
    training_seconds: float = 0.0
    started_from: dict | None = None  # 进训练段记录的那几项
    interruptions: tuple[dict, ...] = ()  # 之前的训练段里意外中断了、还没记下的：要补记的那几笔
    # 要接着训的检查点身份项里"写入时的取法和环境"一组。正式训练里定数清单各数、取法各数和它比由启动条件第 6 条判，
    # 试跑照跑（采样端把差别记进训练段的记录）。
    written: dict | None = None


def plan_start(out: Path, settings: SamplerSettings, fork_from: Path | None) -> _Start:
    """看输出目录里有什么，定这个训练段从哪里起。检查点和当前的配置对不上时抛 CheckpointRefused（正式训练里定数清单
    各数和取法各数一不一样留给启动条件判）；这里什么都不写。"""
    checkpoints = out / CHECKPOINTS_DIRECTORY
    segments = segment_numbers(out)
    segment = segments[-1] + 1 if segments else 1
    first = read_record(out, segments[0]) if segments else None
    fork = fork_from is not None
    if fork:
        if settings.formal and settings.run_kind != RUN_FINAL:
            raise CheckpointRefused("探索阶段的每一遍都从零起，不从检查点分出；正式训练里只有最终那一遍接探索阶段挑出的那一遍")
        if list_checkpoints(checkpoints):
            raise CheckpointRefused("输出目录里已经有这条运行自己的检查点：接着训不带 --fork-from；另分一次要换一个输出目录")
        # 第一个训练段没有记录：旧的建目录办法下，分出来之后建好目录、还没写下记录就被杀了，里面什么都没有。
        if first is not None and not _started_as_fork(first):
            raise CheckpointRefused("分出的运行要写进自己的目录：输出目录里已经有别的训练段")
        # 已经有训练段、还没有检查点：上一次分出来之后没写下第一份检查点就中断了，重新从来源分出。
        source = fork_from
    else:
        source = latest_checkpoint(checkpoints)
        if source is None and _started_as_fork(first):
            raise CheckpointRefused("这条运行是从检查点分出来的，还没有写下自己的检查点：带上原来的 --fork-from 重新启动")
    saved = None if source is None else read_checkpoint(source)
    # 没记过的意外中断都补上，不只看最后一个训练段：接着训的启动可能在建好新目录之后、记下中断之前又被杀过。
    recorded = {entry["segment"] for entry in read_interruptions(out)}
    interruptions = tuple(
        entry for number in segments if number not in recorded and (entry := _interruption(out, number, saved, source)) is not None
    )
    if saved is None:
        return _Start(segment, interruptions=interruptions)
    check_start(saved, stream=settings.stream, method=settings.method, network_size=settings.network_size, device=settings.device, fork=fork)
    state, provenance = saved["state"], saved["identity"]["provenance"]
    if fork and first is not None:
        # 上一次分出来之后没写下第一份检查点就中断了：重新分出要接同一份来源，不然这条运行记下的来历和它的权重对不上。
        before = first.get("started_from") or {}
        now = {"stream": state["stream"], "sequence": provenance["sequence"], "kind": provenance["kind"], "simulation_steps": state["simulation_steps"]}
        if {key: before.get(key) for key in now} != now:
            raise CheckpointRefused(f"这条运行上一次是从 {before.get('stream')!r} 的第 {before.get('sequence')} 份检查点分出的：重新分出要带原来的那一份")
    if fork and settings.formal:
        check_final_source(saved, settings.method)
    if settings.formal and provenance["forked_from"] is not None and not continues_exploration(provenance["forked_from"], settings.run_kind):
        raise CheckpointRefused("正式训练里只有最终那一遍接探索阶段一遍的检查点：这条运行是从别的检查点分出来的")
    if not fork:
        check_run_kind(checkpoint_run_kind(saved["identity"]), settings.run_kind)
    if state["simulation_steps"] >= settings.target_steps:
        raise CheckpointRefused(f"检查点的累计模拟步已经是 {state['simulation_steps']}，不小于目标 {settings.target_steps}")
    started_from = {
        "checkpoint": source.name,
        "fork": fork,
        "stream": state["stream"],
        "sequence": provenance["sequence"],
        "kind": provenance["kind"],
        "simulation_steps": state["simulation_steps"],
        "training_seed_count": state["training_seed_count"],
        "training_seconds": state["training_seconds"],
    }
    return _Start(
        segment,
        source,
        fork,
        state["simulation_steps"],
        # 分出的运行换了流名，训练种子的计数从 0 起；其余接着检查点里的。
        0 if fork else state["training_seed_count"],
        state["training_seconds"],
        started_from,
        interruptions,
        saved["identity"]["written"],
    )


def _started_as_fork(record: dict | None) -> bool:
    """这个训练段是不是从别的运行的检查点分出来的。"""
    return bool(((record or {}).get("started_from") or {}).get("fork"))


def check_final_source(saved: dict, method: str) -> None:
    """最终那一遍从哪份检查点接着练（ADR 0021）：探索阶段一遍终点的评测检查点，那一遍自己是从零起的，组别相同。挑的是
    哪一遍由成绩报告核对。对不上时抛 CheckpointRefused。"""
    identity, state = saved["identity"], saved["state"]
    if checkpoint_run_kind(identity) != RUN_EXPLORATION or identity["provenance"]["forked_from"] is not None:
        raise CheckpointRefused("最终那一遍只接探索阶段一遍（从零起的）的检查点")
    if identity["provenance"]["kind"] != KIND_EVALUATION or state["simulation_steps"] != EXPLORATION_END:
        raise CheckpointRefused(f"最终那一遍接的是探索阶段那一遍终点（{EXPLORATION_END:,} 模拟步）的评测检查点，这份是 {state['simulation_steps']:,} 步的 {identity['provenance']['kind']}")
    if identity["structure"]["method"] != method:
        raise CheckpointRefused(f"最终那一遍的组别要和接来的那一遍相同：检查点记的是 {identity['structure']['method']!r}，当前配置是 {method!r}")


def continues_exploration(forked_from: dict, run_kind: str) -> bool:
    """这条运行是最终那一遍、接的是探索阶段一遍的检查点（检查点来历里的 forked_from）。"""
    return run_kind == RUN_FINAL and forked_from.get("run_kind") == RUN_EXPLORATION


def _interruption(out: Path, segment: int, saved: dict | None, source: Path | None) -> dict | None:
    """这个训练段不是正常停下的：给出要记进意外中断记录的那一笔；正常停下的返回 None。

    丢掉的时长是墙钟时间：从要接着训的那份检查点写下的时刻（它比那个训练段开始得早、或者没有检查点时，从那个训练段
    开始的时刻）到那个训练段的记录、每批的统计、每局摘要、计步账本和日志里最后一次改动。丢掉的模拟步只算确认完成了
    的：那个训练段起点的累计模拟步加各台宿主的计步账本，和它收场时记的累计模拟步，取大的（中止时别的宿主已经落账、
    还没回报的完成步只在账本里）。
    """
    record = read_record(out, segment)
    if ended_normally(record):
        return None
    record = record or {}
    directory = segment_directory(out, segment)
    ledgers = sorted((directory / "ledgers").glob("*.ledger"))
    files = [directory / name for name in (SEGMENT_RECORD, "batches.jsonl", "summaries.jsonl")] + ledgers + list((directory / "logs").glob("*"))
    last = max((path.stat().st_mtime for path in files if path.exists()), default=None)
    # 没有记录的训练段（旧的建目录办法下建好目录就被杀）按目录里最早的改动算它开始的时刻。
    opened = record.get("started_at") or min(path.stat().st_mtime for path in [directory, *directory.iterdir()])
    since = max(saved["identity"]["provenance"]["written_at"] if saved else 0.0, opened)
    booked = _segment_start_steps(out, segment, record, saved, source)
    for path in ledgers:
        try:
            booked += read_ledger(path).completed
        except LedgerError:
            pass
    known = max(record.get("simulation_steps") or 0, booked)
    resumed = saved["state"]["simulation_steps"] if saved else 0
    return {
        "segment": segment,
        "result": record.get("result"),
        "detected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "resumed_from": None if source is None else source.name,
        "resumed_simulation_steps": resumed,
        "lost_seconds": None if last is None else max(0.0, last - since),
        "lost_simulation_steps": max(0, known - resumed),
    }


def _segment_start_steps(out: Path, segment: int, record: dict, saved: dict | None, source: Path | None) -> int:
    """训练段起点的累计模拟步。记录里有就用记录里的；记录读不出来（旧的写法下写到一半被杀）时，它是从它开始之前
    最新的那份检查点起的。"""
    if "started_from" in record:
        return (record["started_from"] or {}).get("simulation_steps", 0)
    own = out / CHECKPOINTS_DIRECTORY
    for _, _, path in reversed(list_checkpoints(own)):
        try:
            checkpoint = saved if source is not None and path.resolve() == source.resolve() else read_checkpoint(path)
        except CheckpointError:
            continue
        if checkpoint["identity"]["provenance"]["segment"] < segment:
            return checkpoint["state"]["simulation_steps"]
    # 自己还没有更早的检查点：从零起，或者是分出的运行，从来源起。
    forked = saved is not None and source is not None and source.resolve().parent != own.resolve()
    return saved["state"]["simulation_steps"] if forked else 0


class StopSignals:
    """主控收到 SIGINT 或 SIGTERM：记下来，叫醒正在等的那一轮。一条命令只装一次，训练段和评测之间来的也算。"""

    def __enter__(self) -> StopSignals:
        self.requested = False
        self.wake, self._wake_write = socket.socketpair()
        self._wake_write.setblocking(False)
        self._previous_wakeup = signal.set_wakeup_fd(self._wake_write.fileno())
        self._previous = {number: signal.signal(number, self._on_signal) for number in (signal.SIGINT, signal.SIGTERM)}
        return self

    def __exit__(self, *exc_info: object) -> None:
        for number, handler in self._previous.items():
            signal.signal(number, handler)
        signal.set_wakeup_fd(self._previous_wakeup)
        self.wake.close()
        self._wake_write.close()

    def _on_signal(self, number: int, frame: object) -> None:
        self.requested = True


class DirectoryInUse(Exception):
    """输出目录正被另一条训练或评测命令用着。"""


class RunDirectoryLock:
    """一遍训练的输出目录同时只给一条训练或评测命令用：锁住目录本身（目录要已经在），命令退出时自然放开。另一条命令
    锁着时进入就抛 DirectoryInUse。"""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.descriptor: int | None = None

    def __enter__(self) -> RunDirectoryLock:
        descriptor = os.open(self.out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(descriptor)
            raise DirectoryInUse(f"输出目录 {self.out} 正在用：另一条训练或评测命令还开着") from None
        self.descriptor = descriptor
        return self

    def __exit__(self, *exc_info: object) -> None:
        os.close(self.descriptor)


def check_run_kind(written: str, requested: str) -> None:
    """接着一份检查点训或评：探索阶段的一遍和最终那一遍只接自己的检查点，试跑的检查点也接不成正式训练。"""
    if written != requested and (is_formal(written) or is_formal(requested)):
        raise CheckpointRefused(f"检查点是运行类型 {written!r} 写的，这次是 {requested!r}：正式训练的一遍只接自己的检查点（最终那一遍第一次起时用 --fork-from 接探索阶段挑出的那一遍）")


class _Processes:
    """一轮运行的进程：一个协调进程（训练时是采样端，评测时是评测端），训练时另有学习端，和一组无界面宿主。主控起它们、
    看着它们，认定宿主退出，等协调进程结清之后重启那一台，直到协调进程报收场；然后收掉全部进程，写下这一轮的记录。"""

    coordinator = "sampler"
    uses_learner = True

    def __init__(self, arguments: argparse.Namespace, signals: StopSignals) -> None:
        self.arguments = arguments
        self.signals = signals
        self.out = Path(arguments.out)
        # 对拍记录的目录训练程序不读：它的备份只由留存的命令做（neowmind.retention archive 或 lockstep）。
        self.storage = replace(Storage.from_environment(), lockstep=None)
        self.reserve = arguments.min_free_gb * 2**30
        self.gpu = arguments.device != "cpu"
        # 主控起宿主之前把自己绑到宿主那几个核上（宿主随它），这一轮收场时放回：一条命令里下一轮还从全部可用的核分。
        self.available_cores = os.sched_getaffinity(0)
        cores = physical_cores(self.available_cores)
        pin = len(cores) >= MINIMUM_PHYSICAL_CORES_FOR_PINNING
        self.coordinator_cores = cores[0] if pin else None
        self.learner_cores = cores[1] if pin else None
        self.host_cores = set().union(*cores[2:]) if pin else None
        self.hosts = [_HostProcess(slot) for slot in range(arguments.hosts)]
        self.selector = selectors.DefaultSelector()
        self.sockets: Path | None = None
        self.control: Connection | None = None
        self.processes: dict[str, subprocess.Popen] = {}
        self.pidfds: list[int] = []
        self.telemetry = _Telemetry()
        self.space_stop = False
        self.stop_sent = False
        self.stop_reason: str | None = None
        self.status: dict | None = None
        self.failure: str | None = None

    # ---- 子类给的：协调进程的设置、宿主的命令行、日志放在哪、这一轮的记录 ----

    def _config(self) -> dict:
        raise NotImplementedError

    def _host_command(self, host: _HostProcess) -> list[str]:
        raise NotImplementedError

    def _log_path(self, name: str) -> Path:
        raise NotImplementedError

    def _crash_path(self, name: str) -> Path:
        """宿主在一局当中出错停下时写半截对局记录的地方：name 是这次启动的宿主日志的名字（不带 .log）。"""
        raise NotImplementedError

    def _write_record(self) -> int:
        raise NotImplementedError

    # ----

    @property
    def stop_requested(self) -> bool:
        return self.signals.requested or self.space_stop

    def _check_reserve(self) -> None:
        free = working_free_bytes(self.out, self.storage)
        if free < self.reserve:
            raise RetentionError(f"训练目录所在的盘只剩 {free / 2**30:.1f} GiB，不到留存余量 {self.arguments.min_free_gb:g} GiB：先归档或者腾出地方")

    def _host_limits(self) -> list[str]:
        return ["--entity-limit", str(self.arguments.entity_limit), "--candidate-limit", str(self.arguments.candidate_limit)]

    def _process_record(self) -> dict:
        return {
            "stop_reason": self.stop_reason,
            "hosts": len(self.hosts),
            "host_launches": sum(host.launch for host in self.hosts),
            "host_exit_codes": {str(host.slot): host.exit_codes for host in self.hosts if host.exit_codes},
            "machine": self.telemetry.summary() if self.telemetry.samples else None,
        }

    def _final_status(self) -> dict:
        status = self.status or {"result": RESULT_ERROR, "detail": None}
        if self.failure is not None:
            status = {**status, "result": RESULT_ERROR, "detail": self.failure}
        return status

    def run(self) -> int:
        self.sockets = Path(tempfile.mkdtemp(prefix="neowmind-"))
        self.selector.register(self.signals.wake, selectors.EVENT_READ, ("wake", self.signals.wake))
        try:
            self._start()
            self._supervise()
        except Exception as error:  # 主控自己出了错：照样收掉全部进程，留下记录。
            self.failure = f"{type(error).__name__}: {error}"
        finally:
            self._shut_down()
            self.selector.close()
            shutil.rmtree(self.sockets, ignore_errors=True)
            os.sched_setaffinity(0, self.available_cores)
        code = self._write_record()
        self._retain()
        return code

    def _retain(self) -> None:
        """这一轮收了场：重写曲线数字和各遍的说明，设了另一块盘就归档。归档没做成不改这一轮的结果；下次启动时
        先补做，补不成就不启动。"""
        try:
            report = archive_run(self.out, self.storage)
        except (RetentionError, OSError) as error:
            print(f"归档没做完：{error}", file=sys.stderr)
            return
        if report["archived"]:
            print(f"已归档；备份：{report['backup']}；清掉 {len(report['pruned'])} 项", file=sys.stderr)

    # ---- 起进程 ----

    def _start(self) -> None:
        if self.host_cores is not None:
            os.sched_setaffinity(0, self.host_cores)
        # 给协调进程的设置放在临时目录里：里面有本机路径，不进记录。
        config = self.sockets / "config.json"
        config.write_text(json.dumps({**self._config(), "socket_directory": str(self.sockets)}), encoding="utf-8")
        control = self.sockets / "control.sock"
        coordinator = self._python(self.coordinator, ["--config", str(config)], self.coordinator_cores)
        self.processes[self.coordinator] = coordinator
        deadline = time.monotonic() + 120
        while not control.exists():
            if coordinator.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"{self.coordinator} 进程没有起来，见日志 {self._log_path(self.coordinator).name}")
            time.sleep(0.05)
        if self.uses_learner:
            self.processes["learner"] = self._python("learner_process", ["--control", str(control)], self.learner_cores)
        self.control = Client(str(control), family="AF_UNIX")
        self.control.send(("hello", "master"))
        self.selector.register(self.control, selectors.EVENT_READ, ("control", None))
        for name, process in self.processes.items():
            pidfd = os.pidfd_open(process.pid)
            self.pidfds.append(pidfd)
            self.selector.register(pidfd, selectors.EVENT_READ, (name, process))
        for host in self.hosts:
            self._launch(host)

    def _python(self, module: str, arguments: list[str], cores: set[int] | None) -> subprocess.Popen:
        log = open(self._log_path(module.removesuffix("_process")), "ab")
        try:
            return subprocess.Popen(
                [sys.executable, "-m", f"neowmind.{module}", *arguments],
                cwd=REPOSITORY,
                stdout=log,
                stderr=subprocess.STDOUT,
                preexec_fn=lambda: _enter_child(cores),
            )
        finally:
            log.close()

    def _launch(self, host: _HostProcess) -> None:
        """起这个位置的下一次启动。先告诉协调进程是第几次，它才认得连上来的是谁。"""
        now = time.monotonic()
        host.starts = [started for started in host.starts if now - started < RESTART_WINDOW] + [now]
        if len(host.starts) > RESTART_LIMIT:
            raise RuntimeError(f"位置 {host.slot} 的宿主在 {RESTART_WINDOW:.0f} 秒里起了 {len(host.starts)} 次都没站住")
        host.launch += 1
        self.control.send(("launching", host.slot, host.launch))
        name = f"host-{host.slot:02d}-{host.launch:04d}"
        log = open(self._log_path(name), "ab")
        try:
            host.process = subprocess.Popen(
                [*self._host_command(host), "--crash-record", str(self._crash_path(name))],
                stdout=log,
                stderr=subprocess.STDOUT,
                preexec_fn=lambda: _enter_child(self.host_cores),
            )
        finally:
            log.close()
        host.pidfd = os.pidfd_open(host.process.pid)
        self.selector.register(host.pidfd, selectors.EVENT_READ, ("host", host))

    # ---- 看着它们 ----

    def _supervise(self) -> None:
        next_reading = time.monotonic()
        while self.status is None:
            now = time.monotonic()
            if now >= next_reading:
                self.telemetry.add(read_machine_state(self.gpu))
                self._check_space()
                next_reading = now + TELEMETRY_INTERVAL
            if self.stop_requested and not self.stop_sent:
                self.control.send(("stop",))
                self.stop_sent = True
            for key, _ in self.selector.select(max(0.0, next_reading - time.monotonic())):
                kind, subject = key.data
                if kind == "wake":
                    subject.recv(64)
                elif kind == "control":
                    self._on_control()
                elif kind == "host":
                    self._on_host_exit(subject)
                else:
                    # 协调进程或学习端退出了。收场的消息可能和它同时到：先把控制连接上的读完。
                    self._drain_control()
                    if self.status is None:
                        raise RuntimeError(f"{kind} 进程以 {subject.wait()} 退出，没有收场，见日志")

    def _drain_control(self) -> None:
        try:
            while self.status is None and self.control.poll():
                self._on_control()
        except (EOFError, OSError):
            pass

    def _on_control(self) -> None:
        message = self.control.recv()
        kind = message[0]
        if kind == "kill":
            _, slot, launch = message
            host = self.hosts[slot]
            if host.launch == launch and host.process is not None:
                host.process.kill()
        elif kind == "settled":
            _, slot, launch = message
            host = self.hosts[slot]
            if host.launch == launch and host.process is None and not self.stop_requested:
                self._launch(host)
        elif kind == "finished":
            self.status = message[1]
        else:
            raise RuntimeError(f"{self.coordinator} 发来不认得的消息 {kind!r}")

    def _on_host_exit(self, host: _HostProcess) -> None:
        """一台宿主的进程退出了：收掉它，告诉协调进程。重启要等协调进程回"已结清"。"""
        returncode = host.process.wait()
        self.selector.unregister(host.pidfd)
        os.close(host.pidfd)
        host.process = None
        host.pidfd = None
        host.exit_codes.append(returncode)
        try:
            self.control.send(("exited", host.slot, host.launch, returncode))
        except OSError:
            # 协调进程已经收场、关了连接：它最后那条消息还在连接里。
            self._drain_control()
            if self.status is None:
                raise

    # ---- 收场 ----

    def _shut_down(self) -> None:
        """全部进程退出。宿主直接结束：它们这时都停在等协调进程的地方，或者这一轮已经中止。结束宿主之后才关控制连接：
        协调进程报完收场后等着它关，之后才关和宿主的连接，宿主不会在被结束之前读到断开。"""
        for host in self.hosts:
            if host.process is not None:
                host.process.kill()
                host.process.wait()
                os.close(host.pidfd)
                host.process = None
        if self.control is not None:
            self.control.close()
        deadline = time.monotonic() + SHUTDOWN_WAIT
        for process in self.processes.values():
            try:
                # 正常收场时它们自己退出；没收场就不等了。
                process.wait(max(0.0, deadline - time.monotonic()) if self.status is not None else 0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for pidfd in self.pidfds:
            os.close(pidfd)

    def _check_space(self) -> None:
        """训练目录所在的盘到了留存余量就停下，由作者决定减什么；不自动少留。"""
        if self.stop_requested:
            return
        free = working_free_bytes(self.out, self.storage)
        if free < self.reserve:
            self.stop_reason = f"训练目录所在的盘只剩 {free / 2**30:.1f} GiB，到了留存余量 {self.reserve / 2**30:g} GiB"
            self.space_stop = True


class TrainingSegment(_Processes):
    """一个训练段：采样端、学习端和一组宿主，走到这个训练段的目标（下一个评测点和命令给的目标里近的那个）或者收到停下的
    命令时停下。"""

    def __init__(self, arguments: argparse.Namespace, signals: StopSignals, fork_from: Path | None) -> None:
        """定下这个训练段从哪里起、走到哪里，建它的目录。检查点和当前的配置对不上时抛 CheckpointRefused，正式训练的启动
        条件不满足时抛 StartRefused，这时什么都还没建；之前的训练段归档不成、或者训练目录所在的盘不够留存余量时抛
        RetentionError，这时只补记了意外中断。"""
        super().__init__(arguments, signals)
        out = self.out
        check_stream_name(arguments.stream)
        settings = SamplerSettings(
            stream=arguments.stream,
            segment=1,
            target_steps=arguments.target_steps,
            run_kind=arguments.run_kind,
            method=arguments.method,
            hosts=arguments.hosts,
            gather_wait=arguments.gather_wait_us / 1e6,
            quota_chunk=arguments.quota_chunk,
            step_limit=arguments.step_limit,
            network_size=arguments.network,
            common_length=arguments.common_length,
            device=arguments.device,
            compiled=not arguments.no_compile,
            fp16=not arguments.no_fp16,
            learner_delay=arguments.learner_delay_seconds,
            checkpoint_interval=arguments.checkpoint_interval_seconds,
            milestone_interval=arguments.milestone_interval_seconds,
            checkpoint_write_pause=arguments.checkpoint_write_pause_seconds,
            group_size=arguments.group_size,
        )
        self.learner_settings = LearnerSettings(batch_decisions=arguments.batch_decisions)
        self.candidate = candidate_settings(arguments)
        self.start = start = plan_start(out, settings, fork_from)
        # 以最近的评测点或命令给的目标为这个训练段的目标：到评测点时停下，留评测检查点。冻结权重的试跑不评，走到命令给的
        # 目标或者打完排下的局为止。
        if self.candidate.probe is None:
            stop, evaluation_point = next_stop(settings.run_kind, start.simulation_steps, arguments.target_steps, arguments.evaluation_interval_steps)
        else:
            stop, evaluation_point = arguments.target_steps, False
        self.sampler_settings = replace(
            settings,
            segment=start.segment,
            target_steps=stop,
            evaluation_point=evaluation_point,
            start_steps=start.simulation_steps,
            start_seed_count=start.training_seed_count,
            start_training_seconds=start.training_seconds,
        )
        self.environment = read_environment(self.gpu)
        self.qualification: str | None = None
        self.expected_host: dict | None = None
        self.start_conditions: list[dict] | None = None
        if settings.formal:
            # 正式训练的每个训练段都要满足八条启动条件，逐条核对，任一条不满足就不启动、什么都不写。第 5 条是准入：一遍
            # 只用一份资格检查点，第一个训练段建之前把那一轮资格记进输出目录。
            checked = check_start_conditions(self._formal_launch(start, settings))
            if checked.unmet:
                raise StartRefused(checked)
            path, record, key = checked.admitted
            keep_round(out, record)
            self.qualification, self.expected_host = path.name, expected_host(key)
            self.start_conditions = checked.recorded()
        # 意外中断记在检查点之外：存在检查点里，回退时会跟着一起退回去。先记下再建新的训练段，中间被杀时下次启动照样补记，
        # 已经记过的训练段不重记。
        append_interruptions(out, list(start.interruptions))
        if self.storage.archive is not None and start.segment > 1:
            # 之前的训练段没归档完的（被杀的、上次归档没做成的）先归档，腾出训练目录。
            try:
                archive_run(out, self.storage)
            except OSError as error:
                raise RetentionError(f"之前的训练段归档不成：{error}") from error
        self._check_reserve()
        out.mkdir(parents=True, exist_ok=True)
        host_build = keep_host_build(out, Path(arguments.host))
        self.checkpoints = out / CHECKPOINTS_DIRECTORY
        self.checkpoints.mkdir(exist_ok=True)
        clear_partial(self.checkpoints)
        # 改名之后、删掉旧的之前被杀的那一次会多留一份续训检查点：开训之前就收敛到 3 份。
        prune_resume_checkpoints(self.checkpoints)
        self.directory = segment_directory(out, start.segment)
        # 训练段一开始就留下它从哪里起；收场时补全。没有收场的训练段，记录里的 result 一直是空的。
        self.opening = {
            "result": None,
            "detail": None,
            "stream": settings.stream,
            "segment": start.segment,
            "started_at": time.time(),
            "started_from": start.started_from,
            "formal": settings.formal,
            "run_kind": settings.run_kind,
            "commit": self.environment["commit"],
            "commit_dirty": self.environment["commit_dirty"],
            "software": {key: self.environment[key] for key in ("torch", "triton", "gpu_driver")},
            "hardware": read_hardware(self.gpu),
            "host_build": host_build,
            "qualification": self.qualification,
            "start_conditions": self.start_conditions,
            "settings": {"sampler": asdict(self.sampler_settings), "learner": asdict(self.learner_settings), "candidate": self.candidate.as_dict()},
        }
        self._create_segment()
        write_run_description(out, read_state(out))

    def _formal_launch(self, start: _Start, settings: SamplerSettings) -> Launch:
        """启动条件要核对的东西。"""
        arguments = self.arguments
        return Launch(
            repository=REPOSITORY,
            out=self.out,
            host=Path(arguments.host),
            environment=self.environment,
            key=lambda: current_key(arguments, self.environment, settings.network_size),
            first_segment=start.segment == 1,
            lockstep_pass=arguments.lockstep_pass,
            permutation_pass=arguments.permutation_pass,
            qualification_records=arguments.qualification_records,
            qualification_checkpoint=arguments.qualification_checkpoint,
            run_kind=settings.run_kind,
            method=settings.method,
            fixing_list={
                **fixing_list(settings),
                "network_size": settings.network_size,
                "entity_limit": arguments.entity_limit,
                "candidate_limit": arguments.candidate_limit,
            },
            method_settings=method_settings(settings, self.learner_settings, self.candidate),
            checkpoint=None if start.checkpoint is None else start.checkpoint.name,
            checkpoint_written=start.written,
            stream=settings.stream,
            start_steps=start.simulation_steps,
            target_steps=arguments.target_steps,
            storage=self.storage,
        )

    def _create_segment(self) -> None:
        """训练段的目录连同开头的记录一起出现：先在临时名字下建好、写下记录，再改成正式的名字。建到一半被杀只留下临时
        目录，下次启动时删掉；正式名字下的训练段都有记录。"""
        for stale in self.out.glob("segment-*.partial"):
            shutil.rmtree(stale)
        partial = self.out / f"{self.directory.name}.partial"
        partial.mkdir()
        for name in ("ledgers", "records", "states", "logs"):
            (partial / name).mkdir()
        write_json(partial / SEGMENT_RECORD, self.opening)
        os.replace(partial, self.directory)
        sync_directory(self.out)

    def _config(self) -> dict:
        start = self.start
        return {
            "directory": str(self.directory),
            "sampler": asdict(self.sampler_settings),
            "learner": asdict(self.learner_settings),
            "candidate": self.candidate.as_dict(),
            "checkpoints": {
                "directory": str(self.checkpoints),
                "start": None if start.checkpoint is None else str(start.checkpoint.resolve()),
                "fork": start.fork,
                "environment": self.environment,
            },
            "expected_host": self.expected_host,
        }

    def _host_command(self, host: _HostProcess) -> list[str]:
        return [
            self.arguments.host,
            "serve",
            "--socket",
            str(self.sockets / f"host-{host.slot:02d}.sock"),
            "--ledger",
            str(self.directory / "ledgers" / ledger_name(host.slot, host.launch)),
            "--record-dir",
            str(self.directory / "records"),
            "--state-dir",
            str(self.directory / "states"),
            *self._host_limits(),
        ]

    def _log_path(self, name: str) -> Path:
        return self.directory / "logs" / f"{name}.log"

    def _crash_path(self, name: str) -> Path:
        # 和这次启动的日志同名；计步账本是同一个位置、同一次启动的 slot-…-launch-….ledger。
        return self.directory / "crashes" / f"{name}.record"

    def _write_record(self) -> int:
        """写下这个训练段的记录，返回退出码。"""
        status = self._final_status()
        record = {**self.opening, **status, "ended_at": time.time(), **self._process_record()}
        write_json(self.directory / SEGMENT_RECORD, record)
        print(json.dumps({key: record.get(key) for key in ("result", "detail", "simulation_steps", "batches_learned", "steps_per_second")}, ensure_ascii=False))
        if status["result"] in (RESULT_TARGET, RESULT_STOPPED, RESULT_PROBE):
            return EXIT_OK
        return EXIT_AMBIGUOUS if status["result"] == RESULT_AMBIGUOUS else EXIT_ERROR


class EvaluationSession(_Processes):
    """评测模式的一次启动：评测端和一组宿主，没有学习端。把一份评测检查点上欠着的组评完，或者收到停下的命令时停下
    （已评完的组留着）。结果写在 <输出目录>/evaluations/<检查点的文件名去掉 .pt>/ 下。

    资格生成的一遍和复评另给结果目录和要评的组（只能是开发池的）：只评这几组，不写汇总，收场时不归档。"""

    coordinator = "evaluator"
    uses_learner = False

    def __init__(
        self,
        arguments: argparse.Namespace,
        signals: StopSignals,
        checkpoint: Path,
        *,
        results: Path | None = None,
        groups: list[Group] | None = None,
        admitted_by: str | None = None,
        expected_host: dict | None = None,
    ) -> None:
        """admitted_by 是放行这次评测的通过记录的名字；expected_host 是环境钥匙里由宿主定的几项，评测端握手时核对。
        训练目录所在的盘不够留存余量时抛 RetentionError；这时什么都还没写。"""
        super().__init__(arguments, signals)
        self._check_reserve()
        self.checkpoint = checkpoint
        self.results = results_directory(self.out, checkpoint.name) if results is None else results
        self.groups = groups
        self.admitted_by = admitted_by
        self.expected_host = expected_host
        (self.results / "logs").mkdir(parents=True, exist_ok=True)
        self.session = len(list(self.results.glob("session-*.json"))) + 1
        self.record_path = self.results / f"session-{self.session:04d}.json"
        self.settings = EvaluationSettings(
            hosts=arguments.hosts,
            group_size=arguments.group_size,
            step_limit=arguments.step_limit,
            device=arguments.device,
            fp16=not arguments.no_fp16,
        )
        environment = read_environment(self.gpu)
        # 评测走的模拟步和用的时间记在这里和各组的结果里，不算训练量，也不进累计训练时间。
        self.opening = {
            "result": None,
            "detail": None,
            "checkpoint": checkpoint.name,
            "session": self.session,
            "started_at": time.time(),
            "commit": environment["commit"],
            "commit_dirty": environment["commit_dirty"],
            "software": {key: environment[key] for key in ("torch", "triton", "gpu_driver")},
            "hardware": read_hardware(self.gpu),
            "settings": asdict(self.settings),
            "qualification": admitted_by,
            "groups": None if groups is None else [group.name for group in groups],
        }
        write_json(self.record_path, self.opening)

    def _config(self) -> dict:
        return {
            "checkpoint": str(self.checkpoint.resolve()),
            "results": str(self.results),
            "settings": asdict(self.settings),
            "session": self.session,
            "groups": None if self.groups is None else [[group.pool, group.ascension, group.index, group.size] for group in self.groups],
            "admitted_by": self.admitted_by,
            "expected_host": self.expected_host,
        }

    def _retain(self) -> None:
        # 资格生成的一遍和复评不是这一遍训练的评测：不归档。复评刚评完的每局文件还要拿来比。
        if self.groups is None:
            super()._retain()

    def _host_command(self, host: _HostProcess) -> list[str]:
        # 评测局不计步：没有计步账本，开局消息里的训练段编号是 0。
        return [
            self.arguments.host,
            "serve",
            "--socket",
            str(self.sockets / f"host-{host.slot:02d}.sock"),
            "--record-dir",
            str(self.results / RECORDS),
            "--state-dir",
            str(self.results / STATES),
            *self._host_limits(),
        ]

    def _stem(self, name: str) -> str:
        """这次评测会话里一个进程的文件名（不带后缀）：宿主日志和它的半截对局记录按它配对。"""
        return f"session-{self.session:04d}-{name}"

    def _log_path(self, name: str) -> Path:
        return self.results / "logs" / f"{self._stem(name)}.log"

    def _crash_path(self, name: str) -> Path:
        return self.results / "crashes" / f"{self._stem(name)}.record"

    def _write_record(self) -> int:
        status = self._final_status()
        record = {**self.opening, **status, "ended_at": time.time(), **self._process_record()}
        write_json(self.record_path, record)
        print(json.dumps({key: record.get(key) for key in ("result", "detail", "checkpoint", "groups_done", "groups_left")}, ensure_ascii=False))
        return EXIT_OK if status["result"] in (RESULT_COMPLETED, RESULT_STOPPED) else EXIT_ERROR


def current_key(arguments: argparse.Namespace, environment: dict, network_size: str) -> dict:
    """这次启动的环境钥匙：主控读的环境各项，加网络档位、每组局数、帧的上限、单局步数上限、设备和 fp16。"""
    return environment_key(
        environment,
        network_size=network_size,
        group_size=arguments.group_size,
        entity_limit=arguments.entity_limit,
        candidate_limit=arguments.candidate_limit,
        step_limit=arguments.step_limit,
        device=arguments.device,
        fp16=not arguments.no_fp16,
    )


def check_formal_evaluation(run_kind: str, identity: dict, key: dict) -> None:
    """正式训练的评测检查点只照它定数清单里记下的每组局数、单局步数上限和帧的上限评。在准入之前查：另有这把钥匙的
    通过记录也不能豁免。"""
    if not is_formal(run_kind):
        return
    written = identity["written"]["fixing_list"]
    names = ("group_size", "step_limit", "entity_limit", "candidate_limit")
    changed = "；".join(f"{name} 从 {written.get(name)!r} 变成 {key[name]!r}" for name in names if written.get(name) != key[name])
    if changed:
        raise EvaluationRefused(f"正式训练的评测检查点只照它记下的定数清单评：{changed}")


def check_formal_source(environment: dict, host: Path) -> None:
    """正式训练的评测检查点（训练命令补评的和单独评测的都算）只在启动条件第 1 条满足时评：评测局的对局记录要公开给别人
    重走，重走拿这次启动的 commit 构建宿主，所以宿主要在这个 commit 上、工作区没有改动时构建，这个 commit 也要在
    origin/main 的历史里。在准入之前查。"""
    try:
        committed(REPOSITORY, environment, host)
    except Unmet as unmet:
        raise EvaluationRefused(f"正式训练的评测检查点只在启动条件第 1 条满足时评：{unmet.detail}") from None


def evaluate_checkpoint(
    arguments: argparse.Namespace, signals: StopSignals, out: Path, index: dict, name: str, *, again: bool = False
) -> tuple[int, dict | None]:
    """评一份评测检查点上欠着的组，返回退出码和评测模式收场时的状态（没开评时是 None）。

    常规评测先过准入、再做复评，都过了才开评，每一组的结果记下放行它的通过记录。这份检查点上已评的组是另一把钥匙下
    准入的时不混着补评，抛 EvaluationRefused。定数试跑写的评测检查点上的是定数采样评测：不经准入、不复评，结果里没有
    通过记录。没过准入抛 QualificationError，这时什么都没写；复评不同也抛它，这时只留下复评自己的结果。

    again 是重评（evaluate --again）：这份检查点已评完，或者已评的组是另一把钥匙下准入的、或是用别的办法选动作评的，
    才可以。复评做在<规范目录>.again/ 里；准入、复评都放行了，才把规范目录里原有的结果整个移到同级的历史目录，复评那个
    目录换成规范目录，在里面从头评。不放行时规范目录不动。"""
    entry = index[name]
    checkpoint = out / CHECKPOINTS_DIRECTORY / name
    results = results_directory(out, name)
    if entry["run_kind"] == RUN_FIXING:
        if again:
            check_finished(results, entry, arguments.group_size)
            move_results(out, results, history_directory(results))
        session = EvaluationSession(arguments, signals, checkpoint)
        return session.run(), session.status
    identity = read_checkpoint(checkpoint)["identity"]
    formal = is_formal(entry["run_kind"])
    environment = read_environment(arguments.device != "cpu")
    if formal:
        check_round_kept(out, first=False)
    key = current_key(arguments, environment, identity["structure"]["network_size"])
    check_formal_evaluation(entry["run_kind"], identity, key)
    if formal:
        check_formal_source(environment, Path(arguments.host))
    path, record = admit(arguments.qualification_records, arguments.qualification_checkpoint, key)
    # 正式训练先查这次的通过记录和这一遍是不是同一轮资格：轮次不对是要找作者的事，不让"别的钥匙已有组"的提示盖住它。
    if formal:
        keep_round(out, record)
    others = other_admissions(results, path.name)
    if again and not others:
        check_finished(results, entry, arguments.group_size)
    if not again and others:
        raise EvaluationRefused(
            f"{name} 上已评的组是另一把钥匙下准入的（放行它们的通过记录：{'、'.join(other or '无' for other in others)}；这次是 {path.name}）："
            "不混着补评。要在这把钥匙下重取这份检查点的读数，用 evaluate --again"
        )
    host = expected_host(key)
    staging = again_directory(results) if again else results
    stopped = recheck(arguments, signals, out, index, entry, record, host, staging / RECHECKS)
    if stopped is not None:
        return stopped
    if again:
        move_results(out, results, history_directory(results))
        move_results(out, staging, results)
    session = EvaluationSession(arguments, signals, checkpoint, admitted_by=path.name, expected_host=host)
    return session.run(), session.status


def check_finished(results: Path, entry: dict, group_size: int) -> None:
    """重评前：这份检查点上已评的组和这次是同一把钥匙（或者都不经准入）、也是用同一种办法选动作评的时，要已经评完。
    还欠着组抛 EvaluationRefused。"""
    if not results.is_dir() or (
        not played_otherwise(results) and owed_groups(results, entry["run_kind"], entry["simulation_steps"], group_size)
    ):
        raise EvaluationRefused(
            f"{entry['name']} 还欠着组，已评的组和这次是同一把钥匙下的（或者都不经准入）：用普通补评接着评。--again 只给已经评完、"
            "已评的组是另一把钥匙下准入的、或者已评的组是用别的办法选动作评的检查点"
        )


def recheck(
    arguments: argparse.Namespace, signals: StopSignals, out: Path, index: dict, entry: dict, record: dict, host: dict, directory: Path
) -> tuple[int, dict | None] | None:
    """每次评测开评之前的复评：重评开发池的第一组（两个进阶），和存下的每步分数逐位比。这一遍里有过了准入评过的上一个
    评测检查点时重评它、和它存下的比（补评时是正在补的这一份之前的那一个）；没有时在资格检查点上重评、和通过记录里的比。
    复评的结果写在 directory/recheck-<序号>/ 下。相同返回 None；复评没评完（停下了或出错）返回它的退出码和状态；不同抛
    Different。"""
    previous = admitted_evaluation_before(out, index, entry["sequence"])
    if previous is None:
        checkpoint = arguments.qualification_checkpoint
        reference = record_traces(record)
        source = "通过记录里资格检查点上的第一组"
    else:
        checkpoint = out / CHECKPOINTS_DIRECTORY / previous["name"]
        reference = stored_first_group(results_directory(out, previous["name"]))
        source = f"上一个评测检查点 {previous['name']} 存下的第一组"
    results = directory / f"recheck-{len(list(directory.glob('recheck-*'))) + 1:04d}"
    groups = first_groups(arguments.group_size)
    session = EvaluationSession(arguments, signals, checkpoint, results=results, groups=groups, expected_host=host)
    code = session.run()
    if code != EXIT_OK or session.status is None or session.status["result"] != RESULT_COMPLETED:
        return code, session.status
    compare_recheck(results, groups, reference, source)
    print(f"复评和{source}逐位相同", file=sys.stderr)
    return None


def checkpoint_index(out: Path) -> dict:
    """这一遍的检查点索引（见 retention.index_checkpoints）：新的检查点各读一次记进去，读过的不再读。"""
    state = read_state(out)
    before = len(state["checkpoints"])
    index_checkpoints(out, state)
    if len(state["checkpoints"]) != before:
        write_state(out, state)
    return state["checkpoints"]


def run_command(arguments: argparse.Namespace) -> int:
    """一条训练命令：先把欠着的评测补完，再起训练段；训练段停在评测点上就评那一份评测检查点，评完接着训，直到走到目标、
    收到停下的命令、出错，或者最终那一遍有一段的放行评测没过。"""
    out = Path(arguments.out)
    fork_from = None if arguments.fork_from is None else Path(arguments.fork_from)
    # 输出目录先建好再锁上，从一开始就不让另一条命令进来。建了就不删：被拒绝的命令留下一个空目录，锁住的目录不会被
    # 别的命令删掉换成另一个。
    out.mkdir(parents=True, exist_ok=True)
    with StopSignals() as signals, RunDirectoryLock(out):
        return _run_rounds(arguments, signals, out, fork_from)


def _run_rounds(arguments: argparse.Namespace, signals: StopSignals, out: Path, fork_from: Path | None) -> int:
    """锁着输出目录，一轮一轮地补评测、起训练段。"""
    worked = False
    while not signals.requested:
        index = checkpoint_index(out)
        owed = owed_evaluations(out, index, arguments.group_size)
        if owed:
            # 欠着的评测也只给这一遍自己的运行类型补：换了运行类型的命令在开评之前就拒绝。
            check_run_kind(owed[0]["run_kind"], arguments.run_kind)
            code, status = evaluate_checkpoint(arguments, signals, out, index, owed[0]["name"])
            worked = True
            if code != EXIT_OK or status is None or status["result"] != RESULT_COMPLETED:
                return code
            continue
        # 评完了却没有汇总的（写汇总之前被杀），从组的结果补写，不重打组。
        write_missing_summaries(out, index, arguments.group_size)
        latest = latest_checkpoint(out / CHECKPOINTS_DIRECTORY)
        steps = 0 if latest is None else index[latest.name]["simulation_steps"]
        if worked and steps >= arguments.target_steps:
            return EXIT_OK
        if arguments.run_kind == RUN_FINAL:
            # 放行评测没评完或者没过就不跑下一段。
            block = final_stage_block(out, index, steps, arguments.group_size)
            if block is not None:
                print(f"最终那一遍不跑下一段：{block}", file=sys.stderr)
                return EXIT_RELEASE
        segment = TrainingSegment(arguments, signals, fork_from)
        # 分出的运行写下自己的检查点之后，接着训不再带 --fork-from。
        fork_from = None
        worked = True
        code = segment.run()
        if arguments.probe is not None:
            # 冻结权重的试跑只有一个训练段，不评、不接着训。
            return code
        if code != EXIT_OK or segment.status is None or segment.status["result"] != RESULT_TARGET:
            return code
    return EXIT_OK


def candidate_settings(arguments: argparse.Namespace) -> CandidateSettings:
    return CandidateSettings(
        perturbation=arguments.perturbation,
        pair_weight=arguments.pair_weight,
        pair_weight_target_ratio=arguments.pair_weight_target_ratio,
        pair_weight_rescale_at=arguments.pair_weight_rescale_at,
        probe=arguments.probe,
        probe_seeds=arguments.probe_seeds,
        probe_perturbations=tuple(arguments.probe_perturbations or ()),
    )


def candidate_problem(arguments: argparse.Namespace) -> str | None:
    """组别、候选做法的几个数和试跑的打法放在一起对不上时说哪里不对；对得上返回 None。两个数取多少不归这里管。"""
    method, candidate = arguments.method, candidate_settings(arguments)
    rescale = (candidate.pair_weight_target_ratio, candidate.pair_weight_rescale_at)
    if method == METHOD_CONTROL:
        if candidate != CandidateSettings():
            return "对照组不带候选做法的几个数，也不做候选做法的试跑"
        return None
    if candidate.probe is not None:
        if method != METHOD_PREFERRED:
            return "候选做法的试跑打的是首选的镜像对：要 --method preferred"
        if arguments.run_kind != RUN_TRIAL or arguments.fork_from is None:
            return "候选做法的试跑是试跑，要 --run-kind trial 和 --fork-from（冻结的那份检查点）"
        if candidate.probe_seeds is None or candidate.probe_seeds < 1:
            return "试跑要给 --probe-seeds（正数）：打到训练种子的这个计数为止"
        if candidate.pair_weight is not None or rescale != (None, None):
            return "试跑冻结权重，不走整局回报那一步：不给 --pair-weight 和接续试跑的缩放"
        if candidate.probe == PROBE_PRE_CHECK:
            if candidate.perturbation is not None or not candidate.probe_perturbations or min(candidate.probe_perturbations) <= 0:
                return "预查用 --probe-perturbations 给各档扰动幅度（正数），不给 --perturbation"
            return None
        if candidate.probe_perturbations:
            return "信号检查只在 --perturbation 那一档上查，不给 --probe-perturbations"
    elif candidate.probe_seeds is not None or candidate.probe_perturbations:
        return "--probe-seeds 和 --probe-perturbations 只给候选做法的试跑"
    if candidate.perturbation is None or candidate.perturbation <= 0:
        return "候选做法要给 --perturbation（正数，nat）"
    if method == METHOD_ALTERNATIVE:
        if candidate.pair_weight is not None or rescale != (None, None):
            return "备选只加整局偏好，没有整局回报那一步：不给 --pair-weight 和接续试跑的缩放"
        return None
    if candidate.probe is None and (candidate.pair_weight is None or candidate.pair_weight <= 0):
        return "首选要给 --pair-weight（正数）"
    if None in rescale and rescale != (None, None):
        return "--pair-weight-target-ratio 和 --pair-weight-rescale-at 要一起给"
    if rescale != (None, None):
        if arguments.run_kind != RUN_TRIAL:
            return "接续试跑中途缩放整局回报那一项的权重只给试跑"
        if candidate.pair_weight_target_ratio <= 0 or candidate.pair_weight_rescale_at < 1:
            return "--pair-weight-target-ratio 和 --pair-weight-rescale-at 都要是正数"
    return None


def host_executable(value: str) -> str:
    """宿主换成起进程时实际用的那个文件的绝对路径：带目录的按当前目录，只给文件名的照起进程的规矩在 PATH 上找。核对的、
    存下的和起的都是它，不会一处按当前目录找、一处按 PATH 找。PATH 上找不到时原样留下：用不着起宿主的（比如只补写
    汇总）照常走，要起宿主时起不来就报错。"""
    if os.sep in value or (os.altsep is not None and os.altsep in value):
        return os.path.abspath(value)
    found = shutil.which(value)
    return value if found is None else os.path.abspath(found)


def add_process_arguments(parser: argparse.ArgumentParser, defaults: SamplerSettings) -> None:
    """训练和评测共用的几项：宿主、宿主数、单局步数上限、帧的上限、每组局数、设备、fp16、留存余量。"""
    parser.add_argument("--host", required=True, type=host_executable, help="宿主的可执行文件")
    parser.add_argument("--hosts", type=int, default=defaults.hosts)
    parser.add_argument("--step-limit", type=int, default=defaults.step_limit, help="单局步数上限，训练局和评测局都用它")
    parser.add_argument("--entity-limit", type=int, default=DEFAULT_ENTITY_LIMIT, help="帧的实体记录条数上限，交给宿主")
    parser.add_argument("--candidate-limit", type=int, default=DEFAULT_CANDIDATE_LIMIT, help="帧的候选动作个数上限，交给宿主")
    parser.add_argument("--group-size", type=int, default=defaults.group_size, help="评测的每组局数 G")
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=DEFAULT_MIN_FREE_GB,
        help="训练目录所在的盘（和 NEOWMIND_WORKING_DISKS 列的几处）至少留多少 GiB：启动时不到就拒绝，运行当中到了就停下",
    )
    parser.add_argument(
        "--qualification-records",
        type=Path,
        help="通过记录的目录：每一轮资格（一份资格检查点加开发池的种子文件）一个子目录，一把环境钥匙一条记录",
    )
    parser.add_argument("--qualification-checkpoint", type=Path, help="资格检查点：资格生成评的、复评在没有上一个评测检查点时重评的那一份")


def report_qualification(error: QualificationError | StartRefused) -> int:
    """评测资格没过、或者正式训练的启动条件不满足：其中有要停下找作者的报出来、退出码 5；别的（含没有通过记录）是拒绝
    启动，退出码 1。"""
    print(f"{'停下找作者' if error.stop else '拒绝启动'}：{error}", file=sys.stderr)
    return EXIT_QUALIFICATION if error.stop else EXIT_ERROR


def main(argv: list[str] | None = None) -> int:
    defaults = SamplerSettings(stream="", segment=1, target_steps=0)
    parser = argparse.ArgumentParser(
        description="起主控、采样端、学习端和一组无界面宿主，用对照组或候选做法训练；到评测点时停下训练、评完接着训。"
        "输出目录里有检查点时先补完欠着的评测，再从最新的一份接着训"
    )
    add_process_arguments(parser, defaults)
    parser.add_argument("--out", required=True, help="这一遍的输出目录；训练段写在它下面的 segment-<序号> 里，检查点写在 checkpoints 里")
    parser.add_argument("--stream", required=True, help="这一遍的流名：训练种子、网络初始化和各处随机数的起点都由它定")
    parser.add_argument("--target-steps", type=int, required=True, help="累计模拟步走到这里停下")
    parser.add_argument(
        "--run-kind",
        choices=RUN_KINDS,
        default=RUN_TRIAL,
        help="运行类型：trial 试跑；fixing 定数试跑（到评测点只留评测检查点，不自动评）；exploration 探索阶段的一遍；"
        "final 最终那一遍。后两种是正式训练",
    )
    parser.add_argument(
        "--fork-from", help="试跑，和最终那一遍（接探索阶段挑出的那一遍终点的评测检查点）：从另一条运行的这份检查点分出这一次运行，要用新的流名和还没有训练段、检查点的输出目录"
    )
    parser.add_argument("--method", choices=METHODS, default=METHOD_CONTROL, help="组别：control 对照组；preferred 首选；alternative 备选")
    parser.add_argument("--perturbation", type=float, help="候选做法：扰动幅度 τ，nat")
    parser.add_argument("--pair-weight", type=float, help="首选：整局回报那一项的权重 η（起始值）")
    parser.add_argument(
        "--pair-weight-target-ratio",
        type=float,
        help="接续试跑：累计模拟步到 --pair-weight-rescale-at 时，按之前各批整局回报那一步与 PPO 挪动战斗外那组权重的长度之比的"
        "平均，把权重按比例缩放到这个比值，只缩放一次",
    )
    parser.add_argument("--pair-weight-rescale-at", type=int, help="接续试跑：在这个累计模拟步上缩放整局回报那一项的权重")
    parser.add_argument(
        "--probe",
        choices=PROBES,
        help="候选做法的试跑，在 --fork-from 那份检查点冻结的原始权重上打：signal_check 信号检查；pre_check 预查",
    )
    parser.add_argument("--probe-seeds", type=int, help="试跑：打到训练种子的这个计数为止")
    parser.add_argument("--probe-perturbations", type=float, nargs="+", help="预查：各档扰动幅度")
    parser.add_argument("--gather-wait-us", type=float, default=defaults.gather_wait * 1e6, help="攒批等待，微秒")
    parser.add_argument("--network", default=defaults.network_size, help="网络档位")
    parser.add_argument("--common-length", type=int, default=defaults.common_length, help="采样端前向的常用档")
    parser.add_argument("--quota-chunk", type=int, default=defaults.quota_chunk, help="每次回宿主时把它手上的额度补到多少步")
    parser.add_argument("--no-compile", action="store_true", help="采样端的前向不编译")
    parser.add_argument("--batch-decisions", type=int, default=LearnerSettings().batch_decisions, help="只给验收和测试：一批的网络决策数")
    parser.add_argument("--learner-delay-seconds", type=float, default=0.0, help="只给验收和测试：学习端每学完一批多睡这么久")
    parser.add_argument(
        "--checkpoint-interval-seconds", type=float, default=defaults.checkpoint_interval, help="只给验收和测试：隔多久写一份续训检查点"
    )
    parser.add_argument(
        "--milestone-interval-seconds", type=float, default=defaults.milestone_interval, help="只给验收和测试：累计训练时间每过多久留一份里程碑检查点"
    )
    parser.add_argument("--checkpoint-write-pause-seconds", type=float, default=0.0, help="只给验收和测试：检查点写到一半时停这么久")
    parser.add_argument(
        "--evaluation-interval-steps",
        type=int,
        default=EVALUATION_INTERVAL,
        help="只给验收和测试的试跑：累计模拟步每到它的倍数是一个评测点；正式训练不能改",
    )
    parser.add_argument(
        "--lockstep-pass",
        type=Path,
        help="正式训练：对拍重比的通过记录（neowmind.lockstep_all 写的），要在启动用的 commit 上重比、覆盖面达到硬下限",
    )
    parser.add_argument("--permutation-pass", type=Path, help="正式训练：置换测试的通过记录（宿主的 check-permutation 写的），要在启动用的 commit 上做")
    arguments = parser.parse_args(argv)
    if arguments.target_steps < 1 or arguments.hosts < 1 or arguments.group_size < 1 or arguments.evaluation_interval_steps < 1:
        parser.error("--target-steps、--hosts、--group-size 和 --evaluation-interval-steps 都要是正数")
    if arguments.checkpoint_interval_seconds <= 0 or arguments.milestone_interval_seconds <= 0:
        parser.error("写检查点的两个间隔都要是正数")
    if is_formal(arguments.run_kind) and arguments.evaluation_interval_steps != EVALUATION_INTERVAL:
        parser.error("正式训练的评测点不能改")
    end = run_end(arguments.run_kind)
    if end is not None and arguments.target_steps > end:
        parser.error(f"{arguments.run_kind} 这种运行最多走到 {end} 模拟步")
    if (problem := candidate_problem(arguments)) is not None:
        parser.error(problem)
    # 走得到评测点、到点要评的运行：宿主数和每组局数要在开训之前就评得起，不等训到评测点才发现。冻结权重的试跑不评。
    if arguments.run_kind != RUN_FIXING and arguments.probe is None and arguments.target_steps >= arguments.evaluation_interval_steps:
        problem = group_size_problem(arguments.run_kind, arguments.hosts, arguments.group_size)
        if problem is not None:
            parser.error(f"这遍训练到评测点时评不了：{problem}")
    try:
        return run_command(arguments)
    except (CheckpointRefused, CheckpointError, RetentionError, EvaluationRefused, PoolError, DirectoryInUse) as error:
        print(f"拒绝启动：{error}", file=sys.stderr)
        return EXIT_ERROR
    except (QualificationError, StartRefused) as error:
        return report_qualification(error)


if __name__ == "__main__":
    sys.exit(main())
