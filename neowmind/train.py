"""主控：一条命令起采样端、学习端和一组无界面宿主，训练一个训练段，累计模拟步走到目标或者收到停下的命令时停下。

    uv run python -m neowmind.train --host <neowmind-host> --out <目录> --stream <流名> --target-steps <目标>

输出目录里已经有检查点时，从最新的一份接着训；没有时从零起。--fork-from 从另一条运行的检查点分出这一次运行。

主控只管进程：定这个训练段从哪里起，起、停、认定宿主退出、在采样端结清之后重启那一台。计步、批位和权重都不经过它。
进程结构、停下的顺序和检查点写在 docs/training-design.md 的"训练程序的进程""停下""检查点"几节。
"""

from __future__ import annotations

import argparse
import ctypes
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

from neowmind.checkpoint import (
    CheckpointError,
    CheckpointRefused,
    check_start,
    clear_partial,
    latest_checkpoint,
    list_checkpoints,
    read_checkpoint,
    settings_changes,
)
from neowmind.files import sync_directory, write_json
from neowmind.learner import LearnerSettings
from neowmind.retention import (
    CHECKPOINTS_DIRECTORY,
    SEGMENT_RECORD,
    RetentionError,
    Storage,
    append_interruptions,
    archive_run,
    check_stream_name,
    ended_normally,
    keep_host_build,
    read_interruptions,
    read_record,
    read_state,
    segment_directory,
    segment_numbers,
    working_free_bytes,
    write_run_description,
)
from neowmind.sampler import (
    RESULT_AMBIGUOUS,
    RESULT_ERROR,
    RESULT_STOPPED,
    RESULT_TARGET,
    SamplerSettings,
    fixing_list,
    ledger_name,
    method_settings,
)
from neowmind.step_account import LedgerError, read_ledger

REPOSITORY = Path(__file__).resolve().parents[1]
# 退出码：正常停下（走到目标或收到停下的命令）是 0；留下没法认定的在途动作是 3，这个训练段不产生新的训练状态。
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_AMBIGUOUS = 3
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
    dirty = _output("git", "-C", str(REPOSITORY), "status", "--porcelain")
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


def plan_start(out: Path, settings: SamplerSettings, learner_settings: LearnerSettings, fork_from: Path | None) -> _Start:
    """看输出目录里有什么，定这个训练段从哪里起。检查点和当前的配置对不上时抛 CheckpointRefused；这里什么都不写。"""
    checkpoints = out / CHECKPOINTS_DIRECTORY
    segments = segment_numbers(out)
    segment = segments[-1] + 1 if segments else 1
    first = read_record(out, segments[0]) if segments else None
    fork = fork_from is not None
    if fork:
        if settings.formal:
            raise CheckpointRefused("正式训练的每一遍都从零起，不从检查点分出")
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
    if settings.formal and provenance["forked_from"] is not None:
        raise CheckpointRefused("正式训练的每一遍都从零起：这条运行是从检查点分出来的")
    if state["simulation_steps"] >= settings.target_steps:
        raise CheckpointRefused(f"检查点的累计模拟步已经是 {state['simulation_steps']}，不小于目标 {settings.target_steps}")
    current = {"fixing_list": fixing_list(settings), "method_settings": method_settings(settings, learner_settings)}
    changes = settings_changes(saved["identity"]["written"], current, partial=True)
    if changes and settings.formal:
        changed = "；".join(f"{key} 从 {before!r} 变成 {now!r}" for key, (before, now) in changes.items())
        raise CheckpointRefused(f"正式训练里定数清单各数和取法各数要和检查点里记下的一样：{changed}")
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
    )


def _started_as_fork(record: dict | None) -> bool:
    """这个训练段是不是从别的运行的检查点分出来的。"""
    return bool(((record or {}).get("started_from") or {}).get("fork"))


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


class Master:
    def __init__(self, arguments: argparse.Namespace) -> None:
        """定下这个训练段从哪里起，建它的目录。检查点和当前的配置对不上时抛 CheckpointRefused，这时什么都还没建；
        之前的训练段归档不成、或者训练目录所在的盘不够留存余量时抛 RetentionError，这时只补记了意外中断。"""
        self.arguments = arguments
        self.out = out = Path(arguments.out)
        # 对拍记录的目录训练程序不读：它的备份只由留存的命令做（neowmind.retention archive 或 lockstep）。
        self.storage = replace(Storage.from_environment(), lockstep=None)
        check_stream_name(arguments.stream)
        settings = SamplerSettings(
            stream=arguments.stream,
            segment=1,
            target_steps=arguments.target_steps,
            formal=arguments.formal,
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
        )
        self.learner_settings = LearnerSettings(batch_decisions=arguments.batch_decisions)
        fork_from = None if arguments.fork_from is None else Path(arguments.fork_from)
        self.start = start = plan_start(out, settings, self.learner_settings, fork_from)
        self.sampler_settings = replace(
            settings,
            segment=start.segment,
            start_steps=start.simulation_steps,
            start_seed_count=start.training_seed_count,
            start_training_seconds=start.training_seconds,
        )
        # 意外中断记在检查点之外：存在检查点里，回退时会跟着一起退回去。先记下再建新的训练段，中间被杀时下次启动照样补记，
        # 已经记过的训练段不重记。
        append_interruptions(out, list(start.interruptions))
        if self.storage.archive is not None and start.segment > 1:
            # 之前的训练段没归档完的（被杀的、上次归档没做成的）先归档，腾出训练目录。
            try:
                archive_run(out, self.storage)
            except OSError as error:
                raise RetentionError(f"之前的训练段归档不成：{error}") from error
        self.reserve = arguments.min_free_gb * 2**30
        free = working_free_bytes(out, self.storage)
        if free < self.reserve:
            raise RetentionError(f"训练目录所在的盘只剩 {free / 2**30:.1f} GiB，不到留存余量 {arguments.min_free_gb:g} GiB：先归档或者腾出地方")
        gpu = settings.device != "cpu"
        self.environment = read_environment(gpu)
        out.mkdir(parents=True, exist_ok=True)
        host_build = keep_host_build(out, Path(arguments.host))
        self.checkpoints = out / CHECKPOINTS_DIRECTORY
        self.checkpoints.mkdir(exist_ok=True)
        clear_partial(self.checkpoints)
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
            "commit": self.environment["commit"],
            "commit_dirty": self.environment["commit_dirty"],
            "software": {key: self.environment[key] for key in ("torch", "triton", "gpu_driver")},
            "hardware": read_hardware(gpu),
            "host_build": host_build,
            "settings": {"sampler": asdict(self.sampler_settings), "learner": asdict(self.learner_settings)},
        }
        self._create_segment()
        write_run_description(out, read_state(out))
        self.sockets = Path(tempfile.mkdtemp(prefix="neowmind-"))
        cores = physical_cores(os.sched_getaffinity(0))
        pin = len(cores) >= MINIMUM_PHYSICAL_CORES_FOR_PINNING
        self.sampler_cores = cores[0] if pin else None
        self.learner_cores = cores[1] if pin else None
        self.host_cores = set().union(*cores[2:]) if pin else None
        self.hosts = [_HostProcess(slot) for slot in range(arguments.hosts)]
        self.selector = selectors.DefaultSelector()
        self.control: Connection | None = None
        self.sampler: subprocess.Popen | None = None
        self.learner: subprocess.Popen | None = None
        self.telemetry = _Telemetry()
        self.stop_requested = False
        self.stop_sent = False
        self.stop_reason: str | None = None
        self.status: dict | None = None
        self.failure: str | None = None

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

    def _write_json(self, record: dict) -> None:
        write_json(self.directory / SEGMENT_RECORD, record)

    def run(self) -> int:
        wake_read, wake_write = socket.socketpair()
        wake_write.setblocking(False)
        previous_wakeup = signal.set_wakeup_fd(wake_write.fileno())
        previous = {number: signal.signal(number, self._on_signal) for number in (signal.SIGINT, signal.SIGTERM)}
        self.selector.register(wake_read, selectors.EVENT_READ, ("wake", wake_read))
        try:
            self._start()
            self._supervise()
        except Exception as error:  # 主控自己出了错：照样收掉全部进程，留下记录。
            self.failure = f"{type(error).__name__}: {error}"
        finally:
            self._shut_down()
            for number, handler in previous.items():
                signal.signal(number, handler)
            signal.set_wakeup_fd(previous_wakeup)
            wake_read.close()
            wake_write.close()
            shutil.rmtree(self.sockets, ignore_errors=True)
        code = self._write_record()
        self._retain()
        return code

    def _retain(self) -> None:
        """训练段收了场：重写曲线数字和各遍的说明，设了另一块盘就归档。归档没做成不改这个训练段的结果；下次启动时
        先补做，补不成就不启动。"""
        try:
            report = archive_run(self.out, self.storage)
        except (RetentionError, OSError) as error:
            print(f"归档没做完：{error}", file=sys.stderr)
            return
        if report["archived"]:
            print(f"已归档；备份：{report['backup']}；清掉 {len(report['pruned'])} 项", file=sys.stderr)

    def _on_signal(self, number: int, frame: object) -> None:
        self.stop_requested = True

    # ---- 起进程 ----

    def _start(self) -> None:
        if self.host_cores is not None:
            os.sched_setaffinity(0, self.host_cores)
        # 给采样端的设置放在临时目录里：里面有本机路径，不进训练段的记录。
        start = self.start
        config = self.sockets / "config.json"
        config.write_text(
            json.dumps(
                {
                    "directory": str(self.directory),
                    "socket_directory": str(self.sockets),
                    "sampler": asdict(self.sampler_settings),
                    "learner": asdict(self.learner_settings),
                    "checkpoints": {
                        "directory": str(self.checkpoints),
                        "start": None if start.checkpoint is None else str(start.checkpoint.resolve()),
                        "fork": start.fork,
                        "environment": self.environment,
                    },
                }
            ),
            encoding="utf-8",
        )
        control = self.sockets / "control.sock"
        self.sampler = self._python("sampler", ["--config", str(config)], self.sampler_cores)
        deadline = time.monotonic() + 120
        while not control.exists():
            if self.sampler.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("采样端没有起来，见 logs/sampler.log")
            time.sleep(0.05)
        self.learner = self._python("learner_process", ["--control", str(control)], self.learner_cores)
        self.control = Client(str(control), family="AF_UNIX")
        self.control.send(("hello", "master"))
        self.selector.register(self.control, selectors.EVENT_READ, ("control", None))
        for name, process in (("sampler", self.sampler), ("learner", self.learner)):
            self.selector.register(os.pidfd_open(process.pid), selectors.EVENT_READ, (name, process))
        for host in self.hosts:
            self._launch(host)

    def _python(self, module: str, arguments: list[str], cores: set[int] | None) -> subprocess.Popen:
        log = open(self.directory / "logs" / f"{module.removesuffix('_process')}.log", "ab")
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
        """起这个位置的下一次启动。先告诉采样端是第几次，它才认得连上来的是谁。"""
        now = time.monotonic()
        host.starts = [started for started in host.starts if now - started < RESTART_WINDOW] + [now]
        if len(host.starts) > RESTART_LIMIT:
            raise RuntimeError(f"位置 {host.slot} 的宿主在 {RESTART_WINDOW:.0f} 秒里起了 {len(host.starts)} 次都没站住")
        host.launch += 1
        self.control.send(("launching", host.slot, host.launch))
        log = open(self.directory / "logs" / f"host-{host.slot:02d}-{host.launch:04d}.log", "ab")
        try:
            host.process = subprocess.Popen(
                [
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
                ],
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
                self.telemetry.add(read_machine_state(self.sampler_settings.device != "cpu"))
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
                    # 采样端或学习端退出了。收场的消息可能和它同时到：先把控制连接上的读完。
                    self._drain_control()
                    if self.status is None:
                        raise RuntimeError(f"{kind} 进程以 {subject.wait()} 退出，训练段没有收场，见 logs/")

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
            raise RuntimeError(f"采样端发来不认得的消息 {kind!r}")

    def _on_host_exit(self, host: _HostProcess) -> None:
        """一台宿主的进程退出了：收掉它，告诉采样端。重启要等采样端回"已结清"。"""
        returncode = host.process.wait()
        self.selector.unregister(host.pidfd)
        os.close(host.pidfd)
        host.process = None
        host.pidfd = None
        host.exit_codes.append(returncode)
        try:
            self.control.send(("exited", host.slot, host.launch, returncode))
        except OSError:
            # 采样端已经收场、关了连接：它最后那条消息还在连接里。
            self._drain_control()
            if self.status is None:
                raise

    # ---- 收场 ----

    def _shut_down(self) -> None:
        """全部进程退出。宿主直接结束：它们这时都停在等采样端的地方，或者这个训练段已经中止。"""
        for host in self.hosts:
            if host.process is not None:
                host.process.kill()
                host.process.wait()
                os.close(host.pidfd)
                host.process = None
        deadline = time.monotonic() + SHUTDOWN_WAIT
        for process in (self.sampler, self.learner):
            if process is None:
                continue
            try:
                # 正常收场时它们自己退出；没收场就不等了。
                process.wait(max(0.0, deadline - time.monotonic()) if self.status is not None else 0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if self.control is not None:
            self.control.close()

    def _check_space(self) -> None:
        """训练目录所在的盘到了留存余量就停下，由作者决定减什么；不自动少留。"""
        if self.stop_requested:
            return
        free = working_free_bytes(self.out, self.storage)
        if free < self.reserve:
            self.stop_reason = f"训练目录所在的盘只剩 {free / 2**30:.1f} GiB，到了留存余量 {self.reserve / 2**30:g} GiB"
            self.stop_requested = True

    def _write_record(self) -> int:
        """写下这个训练段的记录，返回退出码。"""
        status = self.status or {"result": RESULT_ERROR, "detail": None}
        if self.failure is not None:
            status = {**status, "result": RESULT_ERROR, "detail": self.failure}
        record = {
            **self.opening,
            **status,
            "ended_at": time.time(),
            "stop_reason": self.stop_reason,
            "hosts": len(self.hosts),
            "host_launches": sum(host.launch for host in self.hosts),
            "host_exit_codes": {str(host.slot): host.exit_codes for host in self.hosts if host.exit_codes},
            "machine": self.telemetry.summary() if self.telemetry.samples else None,
        }
        self._write_json(record)
        print(json.dumps({key: record.get(key) for key in ("result", "detail", "simulation_steps", "batches_learned", "steps_per_second")}, ensure_ascii=False))
        if status["result"] in (RESULT_TARGET, RESULT_STOPPED):
            return EXIT_OK
        return EXIT_AMBIGUOUS if status["result"] == RESULT_AMBIGUOUS else EXIT_ERROR


def main(argv: list[str] | None = None) -> int:
    defaults = SamplerSettings(stream="", segment=1, target_steps=0)
    parser = argparse.ArgumentParser(
        description="起主控、采样端、学习端和一组无界面宿主，用对照组做法训练一个训练段；输出目录里有检查点时从最新的一份接着训"
    )
    parser.add_argument("--host", required=True, help="宿主的可执行文件")
    parser.add_argument("--out", required=True, help="这一遍的输出目录；训练段写在它下面的 segment-<序号> 里，检查点写在 checkpoints 里")
    parser.add_argument("--stream", required=True, help="这一遍的流名：训练种子、网络初始化和各处随机数的起点都由它定")
    parser.add_argument("--target-steps", type=int, required=True, help="累计模拟步走到这里停下")
    parser.add_argument("--formal", action="store_true", help="正式训练；不给是试跑")
    parser.add_argument(
        "--fork-from", help="只给试跑：从另一条运行的这份检查点分出这一次运行，要用新的流名和还没有训练段、检查点的输出目录"
    )
    parser.add_argument("--hosts", type=int, default=defaults.hosts)
    parser.add_argument("--gather-wait-us", type=float, default=defaults.gather_wait * 1e6, help="攒批等待，微秒")
    parser.add_argument("--network", default=defaults.network_size, help="网络档位")
    parser.add_argument("--step-limit", type=int, default=defaults.step_limit, help="单局步数上限")
    parser.add_argument("--common-length", type=int, default=defaults.common_length, help="采样端前向的常用档")
    parser.add_argument("--quota-chunk", type=int, default=defaults.quota_chunk, help="每次回宿主时把它手上的额度补到多少步")
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--no-compile", action="store_true", help="采样端的前向不编译")
    parser.add_argument("--no-fp16", action="store_true")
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
        "--min-free-gb",
        type=float,
        default=DEFAULT_MIN_FREE_GB,
        help="训练目录所在的盘（和 NEOWMIND_WORKING_DISKS 列的几处）至少留多少 GiB：启动时不到就拒绝，训练当中到了就停下",
    )
    arguments = parser.parse_args(argv)
    if arguments.target_steps < 1 or arguments.hosts < 1:
        parser.error("--target-steps 和 --hosts 都要是正数")
    if arguments.checkpoint_interval_seconds <= 0 or arguments.milestone_interval_seconds <= 0:
        parser.error("写检查点的两个间隔都要是正数")
    try:
        master = Master(arguments)
    except (CheckpointRefused, CheckpointError, RetentionError) as error:
        print(f"拒绝启动：{error}", file=sys.stderr)
        return EXIT_ERROR
    return master.run()


if __name__ == "__main__":
    sys.exit(main())
