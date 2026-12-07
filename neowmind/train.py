"""主控：一条命令起采样端、学习端和一组无界面宿主，从零训练一个训练段，累计模拟步走到目标或者收到停下的命令时停下。

    uv run python -m neowmind.train --host <neowmind-host> --out <目录> --stream <流名> --target-steps <目标>

主控只管进程：起、停、认定宿主退出、在采样端结清之后重启那一台。计步、批位和权重都不经过它。
进程结构和停下的顺序写在 docs/training-design.md 的"训练程序的进程""停下"两节。
"""

from __future__ import annotations

import argparse
import ctypes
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
from dataclasses import asdict, dataclass, field
from multiprocessing.connection import Client, Connection
from pathlib import Path

from neowmind.learner import LearnerSettings
from neowmind.sampler import RESULT_AMBIGUOUS, RESULT_ERROR, RESULT_STOPPED, RESULT_TARGET, SamplerSettings, ledger_name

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


class Master:
    def __init__(self, arguments: argparse.Namespace) -> None:
        self.arguments = arguments
        self.directory = Path(arguments.out) / f"segment-{arguments.segment:04d}"
        self.directory.mkdir(parents=True)
        for name in ("ledgers", "records", "states", "logs"):
            (self.directory / name).mkdir()
        self.sockets = Path(tempfile.mkdtemp(prefix="neowmind-"))
        self.sampler_settings = SamplerSettings(
            stream=arguments.stream,
            segment=arguments.segment,
            target_steps=arguments.target_steps,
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
        )
        self.learner_settings = LearnerSettings(batch_decisions=arguments.batch_decisions)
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
        self.status: dict | None = None
        self.failure: str | None = None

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
        return self._write_record()

    def _on_signal(self, number: int, frame: object) -> None:
        self.stop_requested = True

    # ---- 起进程 ----

    def _start(self) -> None:
        if self.host_cores is not None:
            os.sched_setaffinity(0, self.host_cores)
        # 给采样端的设置放在临时目录里：里面有本机路径，不进训练段的记录。
        config = self.sockets / "config.json"
        config.write_text(
            json.dumps(
                {
                    "directory": str(self.directory),
                    "socket_directory": str(self.sockets),
                    "sampler": asdict(self.sampler_settings),
                    "learner": asdict(self.learner_settings),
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

    def _write_record(self) -> int:
        """写下这个训练段的记录，返回退出码。"""
        status = self.status or {"result": RESULT_ERROR, "detail": None}
        if self.failure is not None:
            status = {**status, "result": RESULT_ERROR, "detail": self.failure}
        record = {
            **status,
            "settings": {"sampler": asdict(self.sampler_settings), "learner": asdict(self.learner_settings)},
            "hosts": len(self.hosts),
            "host_launches": sum(host.launch for host in self.hosts),
            "host_exit_codes": {str(host.slot): host.exit_codes for host in self.hosts if host.exit_codes},
            "machine": self.telemetry.summary() if self.telemetry.samples else None,
        }
        (self.directory / "segment.json").write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({key: record.get(key) for key in ("result", "detail", "simulation_steps", "batches_learned", "steps_per_second")}, ensure_ascii=False))
        if status["result"] in (RESULT_TARGET, RESULT_STOPPED):
            return EXIT_OK
        return EXIT_AMBIGUOUS if status["result"] == RESULT_AMBIGUOUS else EXIT_ERROR


def main(argv: list[str] | None = None) -> int:
    defaults = SamplerSettings(stream="", segment=1, target_steps=0)
    parser = argparse.ArgumentParser(description="起主控、采样端、学习端和一组无界面宿主，用对照组做法从零训练一个训练段")
    parser.add_argument("--host", required=True, help="宿主的可执行文件")
    parser.add_argument("--out", required=True, help="这一遍的输出目录；这个训练段写在它下面的 segment-<序号> 里")
    parser.add_argument("--stream", required=True, help="这一遍的流名：训练种子、网络初始化和各处随机数的起点都由它定")
    parser.add_argument("--target-steps", type=int, required=True, help="累计模拟步走到这里停下")
    parser.add_argument("--segment", type=int, default=1, help="训练段序号")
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
    arguments = parser.parse_args(argv)
    if arguments.segment < 1 or arguments.target_steps < 1 or arguments.hosts < 1:
        parser.error("--segment、--target-steps 和 --hosts 都要是正数")
    return Master(arguments).run()


if __name__ == "__main__":
    sys.exit(main())
