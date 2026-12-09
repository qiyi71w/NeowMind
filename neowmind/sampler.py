"""采样端进程：连着全部无界面宿主，把到了的帧攒成一次前向，按概率挑动作，发计步额度，把完整的网络决策写进批位交给学习端。

一个线程、一个循环。进程结构、计步、批位怎么算满、怎么停下、什么时候写检查点，写在 docs/training-design.md 的
"训练程序的进程""全局训练计步""停下""检查点"几节；改这里要同时改那里。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import selectors
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from multiprocessing.connection import Connection, Listener
from pathlib import Path
from typing import TextIO

import torch

from neowmind.advantages import NextDecision, RunEnd, combat_restarted, step_rewards
from neowmind.batch_slots import BatchSlot
from neowmind.checkpoint import (
    KIND_EVALUATION,
    KIND_MILESTONE,
    KIND_RESUME,
    CheckpointRefused,
    check_content,
    checkpoint_name,
    read_checkpoint,
    settings_changes,
)
from neowmind.evaluation import DEFAULT_GROUP_SIZE, RUN_TRIAL, is_formal
from neowmind.evaluation_pools import load_pools
from neowmind.host_protocol import (
    EXIT_FRAME_CAPACITY,
    FAULT_FRAME_CAPACITY,
    FORMAT_VERSION,
    GLOBAL_STEP,
    EndReason,
    HostConnection,
    HostFault,
    HostListener,
    MessageType,
    ProtocolError,
    Receipt,
    frame_header,
    parse_outcome,
    parse_receipt,
)
from neowmind.learner import LearnerSettings
from neowmind.learner_process import read_weights_message
from neowmind.network_inputs import build_static_inputs, raw_batch
from neowmind.policy_network import DEFAULT_COMMON_LENGTH, PolicyNetwork, SamplingForward
from neowmind.qualification import host_mismatch
from neowmind.random_runs import summary_fields
from neowmind.step_account import AccountingError, AmbiguousStep, LedgerError, StepAccount, read_ledger
from neowmind.training_seeds import LOW_ASCENSION, SAMPLER_ACTION_STRING, TrainingSeeds, stream_seed

# 这个训练段怎么收的场。
RESULT_TARGET = "target_reached"  # 累计模拟步走到了目标
RESULT_STOPPED = "stopped"  # 收到了停下的命令
RESULT_AMBIGUOUS = "ambiguous_step"  # 有宿主退出时留下一个没法认定的在途动作
RESULT_ERROR = "error"
RESULT_CAPACITY = "format_capacity"  # 有宿主报格式容量不足：这一局放不进帧的上限，不能跳过它接着训
RESULT_REFUSED = "checkpoint_refused"  # 检查点和这次握手的内容、或者正式训练里和当前的配置对不上：没有开打

# 组别。候选做法的两种由接进训练的那一步加。
METHOD_CONTROL = "control"  # 对照组


def launch_id(slot: int, launch: int) -> int:
    """宿主一次启动的编号：高 32 位是它的位置，低 32 位是这个位置上第几次启动（从 1 起）。"""
    return slot << 32 | launch


def ledger_name(slot: int, launch: int) -> str:
    return f"slot-{slot:02d}-launch-{launch:04d}.ledger"


@dataclass(frozen=True)
class SamplerSettings:
    """采样端的设置。宿主数、攒批等待、单局步数上限、网络档位、常用档和每组局数属于定数清单，定数试跑之前用这里的临时值。"""

    stream: str  # 这一遍的流名
    segment: int  # 训练段序号，从 1 起
    target_steps: int  # 最近的目标：累计模拟步走到这里停下
    evaluation_point: bool = False  # 目标是评测点：走到时写的是评测检查点
    start_steps: int = 0  # 这个训练段开始时已有的累计模拟步
    start_seed_count: int = 0  # 训练种子的计数从这里起
    start_training_seconds: float = 0.0  # 这个训练段开始时已有的累计训练时间
    method: str = METHOD_CONTROL  # 组别
    run_kind: str = RUN_TRIAL  # 运行类型，见 neowmind/evaluation.py
    hosts: int = 32
    gather_wait: float = 200e-6  # 攒批等待：第一帧到了之后最多再等这么久就前向
    quota_chunk: int = 16  # 每次回宿主时把它手上的额度补到这么多步
    step_limit: int = 20_000  # 单局步数上限
    network_size: str = "128x4"
    common_length: int = DEFAULT_COMMON_LENGTH
    character: str = "CHARACTER.IRONCLAD"
    device: str = "cuda"
    compiled: bool = True
    fp16: bool = True
    learner_delay: float = 0.0  # 只给验收和测试：学习端每学完一批多睡这么久，用来造出两个批位都满的情形
    host_timeout: float = 120.0  # 一条消息读到一半、或者停下时等宿主停稳，最多等这么久
    checkpoint_interval: float = 600.0  # 隔这么久写一份续训检查点
    milestone_interval: float = 3600.0  # 累计训练时间每过这么久留一份里程碑检查点
    checkpoint_write_pause: float = 0.0  # 只给验收和测试：检查点写到一半时停这么久
    group_size: int = DEFAULT_GROUP_SIZE  # 评测的每组局数：采样端不用，跟着定数清单进检查点

    @property
    def formal(self) -> bool:
        """正式训练：探索阶段的一遍和最终那一遍。"""
        return is_formal(self.run_kind)


def fixing_list(settings: SamplerSettings) -> dict:
    """定数清单里训练程序自己配的数（网络档位另记在身份项的结构那一组）。帧的两个上限由宿主握手时报，采样端补上。"""
    return {
        "hosts": settings.hosts,
        "gather_wait": settings.gather_wait,
        "step_limit": settings.step_limit,
        "common_length": settings.common_length,
        "group_size": settings.group_size,
    }


def method_settings(settings: SamplerSettings, learner_settings: LearnerSettings) -> dict:
    """取法各数：学习端的全部定数，加角色和前向的两个开关。值都写成 JSON 里的样子（元组成了列表）：主控、采样端各算
    一份，检查点里再存一份，三处要比得上。"""
    values = {**asdict(learner_settings), "character": settings.character, "fp16": settings.fp16, "compiled": settings.compiled}
    return json.loads(json.dumps(values))


@dataclass(frozen=True)
class CheckpointPlan:
    """这个训练段和检查点有关的安排，主控定的。里面有本机路径，不进训练段的记录。"""

    directory: Path  # 这一遍的检查点目录，新的检查点写在这里
    start: Path | None = None  # 从哪份检查点起；None 是从零起
    fork: bool = False  # start 是另一条运行的检查点：从它分出这一次运行
    environment: dict = field(default_factory=dict)  # 写进检查点的 commit 和环境各项，主控启动时读的


@dataclass
class _Run:
    index: int  # 训练种子的计数，也是局编号
    seed: str
    ascension: int


@dataclass
class _Request:
    payload: bytes
    globals: tuple[int, ...]
    facts: tuple[tuple[int, int, int], ...]
    grant: int = 0
    reserved: bool = False  # 这一步的额度有着落了


@dataclass
class _Pending:
    """一台宿主最后一个网络决策：等它之后的事实和下一个网络决策到了，才成为完整的一行。"""

    payload: bytes
    globals: tuple[int, ...]
    action: int
    log_prob: float
    values: tuple[float, ...]


@dataclass
class _Host:
    slot: int
    listener: HostListener
    launch: int = 0  # 主控说这个位置现在是第几次启动
    connection: HostConnection | None = None
    opened: bool = False  # 这次启动在计步里开过户
    run: _Run | None = None
    request: _Request | None = None
    pending: _Pending | None = None
    waiting_quota: bool = False  # 发了完成回执，停在动作之前等额度
    quiet: bool = True  # 它的上一条消息还没得到回答：这时它停在读上，没有在途的动作
    claimed: int = 0  # 当前这一局到最后一个写进批位的行为止已领的一次性奖励
    slot_claimed: int = 0  # 它在正在填的批位里的第一行之前已领的
    slot_rows: int = 0  # 它在正在填的批位里有几行
    run_rows: int = 0  # 其中属于当前这一局的行数（宿主崩溃时丢的就是这些）
    last_ended: bool = True  # 它在正在填的批位里的最后一行是不是一局的最后一行
    held: tuple[int, int, int] | None = None  # 选好了、压着没回的动作（步序、候选动作、随它追加的额度）：两个批位都满时不回

    @property
    def launch_id(self) -> int:
        return launch_id(self.slot, self.launch)


@dataclass
class _Window:
    """两次交批之间攒的量。"""

    started: float
    steps: int = 0
    low_ascension_steps: int = 0
    forwards: int = 0
    requests: int = 0
    fallback_forwards: int = 0
    host_wait: float = 0.0
    slot_wait: float = 0.0

    def extend(self, later: _Window) -> None:
        """把紧接着的一段并进来。"""
        for name in ("steps", "low_ascension_steps", "forwards", "requests", "fallback_forwards", "host_wait", "slot_wait"):
            setattr(self, name, getattr(self, name) + getattr(later, name))


@dataclass
class _Totals:
    forwards: int = 0
    requests: int = 0
    fallback_forwards: int = 0
    host_wait: float = 0.0
    slot_wait: float = 0.0
    slot_waits: int = 0
    learner_busy: float = 0.0
    checkpoint_pause: float = 0.0  # 为写检查点暂停的时间
    decisions: int = 0
    runs_finished: int = 0
    runs_by_end: dict[str, int] = field(default_factory=dict)
    runs_discarded_by_crash: int = 0
    host_crashes: int = 0
    steps_by_ascension: dict[int, int] = field(default_factory=dict)
    combat_changes_without_facts: int = 0  # 学习端当成同一场战斗、其实换了一场的次数，见 advantages.combat_restarted
    learner_reports: dict[str, list] = field(default_factory=dict)  # 每批的诊断量，按键攒着，收场时汇总


class _Finished(Exception):
    """这个训练段收场了。"""


class Sampler:
    def __init__(
        self,
        settings: SamplerSettings,
        learner_settings: LearnerSettings,
        directory: Path,
        socket_directory: Path,
        checkpoints: CheckpointPlan,
        expected_host: dict | None = None,
    ) -> None:
        """expected_host：正式训练过了准入时，环境钥匙里由宿主定的几项，第一台宿主握手时核对。"""
        self.settings = settings
        self.learner_settings = learner_settings
        self.directory = directory
        self.expected_host = expected_host
        self.account = StepAccount(settings.segment, settings.target_steps, settings.start_steps)
        # 派生出的训练种子撞上任何一个评测种子就跳过。种子文件先拿定稿的哈希核对，对不上就起不来。
        evaluation_seeds = frozenset(seed for pool in load_pools().values() for seed in pool)
        self.seeds = TrainingSeeds(settings.stream, settings.start_seed_count, evaluation_seeds)
        self.checkpoints = checkpoints
        # 从检查点起时，这里只留采样端要的：按概率挑动作用的随机数状态，和拿来核对的身份项。
        self._start_generator: dict | None = None
        self._start_identity: dict | None = None
        self._sequence = 0  # 这一遍已经写到第几份检查点
        self._forked_from: dict | None = None
        if checkpoints.start is not None:
            saved = read_checkpoint(checkpoints.start)
            self._start_generator = saved["state"]["action_generator"]
            self._start_identity = saved["identity"]
            provenance = saved["identity"]["provenance"]
            if checkpoints.fork:
                self._forked_from = {
                    "stream": saved["state"]["stream"],
                    "sequence": provenance["sequence"],
                    "kind": provenance["kind"],
                    "simulation_steps": saved["state"]["simulation_steps"],
                }
            else:
                self._sequence = provenance["sequence"]
                self._forked_from = provenance["forked_from"]
        self._identity: dict | None = None
        self._static = None
        self._settings_changed: dict[str, list] = {}
        self.device = torch.device(settings.device)
        self._control_path = socket_directory / "control.sock"
        self._control_listener = Listener(str(self._control_path), family="AF_UNIX")
        self._hosts = [_Host(slot, HostListener(socket_directory / f"host-{slot:02d}.sock")) for slot in range(settings.hosts)]
        self._selector = selectors.DefaultSelector()  # 全部连接
        self._control = selectors.DefaultSelector()  # 只有主控和学习端：两个批位都满时只等它们
        self._master: Connection | None = None
        self._learner: Connection | None = None
        self._hello = None
        self._character = 0
        self._forward: SamplingForward | None = None
        self._generator: torch.Generator | None = None
        self._slots: list[BatchSlot] = []
        self._filling: int | None = None  # 正在填的批位；两个都满时是 None
        self._learning: int | None = None  # 学习端手上的批位
        self._queued: dict | None = None  # 满了、等学习端腾出手的那一批
        self._sealed = 0  # 交出去的批数
        self._learned = 0
        self._weights: bytes | None = None  # 学习端发来、还没换上的权重
        self._results: deque[tuple[_Host, int, float, tuple[float, ...]]] = deque()  # 前向出来、还没处理完的
        self._sealed_window: _Window | None = None  # 最近满的那一批之前攒的量：那一批要是又不满了，接着攒
        self._gather_deadline: float | None = None
        self._stopping: str | None = None
        self._stop_deadline = math.inf
        self._learner_stopping = False
        self._stop_started: float | None = None
        self._pause: float | None = None  # 为写检查点暂停着：从这一刻起不回动作、不开局、不发额度
        self._checkpoint_requested = False  # 已经让学习端写了，等它写完
        self._last_checkpoint = math.inf  # 上一份检查点是什么时候取的；开打时从那一刻算起
        self._next_milestone = (settings.start_training_seconds // settings.milestone_interval + 1) * settings.milestone_interval
        self._checkpoints_written = 0
        self._last_checkpoint_name: str | None = None
        self._started = time.monotonic()
        self._window = _Window(self._started)
        self._totals = _Totals()
        self._seal_windows: dict[int, dict] = {}
        self._discarded_decisions = 0
        self._summaries: TextIO = open(directory / "summaries.jsonl", "a", encoding="utf-8")
        self._batches: TextIO = open(directory / "batches.jsonl", "a", encoding="utf-8")

    # ---- 主循环 ----

    def run(self) -> dict:
        """跑到收场，返回这个训练段采样端一侧记的量。"""
        try:
            self._accept_peers()
            while True:
                self._turn()
        except _Finished as finished:
            return finished.args[0]
        finally:
            self._close()

    def _accept_peers(self) -> None:
        """等学习端和主控各连上控制套接字。"""
        while self._master is None or self._learner is None:
            connection = self._control_listener.accept()
            kind, role = connection.recv()
            if kind != "hello" or role not in ("learner", "master"):
                raise RuntimeError(f"控制套接字上来了不认得的一方：{kind!r} {role!r}")
            if role == "learner":
                self._learner = connection
            else:
                self._master = connection
            for selector in (self._selector, self._control):
                selector.register(connection, selectors.EVENT_READ, (role, None))
        for host in self._hosts:
            self._selector.register(host.listener, selectors.EVENT_READ, ("listener", host))

    @property
    def _stalled(self) -> bool:
        """两个批位都满着：不回动作、不开局、不发额度，也不读宿主的消息，只等学习端。"""
        return self._filling is None and self._forward is not None and self._stopping is None

    def _turn(self) -> None:
        stalled = self._stalled
        ready = self._ready_requests()
        now = time.monotonic()
        if not ready:
            self._gather_deadline = None
        elif self._gather_deadline is None:
            self._gather_deadline = now + self.settings.gather_wait
        if ready and not stalled:
            timeout = 0.0 if len(ready) == self.settings.hosts else max(0.0, self._gather_deadline - now)
        else:
            timeout = 1.0
        events = (self._control if stalled else self._selector).select(timeout)
        waited = time.monotonic() - now
        if stalled:
            self._window.slot_wait += waited
            self._totals.slot_wait += waited
        elif not ready and self._pause is None:
            self._window.host_wait += waited
            self._totals.host_wait += waited
        # 主控的消息先读完：一台宿主连上来之前，主控说它是第几次启动的那条消息已经在路上了。
        for key, _ in sorted(events, key=lambda event: event[0].data[0] != "master"):
            kind, host = key.data
            if kind == "master":
                while self._master.poll():
                    self._on_master()
            elif kind == "learner":
                self._on_learner()
            elif self._stalled:
                # 这一轮里批位刚满：宿主的消息留在套接字里，等学习端腾出批位再读。
                continue
            elif kind == "listener":
                self._on_connect(host)
            elif host.connection is not None:
                self._on_host(host)
        self._drain_results()
        if self._stopping is None and self._filling is not None:
            ready = self._ready_requests()
            if ready and self._gather_deadline is None:
                # 这一轮才到的头一个请求：凑批的等待从现在算起。
                self._gather_deadline = time.monotonic() + self.settings.gather_wait
            if ready and (len(ready) == self.settings.hosts or time.monotonic() >= self._gather_deadline):
                self._run_forward(ready)
                self._gather_deadline = None
                self._drain_results()
        self._check_stop()
        self._check_pause()

    # ---- 主控和学习端 ----

    def _on_master(self) -> None:
        try:
            message = self._master.recv()
        except (EOFError, OSError):
            self._abort(RESULT_ERROR, "主控的连接断了")
        kind = message[0]
        if kind == "launching":
            _, slot, launch = message
            self._hosts[slot].launch = launch
        elif kind == "exited":
            _, slot, launch, returncode = message
            self._on_exited(self._hosts[slot], launch, returncode)
        elif kind == "stop":
            self._begin_stop(RESULT_STOPPED)
        else:
            self._abort(RESULT_ERROR, f"主控发来不认得的消息 {kind!r}")

    def _on_learner(self) -> None:
        try:
            kind, message = self._learner.recv()
            if kind in ("weights", "learned"):
                self._weights = self._learner.recv_bytes()
        except (EOFError, OSError):
            self._abort(RESULT_ERROR, "学习端的连接断了")
        if kind == "weights":
            self._build_forward()
        elif kind == "learned":
            self._on_learned(message)
        elif kind == "checkpointed":
            self._on_checkpointed(message["name"])
        elif kind == "stopped":
            self._checkpoints_written += 1
            self._last_checkpoint_name = message["checkpoint"]
            self._finish(self._stopping)
        else:
            self._abort(RESULT_ERROR, f"学习端发来不认得的消息 {kind!r}")

    def _build_forward(self) -> None:
        """学习端发来了初始权重：建采样端的前向，把各档长度先走一遍，然后全部连上的宿主开局。"""
        hello = self._hello
        network = PolicyNetwork(self.settings.network_size, self._static).to(self.device)
        self._forward = SamplingForward(
            network,
            entity_limit=hello.entity_limit,
            candidate_limit=hello.candidate_limit,
            common_length=self.settings.common_length,
            compiled=self.settings.compiled,
            fp16=self.settings.fp16,
        ).to(self.device)
        self._forward.warm_up(self.settings.hosts)
        # 按概率挑动作用的随机数：从零起时由流名定起点，从检查点起时接着检查点里的状态。
        self._generator = torch.Generator(device=self.device)
        if self._start_generator is None:
            self._generator.manual_seed(stream_seed(SAMPLER_ACTION_STRING, self.settings.stream))
        else:
            self._generator.set_state(self._start_generator["state"])
        self._start_filling(0)
        now = time.monotonic()
        self._started = now
        self._last_checkpoint = now
        self._window = _Window(now)
        self._totals.host_wait = self._totals.slot_wait = 0.0
        self._resume()

    def _start_filling(self, slot: int) -> None:
        """开始填一个批位。新权重在这里换上：批的边界。"""
        self._slots[slot].clear()
        self._filling = slot
        for host in self._hosts:
            host.slot_rows = host.run_rows = 0
            host.last_ended = True
        if self._weights is not None:
            self._forward.load_weights(read_weights_message(self._weights))
            self._weights = None
            # 旧权重算出来、还没处理的结果不用了，那些帧用新权重重新前向：每台宿主只有待定的那一行是换权重之前抽的。
            self._results.clear()

    def _on_learned(self, message: dict) -> None:
        self._learned += 1
        self._totals.learner_busy += message["seconds"]
        record = self._seal_windows.pop(message["batch"])
        record["learner_seconds"] = message["seconds"]
        record["learner"] = message["report"]
        for key, value in message["report"].items():
            self._totals.learner_reports.setdefault(key, []).append(value)
        self._batches.write(json.dumps(_json_safe(record), sort_keys=True) + "\n")
        self._batches.flush()
        freed = self._learning
        self._learning = None
        if self._queued is not None:
            self._send_batch(self._queued)
            self._queued = None
        if self._stopping is None and self._pause is None and self._checkpoint_due(time.monotonic()):
            # 到了该写检查点的时候：从这个批的边界起暂停，等在途的动作结清。
            self._pause = time.monotonic()
        if self._filling is None and self._stopping is None:
            self._start_filling(freed)
            self._resume()

    def _send_batch(self, batch: dict) -> None:
        """把满的批位交给学习端，连同这一刻的累计模拟步：学习率按它算。"""
        batch["simulation_steps"] = self._seal_windows[batch["batch"]]["simulation_steps"] = self.account.completed
        self._learning = batch["slot"]
        self._learner.send(("learn", batch))

    def _resume(self) -> None:
        """有批位可填了：压着没回的动作现在回，没开局的宿主开局，等额度的宿主发额度。为写检查点暂停着时不做。"""
        if self._pause is not None:
            return
        for host in self._hosts:
            if host.connection is None:
                continue
            if host.held is not None:
                self._reply(host)
            elif host.run is None:
                self._start_run(host)
            elif host.waiting_quota:
                self._serve_quota(host)

    # ---- 宿主 ----

    def _on_connect(self, host: _Host) -> None:
        try:
            connection = host.listener.accept(self.settings.host_timeout)
        except (ProtocolError, HostFault, OSError) as error:
            # 连上来却握不了手：让主控确保这个进程退出，退出之后照常重启这个位置。
            print(f"位置 {host.slot} 的宿主握手没成：{error}", flush=True)
            self._master.send(("kill", host.slot, host.launch))
            return
        if host.connection is not None:
            self._abort(RESULT_ERROR, f"位置 {host.slot} 的上一个宿主还没结清，又来了一个")
        hello = connection.hello
        if self._hello is None:
            self._hello = hello
            self._character = hello.vocabulary_names().index(f"model:{self.settings.character}")
            self._static = build_static_inputs(hello.vocabulary, hello.content_table)
            self._identity = self._describe(hello)
            self._check_start_identity()
            if self.expected_host is not None and (mismatch := host_mismatch(self.expected_host, hello)) is not None:
                self._abort(RESULT_REFUSED, f"宿主报的和环境钥匙对不上：{mismatch}")
            rows = self.learner_settings.batch_decisions
            self._slots = [
                BatchSlot.create(f"neowmind-{os.getpid()}-{index}", rows, self.settings.hosts, hello.step_bytes) for index in range(2)
            ]
            self._learner.send(
                (
                    "init",
                    {
                        "stream": self.settings.stream,
                        "device": self.settings.device,
                        "network_size": self.settings.network_size,
                        "vocabulary": hello.vocabulary,
                        "content_table": hello.content_table,
                        "entity_limit": hello.entity_limit,
                        "candidate_limit": hello.candidate_limit,
                        "step_bytes": hello.step_bytes,
                        "hosts": self.settings.hosts,
                        "fp16": self.settings.fp16,
                        "learner_delay": self.settings.learner_delay,
                        "resume": None if self.checkpoints.start is None else str(self.checkpoints.start),
                        "learner_settings": self.learner_settings.__dict__,
                        "slots": [slot.name for slot in self._slots],
                    },
                )
            )
        else:
            first = self._hello
            same = (
                hello.vocabulary_sha256 == first.vocabulary_sha256
                and hello.content_table_sha256 == first.content_table_sha256
                and (hello.entity_limit, hello.candidate_limit) == (first.entity_limit, first.candidate_limit)
            )
            if not same:
                self._abort(RESULT_ERROR, f"位置 {host.slot} 的宿主报的词表、内容表或帧的上限与第一台不同")
        connection.settimeout(self.settings.host_timeout)
        host.connection = connection
        host.opened = True
        host.quiet = True
        self.account.open_launch(host.launch_id)
        self._selector.register(connection, selectors.EVENT_READ, ("host", host))
        if self._forward is not None and not self._holding:
            self._start_run(host)

    def _describe(self, hello) -> dict:
        """检查点的身份项里不随时间变的三组：内容、结构、写入时的取法和环境。"""
        settings = self.settings
        environment = dict(self.checkpoints.environment)
        commit = environment.pop("commit", None)
        environment.update(main_assembly_sha256=hello.main_assembly_sha256.hex(), game_version=hello.game_version)
        return {
            "content": {
                "vocabulary_sha256": self._static.vocabulary_sha256.hex(),
                "content_columns_sha256": self._static.columns_sha256.hex(),
            },
            "structure": {"network_size": settings.network_size, "method": settings.method, "run_kind": settings.run_kind},
            "written": {
                "commit": commit,
                "environment": environment,
                "fixing_list": {**fixing_list(settings), "entity_limit": hello.entity_limit, "candidate_limit": hello.candidate_limit},
                "method_settings": method_settings(settings, self.learner_settings),
            },
        }

    def _check_start_identity(self) -> None:
        """第一台宿主握了手：拿它报的内容和帧的上限核对要接着训的那份检查点。词表哈希或内容表列清单的哈希对不上就不加载；
        定数清单各数、取法各数不一样时，正式训练不启动，试跑照跑、把差别记进训练段的记录。"""
        saved = self._start_identity
        if saved is None:
            return
        try:
            check_content(saved["content"], self._static.vocabulary_sha256, self._static.columns_sha256)
        except CheckpointRefused as error:
            self._abort(RESULT_REFUSED, str(error))
        self._settings_changed = settings_changes(saved["written"], self._identity["written"])
        if self._settings_changed and self.settings.formal:
            changed = "；".join(f"{key} 从 {before!r} 变成 {now!r}" for key, (before, now) in self._settings_changed.items())
            self._abort(RESULT_REFUSED, f"正式训练里定数清单各数和取法各数要和检查点里记下的一样：{changed}")

    def _start_run(self, host: _Host) -> None:
        skipped = len(self.seeds.skipped)
        index, seed, ascension = self.seeds.take()
        for skip in self.seeds.skipped[skipped:]:
            print(f"训练种子计数 {skip} 派生出的种子是评测种子，跳过", flush=True)
        grant = self._top_up(host)
        self.account.start_run(host.launch_id, index)
        host.run = _Run(index, seed, ascension)
        host.pending = None
        host.claimed = 0
        host.run_rows = 0
        host.quiet = False
        self._send(
            host,
            lambda: host.connection.start_run(
                seed,
                ascension,
                self._character,
                self.settings.step_limit,
                index,
                grant=grant,
                segment_id=self.settings.segment,
                launch_id=host.launch_id,
            ),
        )

    def _top_up(self, host: _Host) -> int:
        """把这台宿主手上的额度补到 quota_chunk，够不着就有多少给多少。返回这次给的步数，已经记进计步。"""
        grant = max(0, min(self.settings.quota_chunk - self.account.balance(host.launch_id), self.account.available))
        self.account.grant(host.launch_id, grant)
        return grant

    def _send(self, host: _Host, send) -> None:
        try:
            send()
        except OSError as error:
            self._lose(host, f"发不出去：{error}")

    def _on_host(self, host: _Host) -> None:
        try:
            kind, payload = host.connection.receive_raw()
            if host.run is None:
                raise ProtocolError(f"没有开局却收到了 {kind!r}")
            host.quiet = True
            if kind == MessageType.STEP:
                globals_, facts = frame_header(payload)
                self._settle(host, globals_[GLOBAL_STEP])
                host.request = _Request(payload, globals_, facts)
            elif kind == MessageType.RECEIPT:
                receipt = parse_receipt(payload)
                if receipt.launch_id != host.launch_id:
                    raise ProtocolError(f"完成回执是启动 {receipt.launch_id} 的，这条连接上是启动 {host.launch_id}")
                self._count_steps(host, self.account.settle(receipt))
                host.waiting_quota = True
                self._serve_quota(host)
            elif kind == MessageType.OUTCOME:
                self._on_outcome(host, parse_outcome(payload))
            else:
                raise ProtocolError(f"一局当中收到了 {kind!r}")
        except HostFault as error:
            if error.code == FAULT_FRAME_CAPACITY:
                self._abort(RESULT_CAPACITY, f"位置 {host.slot} 的宿主：{error}")
            self._lose(host, str(error))
        except (ProtocolError, TimeoutError, OSError) as error:
            self._lose(host, str(error))
        except AccountingError as error:
            self._abort(RESULT_ERROR, f"位置 {host.slot} 的宿主：{error}")

    def _settle(self, host: _Host, completed_steps: int) -> None:
        receipt = Receipt(self.settings.segment, host.launch_id, host.run.index, completed_steps)
        self._count_steps(host, self.account.settle(receipt))

    def _count_steps(self, host: _Host, added: int) -> None:
        if added:
            ascension = host.run.ascension
            self._totals.steps_by_ascension[ascension] = self._totals.steps_by_ascension.get(ascension, 0) + added
            self._window.steps += added
            if ascension == LOW_ASCENSION:
                self._window.low_ascension_steps += added

    def _serve_quota(self, host: _Host) -> None:
        """给一台停在动作之前等额度的宿主发额度；没有可发的、或者两个批位都满着，就让它等着。"""
        if self._holding or self._filling is None or self.account.available == 0:
            return
        grant = self._top_up(host)
        host.waiting_quota = False
        host.quiet = False
        self._send(host, lambda: host.connection.grant_quota(grant))

    def _on_outcome(self, host: _Host, outcome) -> None:
        run = host.run
        if outcome.run_id != run.index:
            raise ProtocolError(f"结局是局 {outcome.run_id} 的，这台宿主在打局 {run.index}")
        self._settle(host, outcome.steps)
        reason = outcome.end_reason.name.lower()
        self._totals.runs_finished += 1
        self._totals.runs_by_end[reason] = self._totals.runs_by_end.get(reason, 0) + 1
        fields = summary_fields(run.seed, run.ascension, run.index, outcome)
        # simulation_steps 是这一局结束、结算之后的累计模拟步：曲线数字按它分窗口。
        fields.update(
            stream=self.settings.stream,
            seed_index=run.index,
            segment=self.settings.segment,
            slot=host.slot,
            launch=host.launch,
            simulation_steps=self.account.completed,
        )
        self._summaries.write(json.dumps(fields, sort_keys=True) + "\n")
        self._summaries.flush()
        host.run = None
        if self._stopping is not None:
            # 这一局结束了：它在等学习端的那一批里的行不再是没打完的局的，宿主之后断开也不丢。
            host.run_rows = 0
            return
        if host.pending is not None:
            # 触顶的局照常进数据，结尾和死亡一样：之后的价值是 0，不补奖励。
            self._commit(host, outcome.facts, RunEnd(outcome.end_reason, outcome.hp, outcome.max_hp))
        if self._filling is not None and self._pause is None:
            self._start_run(host)

    # ---- 前向和批位 ----

    def _ready_requests(self) -> list[_Host]:
        """有帧等着回答、而且这一步的额度有着落的宿主。额度发完了的留着不前向，也就不回动作。"""
        if self._holding or self._forward is None:
            return []
        ready = []
        for host in self._hosts:
            request = host.request
            if request is None or host.connection is None:
                continue
            if not request.reserved:
                grant = self._top_up(host)
                if self.account.balance(host.launch_id) == 0:
                    continue
                request.grant = grant
                request.reserved = True
            ready.append(host)
        return ready

    def _run_forward(self, ready: list[_Host]) -> None:
        hello = self._hello
        self._gather_deadline = None
        batch = raw_batch(
            [host.request.payload for host in ready],
            hello.entity_limit,
            hello.candidate_limit,
            entity_length=hello.entity_limit,
            candidate_length=hello.candidate_limit,
            rows=self.settings.hosts,
        ).to(self.device)
        scores, values, length, dangling = self._forward(batch)
        for tally in (self._window, self._totals):
            tally.forwards += 1
            tally.requests += len(ready)
            tally.fallback_forwards += int(length == self._forward.fallback_length)
        if any(dangling):
            # 指针悬空的帧不合协议：不抽动作、不成行，这台宿主照断开处理。同一次前向里别的帧照常。
            kept = []
            for index, host in enumerate(ready):
                if dangling[index]:
                    self._lose(host, "帧里有效候选动作的指针指到补齐位或小于 -1")
                else:
                    kept.append(index)
            if not kept:
                return
            ready = [ready[index] for index in kept]
            picked = torch.tensor(kept, device=scores.device)
            scores, values = scores[picked], values[picked]
        count = len(ready)
        log_probabilities = torch.log_softmax(scores[:count], dim=1)
        actions = torch.multinomial(log_probabilities.exp(), 1, generator=self._generator)
        chosen = log_probabilities.gather(1, actions)
        rows = torch.cat((actions.float(), chosen, values[:count]), dim=1).tolist()
        for host, row in zip(ready, rows):
            self._results.append((host, int(row[0]), row[1], tuple(row[2:])))

    def _drain_results(self) -> None:
        """把前向出来的结果一台一台处理掉：上一个网络决策成行，这一个留作待定，然后回动作。
        批位都满时停在这里；让批位满的那一台，动作压着不回，等腾出批位。"""
        while self._results and self._filling is not None and not self._holding:
            host, action, log_prob, values = self._results.popleft()
            request = host.request
            if request is None or host.connection is None:
                continue
            pending = host.pending
            if pending is not None and not request.facts and combat_restarted(pending.globals, request.globals):
                self._totals.combat_changes_without_facts += 1
            sealed = pending is not None and self._commit(host, request.facts, None, seal=False)
            host.pending = _Pending(request.payload, request.globals, action, log_prob, values)
            host.request = None
            host.held = (request.globals[GLOBAL_STEP], action, request.grant)
            if sealed:
                self._seal()
            if self._filling is not None:
                self._reply(host)

    def _reply(self, host: _Host) -> None:
        """把选好的动作回给这台宿主。"""
        step, action, grant = host.held
        host.held = None
        host.quiet = False
        self._send(host, lambda: host.connection.act(step, action, grant))

    def _commit(self, host: _Host, facts: tuple[tuple[int, int, int], ...], end: RunEnd | None, *, seal: bool = True) -> bool:
        """这台宿主待定的那个网络决策成了完整的一行，写进正在填的批位。批位满了返回真；seal 为真时当场交出去。"""
        slot = self._slots[self._filling]
        pending = host.pending
        if host.slot_rows == 0:
            host.slot_claimed = host.claimed
        slot.append(pending.payload, host.slot, pending.action, pending.log_prob, pending.values, facts, end)
        self._totals.decisions += 1
        host.pending = None
        host.slot_rows += 1
        host.last_ended = end is not None
        if end is not None:
            host.claimed = 0
            host.run_rows = 0
        else:
            host.run_rows += 1
            if facts:
                host.claimed = step_rewards(host.claimed, facts, None).claimed
        if slot.full and seal:
            self._seal()
        return slot.full

    def _seal(self) -> None:
        """正在填的批位满了：给每台宿主补上批的边界上要用的三样，交给学习端；学习端还在学上一批时等它。"""
        index = self._filling
        slot = self._slots[index]
        for host in self._hosts:
            if host.slot_rows:
                following = None if host.last_ended else NextDecision(host.pending.payload, host.pending.values)
                slot.set_host(host.slot, host.slot_claimed, following)
        now = time.monotonic()
        window = self._window
        elapsed = max(now - window.started, 1e-9)
        batch = {"slot": index, "batch": self._sealed}
        self._seal_windows[self._sealed] = {
            "batch": self._sealed,
            "seconds_since_start": now - self._started,
            "window_seconds": elapsed,
            "window_steps": window.steps,
            "low_ascension_step_share": window.low_ascension_steps / window.steps if window.steps else 0.0,
            "forwards": window.forwards,
            "requests_per_forward": window.requests / window.forwards if window.forwards else 0.0,
            "fallback_forwards": window.fallback_forwards,
            "host_wait_share": window.host_wait / elapsed,
            "slot_wait_share": window.slot_wait / elapsed,
        }
        self._sealed_window = window
        self._window = _Window(now)
        self._sealed += 1
        self._filling = None
        if self._learning is None:
            self._send_batch(batch)
            self._start_filling(1 - index)
        else:
            # 两个批位都满了：不回动作、不开局、不发额度，等学习端学完手上那一批。
            self._queued = batch
            self._totals.slot_waits += 1

    # ---- 宿主退出 ----

    def _lose(self, host: _Host, why: str) -> None:
        """这台宿主的连接坏了：它没打完的那一局打不下去了，还没交给学习端的部分这就丢掉。
        它的进程死没死由主控认定：让主控确保它退出，等退出的消息再结清。"""
        if host.connection is None:
            return
        print(f"位置 {host.slot} 第 {host.launch} 次启动的宿主断了：{why}", flush=True)
        self._selector.unregister(host.connection)
        host.connection.close()
        host.connection = None
        host.request = None
        self._drop_rows(host)
        self._master.send(("kill", host.slot, host.launch))

    def _on_exited(self, host: _Host, launch: int, returncode: int) -> None:
        """主控认定这次启动的进程已经退出：凭计步账本结清，然后才让主控重启这个位置。"""
        if launch != host.launch:
            return
        if returncode == EXIT_FRAME_CAPACITY:
            self._abort(RESULT_CAPACITY, f"位置 {host.slot} 的宿主以退出码 {returncode} 结束：格式容量不足")
        self._lose(host, f"进程以 {returncode} 退出")
        if host.opened:
            path = self.directory / "ledgers" / ledger_name(host.slot, launch)
            try:
                added, _ = self.account.close_launch(host.launch_id, read_ledger(path))
            except AmbiguousStep as error:
                # 作废的训练段也记下这一次崩溃，和账本里确认完成的步。
                if host.run is not None:
                    self._count_steps(host, error.settled)
                self._totals.host_crashes += 1
                self._abort(RESULT_AMBIGUOUS, str(error))
            except (LedgerError, AccountingError) as error:
                self._abort(RESULT_ERROR, str(error))
            if host.run is not None:
                self._count_steps(host, added)
                host.run = None
                if self._stopping is None:
                    self._totals.runs_discarded_by_crash += 1
            host.opened = False
            if self._stopping is None:
                self._totals.host_crashes += 1
        host.waiting_quota = False
        host.quiet = True
        # 收回的额度可以发给停着等额度的宿主了。
        for other in self._hosts:
            if other.waiting_quota and other.connection is not None:
                self._serve_quota(other)
        if self._stopping is None:
            self._master.send(("settled", host.slot, launch))

    def _drop_rows(self, host: _Host) -> None:
        """这台宿主没打完的那一局还没交给学习端的部分丢掉，已经交出去的不追回。
        丢的是它待定的那一行、压着没回的动作，和它在还没交出去的批位里属于这一局的行。"""
        host.pending = None
        host.held = None
        host.claimed = 0
        if not host.run_rows:
            return
        waiting = self._filling is None
        if waiting:
            if self._queued is None:
                return  # 停下时两个批位都已经交出去了
            self._reopen()
        slot = self._slots[self._filling]
        keep = [True] * slot.count
        left = host.run_rows
        for row in range(slot.count - 1, -1, -1):
            if left == 0:
                break
            if slot.host_of(row) == host.slot:
                keep[row] = False
                left -= 1
        slot.remove(keep)
        self._totals.decisions -= host.run_rows
        host.slot_rows -= host.run_rows
        host.run_rows = 0
        host.last_ended = True
        if waiting and self._stopping is None:
            self._resume()

    def _reopen(self) -> None:
        """满了、还在等学习端的那一批要去掉几行：它不满了，接着填它。"""
        batch = self._queued
        self._queued = None
        self._filling = batch["slot"]
        self._sealed -= 1
        del self._seal_windows[batch["batch"]]
        self._sealed_window.extend(self._window)
        self._window = self._sealed_window

    # ---- 停下和检查点 ----

    @property
    def _holding(self) -> bool:
        """正在停下，或者为写检查点暂停着：不回动作、不开局、不发额度，只读宿主的消息来结清在途的动作。"""
        return self._stopping is not None or self._pause is not None

    def _begin_stop(self, reason: str) -> None:
        """停发额度，不再回动作。之后只读宿主的消息来结清在途的动作。"""
        if self._stopping is None:
            self._stopping = reason
            self._stop_started = time.monotonic()
            self._stop_deadline = self._stop_started + self.settings.host_timeout
            self._results.clear()
            if not self._checkpoint_requested:
                # 为周期性检查点暂停着、还没让学习端写：不写那一份了，停下时写的就是它。
                self._end_pause()

    def _hosts_settled(self, deadline: float) -> bool:
        """在途的动作都结清了：每台连着的宿主都停在等回答的地方，退出了的都凭账本结清了。过了 deadline 还没停稳的
        宿主当作断了。手上没有额度的宿主也要等：它可能正在装第一帧，装不下时报的格式容量不足要在写检查点之前收到。"""
        busy = [host for host in self._hosts if host.connection is not None and not host.quiet]
        if busy and time.monotonic() < deadline:
            return False
        for host in busy:
            self._lose(host, "等不到它停稳")
        return not any(host.opened and host.connection is None for host in self._hosts)

    def _check_stop(self) -> None:
        if self._stopping is None:
            if self.account.completed == self.account.target:
                self._begin_stop(RESULT_TARGET)
            else:
                return
        # 每台宿主都停稳了才往下走：这之后没有宿主还能执行动作，也没有哪台还有话没说。
        if not self._hosts_settled(self._stop_deadline):
            return
        if self._forward is None:
            # 还没开打就要停：学习端没有可学的，也没有可写的。
            self._abort(self._stopping, "还没有开打")
        if self._learning is not None or self._queued is not None or self._learner_stopping:
            return
        # 学习端把交给它的满批都学完了：让它写下检查点和权重文件。没攒满的那一批和各台宿主待定的那一行丢掉。
        kind = None
        if self.settings.evaluation_point and self.account.completed == self.account.target:
            # 评测点：累计模拟步恰到目标、各台宿主的账本也对得上，才写评测检查点；对不上就什么都不写，也不起评测。停下的
            # 命令恰好在最后一步结清之前到时也一样：这时已经走到评测点，写成续训检查点的话这个评测点就再也评不到。
            mismatch = self._booking_mismatch()
            if mismatch is not None:
                self._abort(RESULT_ERROR, f"计步对不上账，不写评测检查点：{mismatch}")
            kind = KIND_EVALUATION
        self._discarded_decisions = (self._slots[self._filling].count if self._filling is not None else 0) + sum(
            host.pending is not None for host in self._hosts
        )
        self._learner_stopping = True
        self._learner.send(("stop", {"directory": str(self.directory), "checkpoint": self._checkpoint_request(kind)}))

    def _booking_mismatch(self) -> str | None:
        """评测点上对账：累计模拟步恰好是目标、没有发出去还没结算的额度，而且这个训练段起点的累计模拟步加各台宿主账本里
        完成的步正好是累计模拟步。对得上返回 None。"""
        account = self.account
        if account.completed != account.target or account.outstanding:
            return f"累计模拟步 {account.completed}、目标 {account.target}、没结算的额度 {account.outstanding}"
        booked = 0
        for path in sorted((self.directory / "ledgers").glob("*.ledger")):
            if not path.stat().st_size:
                continue  # 宿主刚建好、还没写进内容的账本：没落过账
            try:
                booked += read_ledger(path).completed
            except LedgerError as error:
                return str(error)
        if self.settings.start_steps + booked != account.completed:
            return f"起点 {self.settings.start_steps} 加各台账本里完成的 {booked} 步不等于累计模拟步 {account.completed}"
        return None

    def _training_seconds(self, now: float) -> float:
        """累计训练时间：这个训练段开始时已有的，加这个训练段从开打到现在的。停着的时间不在里面。"""
        return self.settings.start_training_seconds + now - self._started

    def _checkpoint_due(self, now: float) -> bool:
        return now - self._last_checkpoint >= self.settings.checkpoint_interval or self._training_seconds(now) >= self._next_milestone

    def _check_pause(self) -> None:
        """为写检查点暂停着：在途的动作都结清、学习端把交给它的满批都学完的那一刻，让学习端写。这一刻两边的状态
        和在这个批的边界上正常停下时的一样；没攒满的那一批和各台宿主待定的那一行不进检查点，暂停完接着用。"""
        if self._pause is None or self._checkpoint_requested or self._stopping is not None:
            return
        if not self._hosts_settled(self._pause + self.settings.host_timeout) or self._learning is not None or self._queued is not None:
            return
        self._checkpoint_requested = True
        self._learner.send(("checkpoint", self._checkpoint_request()))

    def _checkpoint_request(self, kind: str | None = None) -> dict:
        """让学习端写一份检查点：采样端这一刻的累计模拟步、累计训练时间、流名、训练种子的计数、按概率挑动作用的
        随机数状态，和身份项。kind 不给时：累计训练时间过了下一个里程碑的点，这一份就是里程碑检查点，否则是续训检查点。"""
        now = time.monotonic()
        seconds = self._training_seconds(now)
        interval = self.settings.milestone_interval
        if kind is None:
            kind = KIND_RESUME
            if seconds >= self._next_milestone:
                kind = KIND_MILESTONE
                self._next_milestone = (seconds // interval + 1) * interval
        self._last_checkpoint = now
        self._sequence += 1
        provenance = {
            "kind": kind,
            "segment": self.settings.segment,
            "sequence": self._sequence,
            "written_at": time.time(),
            "forked_from": self._forked_from,
        }
        return {
            "directory": str(self.checkpoints.directory),
            "name": checkpoint_name(self._sequence, kind),
            "pause": self.settings.checkpoint_write_pause,
            "state": {
                "simulation_steps": self.account.completed,
                "training_seconds": seconds,
                "stream": self.settings.stream,
                "training_seed_count": self.seeds.count,
                "action_generator": {"device": self.device.type, "state": bytes(self._generator.get_state().tolist())},
            },
            "identity": {**self._identity, "provenance": provenance},
        }

    def _on_checkpointed(self, name: str) -> None:
        """学习端写完了一份周期性检查点：接着发额度、回动作。"""
        self._checkpoints_written += 1
        self._last_checkpoint_name = name
        self._checkpoint_requested = False
        self._end_pause()
        if self._stopping is None and self._filling is not None:
            self._resume()

    def _end_pause(self) -> None:
        if self._pause is not None:
            self._totals.checkpoint_pause += time.monotonic() - self._pause
            self._pause = None

    def _abort(self, result: str, detail: str) -> None:
        print(f"训练段中止（{result}）：{detail}", flush=True)
        try:
            self._learner.send(("abort", None))
        except (OSError, AttributeError):
            pass
        self._finish(result, detail)

    def _finish(self, result: str, detail: str | None = None) -> None:
        stopped = time.monotonic()
        elapsed = max(stopped - self._started, 1e-9)
        totals = self._totals
        steps = self.account.completed - self.settings.start_steps
        # 还没开打就收场的训练段什么都没练：累计训练时间不加。暂停结清期间中止的，这一次暂停也算进暂停占比。
        trained = self._training_seconds(stopped) if self._forward is not None else self.settings.start_training_seconds
        paused = totals.checkpoint_pause + (stopped - self._pause if self._pause is not None else 0.0)
        status = {
            "result": result,
            "detail": detail,
            "stream": self.settings.stream,
            "segment": self.settings.segment,
            "target_steps": self.account.target,
            "simulation_steps": self.account.completed,
            "segment_steps": steps,
            "outstanding_quota": self.account.outstanding,
            "training_seed_count": self.seeds.count,
            "skipped_training_seeds": len(self.seeds.skipped),
            "skipped_training_seed_indexes": self.seeds.skipped,
            "evaluation_point": self.settings.evaluation_point,
            "batches_learned": self._learned,
            "network_decisions": totals.decisions,
            "discarded_decisions": self._discarded_decisions,
            "seconds": elapsed,
            "training_seconds": trained,
            "stop_seconds": None if self._stop_started is None else stopped - self._stop_started,
            "checkpoints_written": self._checkpoints_written,
            "last_checkpoint": self._last_checkpoint_name,
            "checkpoint_pause_share": paused / elapsed,
            "forked_from": self._forked_from,
            "settings_changed": self._settings_changed,
            "steps_per_second": steps / elapsed,
            "runs_finished": totals.runs_finished,
            "runs_by_end": totals.runs_by_end,
            "step_limit_runs": totals.runs_by_end.get(EndReason.STEP_LIMIT.name.lower(), 0),
            "runs_discarded_by_crash": totals.runs_discarded_by_crash,
            "host_crashes": totals.host_crashes,
            "combat_changes_without_facts": totals.combat_changes_without_facts,
            "low_ascension_step_share": totals.steps_by_ascension.get(LOW_ASCENSION, 0) / steps if steps else 0.0,
            "forwards": totals.forwards,
            "requests_per_forward": totals.requests / totals.forwards if totals.forwards else 0.0,
            "fallback_forwards": totals.fallback_forwards,
            "host_wait_share": totals.host_wait / elapsed,
            "slot_wait_share": totals.slot_wait / elapsed,
            "slot_waits": totals.slot_waits,
            "learner_busy_share": totals.learner_busy / elapsed,
            "learner": _summarize_reports(totals.learner_reports),
            "host": None if self._hello is None else host_identity(self._hello),
        }
        try:
            self._master.send(("finished", status))
        except (OSError, AttributeError):
            pass
        raise _Finished(status)

    def _close(self) -> None:
        self._summaries.close()
        self._batches.close()
        for host in self._hosts:
            if host.connection is not None:
                host.connection.close()
            host.listener.close()
        for slot in self._slots:
            slot.close(unlink=True)
        self._control_listener.close()


def host_identity(hello) -> dict:
    """第一台宿主握手时报的、各遍的说明要记的那几项：游戏版本和主程序集哈希、读的哪种语言、玩家档案、协议格式版本。"""
    return {
        "format_version": FORMAT_VERSION,
        "game_version": hello.game_version,
        "steam_build_id": hello.steam_build_id,
        "main_assembly_sha256": hello.main_assembly_sha256.hex(),
        "language": hello.language,
        "profile_name": hello.profile_name,
        "profile_progress_sha256": hello.profile_progress_sha256.hex(),
        "profile_manifest_sha256": hello.profile_manifest_sha256.hex(),
        "vocabulary_sha256": hello.vocabulary_sha256.hex(),
        "content_table_sha256": hello.content_table_sha256.hex(),
        "entity_limit": hello.entity_limit,
        "candidate_limit": hello.candidate_limit,
    }


def _summarize_reports(reports: dict[str, list]) -> dict[str, object]:
    """每批的诊断量按训练段汇总：各批的平均（价值头的损失逐项平均）；裁剪前梯度范数的最大值取各批里最大的，
    被 GradScaler 跳过的步数取合计。不是数的批（NaN）不进平均；隔若干批才记一次的量不汇总。"""
    summary: dict[str, object] = {}
    for key, values in reports.items():
        if key == "batch":
            continue
        if key == "skipped_steps":
            summary[key] = sum(values)
        elif isinstance(values[0], (list, tuple)):
            summary[key] = [_mean(column) for column in zip(*values)]
        elif isinstance(values[0], (int, float)):
            finite = [value for value in values if math.isfinite(value)]
            summary[key] = max(finite, default=None) if key == "gradient_norm_max" else _mean(finite)
    return summary


def _mean(values) -> float | None:
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else None


def _json_safe(value):
    """NaN 写成 null：记录文件要是合规的 JSON。"""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="采样端进程，由主控起")
    parser.add_argument("--config", required=True, help="主控写的设置文件")
    arguments = parser.parse_args(argv)
    config = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    checkpoints = config["checkpoints"]
    sampler = Sampler(
        SamplerSettings(**config["sampler"]),
        LearnerSettings(**config["learner"]),
        Path(config["directory"]),
        Path(config["socket_directory"]),
        CheckpointPlan(
            Path(checkpoints["directory"]),
            None if checkpoints["start"] is None else Path(checkpoints["start"]),
            checkpoints["fork"],
            checkpoints["environment"],
        ),
        config["expected_host"],
    )
    status = sampler.run()
    return 0 if status["result"] in (RESULT_TARGET, RESULT_STOPPED) else 1


if __name__ == "__main__":
    sys.exit(main())
