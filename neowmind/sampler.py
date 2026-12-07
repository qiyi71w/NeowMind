"""采样端进程：连着全部无界面宿主，把到了的帧攒成一次前向，按概率挑动作，发计步额度，把完整的网络决策写进批位交给学习端。

一个线程、一个循环。进程结构、计步、批位怎么算满、怎么停下，写在 docs/training-design.md 的"训练程序的进程""全局训练计步"
"停下"几节；改这里要同时改那里。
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
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, Listener
from pathlib import Path
from typing import TextIO

import torch

from neowmind.advantages import NextDecision, RunEnd, combat_restarted, step_rewards
from neowmind.batch_slots import BatchSlot
from neowmind.host_protocol import (
    EXIT_FRAME_CAPACITY,
    FAULT_FRAME_CAPACITY,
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
from neowmind.random_runs import summary_fields
from neowmind.step_account import AccountingError, AmbiguousStep, LedgerError, StepAccount, read_ledger
from neowmind.training_seeds import LOW_ASCENSION, SAMPLER_ACTION_STRING, TrainingSeeds, stream_seed

# 这个训练段怎么收的场。
RESULT_TARGET = "target_reached"  # 累计模拟步走到了目标
RESULT_STOPPED = "stopped"  # 收到了停下的命令
RESULT_AMBIGUOUS = "ambiguous_step"  # 有宿主退出时留下一个没法认定的在途动作
RESULT_ERROR = "error"
RESULT_CAPACITY = "format_capacity"  # 有宿主报格式容量不足：这一局放不进帧的上限，不能跳过它接着训


def launch_id(slot: int, launch: int) -> int:
    """宿主一次启动的编号：高 32 位是它的位置，低 32 位是这个位置上第几次启动（从 1 起）。"""
    return slot << 32 | launch


def ledger_name(slot: int, launch: int) -> str:
    return f"slot-{slot:02d}-launch-{launch:04d}.ledger"


@dataclass(frozen=True)
class SamplerSettings:
    """采样端的设置。宿主数、攒批等待、单局步数上限、网络档位和常用档属于定数清单，定数试跑之前用这里的临时值。"""

    stream: str  # 这一遍的流名
    segment: int  # 训练段序号，从 1 起
    target_steps: int  # 最近的目标：累计模拟步走到这里停下
    start_steps: int = 0  # 这个训练段开始时已有的累计模拟步
    start_seed_count: int = 0  # 训练种子的计数从这里起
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
    def __init__(self, settings: SamplerSettings, learner_settings: LearnerSettings, directory: Path, socket_directory: Path) -> None:
        self.settings = settings
        self.learner_settings = learner_settings
        self.directory = directory
        self.account = StepAccount(settings.segment, settings.target_steps, settings.start_steps)
        self.seeds = TrainingSeeds(settings.stream, settings.start_seed_count)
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
        elif not ready:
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
        elif kind == "stopped":
            self._finish(self._stopping)
        else:
            self._abort(RESULT_ERROR, f"学习端发来不认得的消息 {kind!r}")

    def _build_forward(self) -> None:
        """学习端发来了初始权重：建采样端的前向，把各档长度先走一遍，然后全部连上的宿主开局。"""
        hello = self._hello
        static = build_static_inputs(hello.vocabulary, hello.content_table)
        network = PolicyNetwork(self.settings.network_size, static).to(self.device)
        self._forward = SamplingForward(
            network,
            entity_limit=hello.entity_limit,
            candidate_limit=hello.candidate_limit,
            common_length=self.settings.common_length,
            compiled=self.settings.compiled,
            fp16=self.settings.fp16,
        ).to(self.device)
        self._forward.warm_up(self.settings.hosts)
        self._generator = torch.Generator(device=self.device).manual_seed(stream_seed(SAMPLER_ACTION_STRING, self.settings.stream))
        self._start_filling(0)
        now = time.monotonic()
        self._started = now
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
        if self._filling is None and self._stopping is None:
            self._start_filling(freed)
            self._resume()

    def _send_batch(self, batch: dict) -> None:
        """把满的批位交给学习端，连同这一刻的累计模拟步：学习率按它算。"""
        batch["simulation_steps"] = self._seal_windows[batch["batch"]]["simulation_steps"] = self.account.completed
        self._learning = batch["slot"]
        self._learner.send(("learn", batch))

    def _resume(self) -> None:
        """有批位可填了：压着没回的动作现在回，没开局的宿主开局，等额度的宿主发额度。"""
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
        if self._forward is not None and self._stopping is None:
            self._start_run(host)

    def _start_run(self, host: _Host) -> None:
        index, seed, ascension = self.seeds.take()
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
        if self._stopping is not None or self._filling is None or self.account.available == 0:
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
        fields.update(stream=self.settings.stream, seed_index=run.index, segment=self.settings.segment, slot=host.slot, launch=host.launch)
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
        if self._filling is not None:
            self._start_run(host)

    # ---- 前向和批位 ----

    def _ready_requests(self) -> list[_Host]:
        """有帧等着回答、而且这一步的额度有着落的宿主。额度发完了的留着不前向，也就不回动作。"""
        if self._stopping is not None or self._forward is None:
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
        scores, values, length = self._forward(batch)
        count = len(ready)
        log_probabilities = torch.log_softmax(scores[:count], dim=1)
        actions = torch.multinomial(log_probabilities.exp(), 1, generator=self._generator)
        chosen = log_probabilities.gather(1, actions)
        rows = torch.cat((actions.float(), chosen, values[:count]), dim=1).tolist()
        for host, row in zip(ready, rows):
            self._results.append((host, int(row[0]), row[1], tuple(row[2:])))
        for tally in (self._window, self._totals):
            tally.forwards += 1
            tally.requests += count
            tally.fallback_forwards += int(length == self._forward.fallback_length)

    def _drain_results(self) -> None:
        """把前向出来的结果一台一台处理掉：上一个网络决策成行，这一个留作待定，然后回动作。
        批位都满时停在这里；让批位满的那一台，动作压着不回，等腾出批位。"""
        while self._results and self._filling is not None and self._stopping is None:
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
                if self._stopping is None:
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

    # ---- 停下 ----

    def _begin_stop(self, reason: str) -> None:
        """停发额度，不再回动作。之后只读宿主的消息来结清在途的动作。"""
        if self._stopping is None:
            self._stopping = reason
            self._stop_deadline = time.monotonic() + self.settings.host_timeout
            self._results.clear()

    def _check_stop(self) -> None:
        if self._stopping is None:
            if self.account.completed == self.account.target:
                self._begin_stop(RESULT_TARGET)
            else:
                return
        # 在途的动作结清：每台连着的宿主都停在等回答的地方。走到目标时额度已经全部结算，没有宿主还能执行动作。
        if self.account.outstanding:
            busy = [host for host in self._hosts if host.connection is not None and not host.quiet]
            if busy and time.monotonic() < self._stop_deadline:
                return
            for host in busy:
                self._lose(host, "停下时等不到它停稳")
            if any(host.opened and host.connection is None for host in self._hosts):
                return
        if self._forward is None:
            # 还没开打就要停：学习端没有可学的，也没有可写的。
            self._abort(self._stopping, "还没有开打")
        if self._learning is not None or self._queued is not None or self._learner_stopping:
            return
        # 学习端把交给它的满批都学完了：让它写下权重文件。没攒满的那一批和各台宿主待定的那一行丢掉。
        self._discarded_decisions = (self._slots[self._filling].count if self._filling is not None else 0) + sum(
            host.pending is not None for host in self._hosts
        )
        self._learner_stopping = True
        self._learner.send(("stop", {"directory": str(self.directory)}))

    def _abort(self, result: str, detail: str) -> None:
        print(f"训练段中止（{result}）：{detail}", flush=True)
        try:
            self._learner.send(("abort", None))
        except (OSError, AttributeError):
            pass
        self._finish(result, detail)

    def _finish(self, result: str, detail: str | None = None) -> None:
        elapsed = max(time.monotonic() - self._started, 1e-9)
        totals = self._totals
        steps = self.account.completed - self.settings.start_steps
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
            "batches_learned": self._learned,
            "network_decisions": totals.decisions,
            "discarded_decisions": self._discarded_decisions,
            "seconds": elapsed,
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
    sampler = Sampler(
        SamplerSettings(**config["sampler"]),
        LearnerSettings(**config["learner"]),
        Path(config["directory"]),
        Path(config["socket_directory"]),
    )
    status = sampler.run()
    return 0 if status["result"] in (RESULT_TARGET, RESULT_STOPPED) else 1


if __name__ == "__main__":
    sys.exit(main())
