"""采样端进程：连着全部无界面宿主，把到了的帧攒成一次前向，按概率挑动作，发计步额度，把完整的网络决策写进批位交给学习端。
候选做法的组别另由它排镜像对、抽整局偏好、算每局的整局回报，把打完的镜像对随批交给学习端。

一个线程、一个循环。进程结构、计步、批位怎么算满、怎么停下、什么时候写检查点，写在 docs/training-design.md 的
"训练程序的进程""全局训练计步""停下""检查点"几节，镜像对和整局偏好写在"候选做法"一节；改这里要同时改那里。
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

from neowmind.advantages import NextDecision, RunEnd, RunReturn, combat_restarted, step_rewards
from neowmind.candidate import (
    METHOD_CONTROL,
    PROBE_PRE_CHECK,
    CandidateSettings,
    FinishedPair,
    PreferenceTable,
    draw_direction,
    draw_sign,
    preference_length,
    run_plan,
)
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
from neowmind.evaluation import DEFAULT_GROUP_SIZE, RUN_TRIAL, checkpoint_run_kind, is_formal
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
from neowmind.training_seeds import LOW_ASCENSION, SAMPLER_ACTION_STRING, SAMPLER_PREFERENCE_STRING, TrainingSeeds, stream_seed

DEFAULT_STEP_LIMIT = 10_000

# 这个训练段怎么收的场。
RESULT_TARGET = "target_reached"  # 累计模拟步走到了目标
RESULT_STOPPED = "stopped"  # 收到了停下的命令
RESULT_AMBIGUOUS = "ambiguous_step"  # 有宿主退出时留下一个没法认定的在途动作
RESULT_ERROR = "error"
RESULT_CAPACITY = "format_capacity"  # 有宿主报格式容量不足：这一局放不进帧的上限，不能跳过它接着训
RESULT_REFUSED = "checkpoint_refused"  # 检查点和这次握手的内容、或者正式训练里和当前的配置对不上：没有开打
RESULT_PROBE = "probe_finished"  # 冻结权重的试跑把排到的局都打完了


def launch_id(slot: int, launch: int) -> int:
    """宿主一次启动的编号：高 32 位是它的位置，低 32 位是这个位置上第几次启动（从 1 起）。"""
    return slot << 32 | launch


def ledger_name(slot: int, launch: int) -> str:
    return f"slot-{slot:02d}-launch-{launch:04d}.ledger"


@dataclass(frozen=True)
class SamplerSettings:
    """采样端的设置。宿主数、攒批等待、单局步数上限、网络档位、常用档和每组局数属于定数清单。"""

    stream: str  # 这一遍的流名
    segment: int  # 训练段序号，从 1 起
    target_steps: int  # 最近的目标：累计模拟步走到这里停下
    evaluation_point: bool = False  # 目标是评测点：走到时写的是评测检查点
    start_steps: int = 0  # 这个训练段开始时已有的累计模拟步
    start_seed_count: int = 0  # 训练种子的计数从这里起
    start_training_seconds: float = 0.0  # 这个训练段开始时已有的累计训练时间
    method: str = METHOD_CONTROL  # 组别
    run_kind: str = RUN_TRIAL  # 运行类型，见 neowmind/evaluation.py
    hosts: int = 80
    gather_wait: float = 200e-6  # 攒批等待：第一帧到了之后最多再等这么久就前向
    quota_chunk: int = 16  # 每次回宿主时把它手上的额度补到这么多步
    step_limit: int = DEFAULT_STEP_LIMIT
    network_size: str = "256x6"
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


def method_settings(settings: SamplerSettings, learner_settings: LearnerSettings, candidate: CandidateSettings) -> dict:
    """取法各数：学习端的全部定数，角色和前向的两个开关，加候选做法的扰动幅度、整局回报那一项权重的起始值和接续试跑的
    缩放（对照组都是空的）。值都写成 JSON 里的样子（元组成了列表）：主控、采样端各算一份，检查点里再存一份，三处要比得上。"""
    values = {
        **asdict(learner_settings),
        "character": settings.character,
        "fp16": settings.fp16,
        "compiled": settings.compiled,
        "perturbation": candidate.perturbation,
        "pair_weight": candidate.pair_weight,
        "pair_weight_target_ratio": candidate.pair_weight_target_ratio,
        "pair_weight_rescale_at": candidate.pair_weight_rescale_at,
    }
    return json.loads(json.dumps(values))


@dataclass(frozen=True)
class CheckpointPlan:
    """这个训练段和检查点有关的安排，主控定的。里面有本机路径，不进训练段的记录。"""

    directory: Path  # 这一遍的检查点目录，新的检查点写在这里
    start: Path | None = None  # 从哪份检查点起；None 是从零起
    fork: bool = False  # start 是另一条运行的检查点：从它分出这一次运行
    environment: dict = field(default_factory=dict)  # 写进检查点的 commit 和环境各项，主控启动时读的


@dataclass
class _Pair:
    """一个镜像对：两局用同一个训练种子和进阶，带相反的整局偏好。方向、长度和先开的那一局带正还是负在第一局开局时定下。"""

    key: int  # 先排的那一局的局编号：偏好表和交给学习端的镜像对靠它对上
    seed_index: int
    perturbation: float  # τ
    opened: bool = False  # 第一局开局了
    direction: torch.Tensor | None = None  # ẑ；第一局开局时还没有折算量 r 就一直是 None，两局都不带整局偏好
    length: float = 0.0  # 偏好长度 L
    first_sign: int = 1  # 先开的那一局带 +ẑ（1）还是 −ẑ（−1）
    returns: list[RunReturn | None] = field(default_factory=lambda: [None, None])  # 带 +ẑ、带 −ẑ 两局打完时的整局回报
    voided: bool = False  # 有一局崩溃了：这一对不进整局回报那一步


@dataclass
class _Run:
    index: int  # 训练种子的计数
    run_id: int  # 局编号：计数 × 每个训练种子排的局数 + 它排第几；每个种子只排一局时就是计数
    seed: str
    ascension: int
    perturbation: float = 0.0  # 排给它的 τ；0 是不带整局偏好
    pair: _Pair | None = None
    preference: torch.Tensor | None = None  # 开局时定下、整局不变的整局偏好，加在战斗外那组权重上；None 是不带
    positive: bool = True  # 镜像对里带 +ẑ 的那一局
    returns: RunReturn = field(default_factory=RunReturn)  # 镜像对里的局到目前为止的整局回报

    @property
    def applied(self) -> float:
        """实际带的 τ：开局时还没有折算量、没带上整局偏好的是 0。"""
        return self.perturbation if self.preference is not None else 0.0


@dataclass
class _BatchExtras:
    """一个批位随交批的消息带给学习端的：偏好表，和后打完那一局的最后一行落在这一批里的镜像对。"""

    vectors: list[tuple[float, ...]] = field(default_factory=list)
    owners: list[int | None] = field(default_factory=list)
    ids: dict[int, int] = field(default_factory=dict)  # 局编号到偏好表里的编号
    pairs: list[FinishedPair] = field(default_factory=list)

    def preference_id(self, run: _Run) -> int:
        """这一局的行在这一批里记的偏好编号：不带是 0，带的第一次写进这一批时进偏好表。"""
        if run.preference is None:
            return 0
        if run.run_id not in self.ids:
            self.vectors.append(tuple(run.preference.tolist()))
            self.owners.append(None if run.pair is None else run.pair.key)
            self.ids[run.run_id] = len(self.vectors)
        return self.ids[run.run_id]

    def table(self) -> PreferenceTable:
        return PreferenceTable(tuple(self.vectors), tuple(self.owners))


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
    attention_count_max: int = 0  # 这段时间里前向实际最多的过注意力条数
    host_wait: float = 0.0
    slot_wait: float = 0.0

    def extend(self, later: _Window) -> None:
        """把紧接着的一段并进来：计数和时间相加，实际最多的过注意力条数取两段里大的。"""
        for name in ("steps", "low_ascension_steps", "forwards", "requests", "fallback_forwards", "host_wait", "slot_wait"):
            setattr(self, name, getattr(self, name) + getattr(later, name))
        self.attention_count_max = max(self.attention_count_max, later.attention_count_max)


@dataclass
class _Totals:
    forwards: int = 0
    requests: int = 0
    fallback_forwards: int = 0
    attention_count_max: int = 0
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
    # 候选做法：打完的镜像对（进了整局回报那一步或信号检查）、其中整局回报相等的、作废的、第一局开局时还没有折算量的。
    pairs_finished: int = 0
    pairs_tied: int = 0
    pairs_voided: int = 0
    pairs_without_preference: int = 0
    # 预查：实际带的 τ（0 是不带）→ [打完的局数, 到达层数合计, 交给学习端的镜像对数, 其中整局回报相等的]。
    tiers: dict[float, list[int]] = field(default_factory=dict)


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
        candidate: CandidateSettings = CandidateSettings(),
    ) -> None:
        """expected_host：正式训练过了准入时，环境钥匙里由宿主定的几项，第一台宿主握手时核对。candidate：候选做法的
        几个数和试跑的打法，对照组全是空的。"""
        self.settings = settings
        self.learner_settings = learner_settings
        self.candidate = candidate
        self.directory = directory
        self.expected_host = expected_host
        self.account = StepAccount(settings.segment, settings.target_steps, settings.start_steps)
        # 派生出的训练种子撞上任何一个评测种子就跳过。种子文件先拿定稿的哈希核对，对不上就起不来。
        evaluation_seeds = frozenset(seed for pool in load_pools().values() for seed in pool)
        self.seeds = TrainingSeeds(settings.stream, settings.start_seed_count, evaluation_seeds)
        # 每个训练种子上排的局；宿主空出来时先接排好了还没开的（镜像对缺的另一半）。
        self._plan = run_plan(settings.method, candidate)
        self._unstarted: deque[_Run] = deque()
        self.checkpoints = checkpoints
        # 从检查点起时，这里只留采样端要的：按概率挑动作和抽整局偏好用的两份随机数状态，和拿来核对的身份项。
        self._start_generator: dict | None = None
        start_preference: torch.Tensor | None = None
        self._start_identity: dict | None = None
        self._sequence = 0  # 这一遍已经写到第几份检查点
        self._forked_from: dict | None = None
        if checkpoints.start is not None:
            saved = read_checkpoint(checkpoints.start)
            self._start_generator = saved["state"]["action_generator"]
            # 对照组的检查点里这一项是空的（本票之前写的没有这一项）：从流名定的起点起。
            start_preference = saved["state"].get("preference_generator")
            self._start_identity = saved["identity"]
            provenance = saved["identity"]["provenance"]
            if checkpoints.fork:
                self._forked_from = {
                    "stream": saved["state"]["stream"],
                    "run_kind": checkpoint_run_kind(saved["identity"]),
                    "sequence": provenance["sequence"],
                    "kind": provenance["kind"],
                    "simulation_steps": saved["state"]["simulation_steps"],
                }
            else:
                self._sequence = provenance["sequence"]
                self._forked_from = provenance["forked_from"]
        # 抽整局偏好的方向和正负用的随机数：只有候选做法的组别有，在 CPU 上。
        self._preference_generator: torch.Generator | None = None
        if settings.method != METHOD_CONTROL:
            self._preference_generator = torch.Generator()
            if start_preference is None:
                self._preference_generator.manual_seed(stream_seed(SAMPLER_PREFERENCE_STRING, settings.stream))
            else:
                self._preference_generator.set_state(start_preference)
        self._scale: float | None = None  # 折算整局偏好长度用的量 r：学习端随权重发来，一遍的第一批学完之前是空的
        self._identity: dict | None = None
        self._static = None
        self._settings_changed: dict[str, list] = {}
        self.device = torch.device(settings.device)
        self._control_path = socket_directory / "control.sock"
        self._control_listener = Listener(str(self._control_path), family="AF_UNIX")
        self._hosts = [_Host(slot, HostListener(socket_directory / f"host-{slot:02d}.sock")) for slot in range(settings.hosts)]
        self._selector = selectors.DefaultSelector()  # 全部连接，和攒批截止的计时器
        self._control = selectors.DefaultSelector()  # 只有主控和学习端：两个批位都满时只等它们
        # 攒批截止按绝对时刻由计时器 fd 唤醒：epoll 的超时按毫秒向上取整，亚毫秒的攒批等待会被拉长到 1 ms。
        self._timer = os.timerfd_create(time.CLOCK_MONOTONIC, flags=os.TFD_NONBLOCK | os.TFD_CLOEXEC)
        self._selector.register(self._timer, selectors.EVENT_READ, ("timer", None))
        self._timer_deadline: float | None = None  # 计时器现在布置在哪个截止上；None 是没布置
        self._master: Connection | None = None
        self._learner: Connection | None = None
        self._hello = None
        self._character = 0
        self._forward: SamplingForward | None = None
        self._generator: torch.Generator | None = None
        self._slots: list[BatchSlot] = []
        self._extras = [_BatchExtras(), _BatchExtras()]  # 两个批位各自随交批带的偏好表和打完的镜像对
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
        self._set_timer(self._gather_deadline)
        # 全员就绪不等截止；有截止时由计时器唤醒，1 秒只是没有截止时的安全等待。
        timeout = 0.0 if ready and not stalled and len(ready) == self.settings.hosts else 1.0
        waiting = {host.slot: host.request for host in ready}
        events = (self._control if stalled else self._selector).select(timeout)
        woke = time.monotonic()  # 这一轮读到的请求最晚在这一刻已经到了
        waited = woke - now
        if stalled:
            self._window.slot_wait += waited
            self._totals.slot_wait += waited
        elif not ready and self._pause is None:
            self._window.host_wait += waited
            self._totals.host_wait += waited
        expired = False
        # 主控的消息先读完：一台宿主连上来之前，主控说它是第几次启动的那条消息已经在路上了。
        for key, _ in sorted(events, key=lambda event: event[0].data[0] != "master"):
            kind, host = key.data
            if kind == "master":
                while self._master.poll():
                    self._on_master()
            elif kind == "learner":
                self._on_learner()
            elif kind == "timer":
                # 不读掉：这一轮没前向的话，计时器留着可读，下一轮立即再醒；换截止时 _set_timer 重新布置。
                expired = True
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
            if expired:
                # 截止到了：这一波只带这次等待之前就已就绪的请求；同一轮里才读到的留到下一波。
                wave = [host for host in ready if waiting.get(host.slot) is host.request]
            elif len(ready) == self.settings.hosts:
                wave = ready
            else:
                wave = []
            if wave:
                self._run_forward(wave)  # 前向清掉这一波的截止
                self._drain_results()
            elif expired:
                self._gather_deadline = None
            if len(wave) < len(ready) and self._gather_deadline is None:
                # 这一轮才读到、没进这一波的头一个请求：凑批的等待从读到它时算起，不等前向做完。
                self._gather_deadline = woke + self.settings.gather_wait
        self._check_stop()
        self._check_pause()

    def _set_timer(self, deadline: float | None) -> None:
        """把攒批截止的计时器布置到 deadline（单调时钟的绝对时刻）；None 解除。重新布置也清掉已经到期、还没读掉的那次。"""
        if deadline == self._timer_deadline:
            return
        self._timer_deadline = deadline
        os.timerfd_settime_ns(self._timer, flags=os.TFD_TIMER_ABSTIME, initial=0 if deadline is None else max(1, round(deadline * 1e9)))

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
            # 初始权重随带检查点里的折算量 r（从零起时是空的）。
            self._scale = message.get("preference_scale")
            self._build_forward()
        elif kind in ("learned", "observed"):
            # 冻结权重的试跑交的批只记下量（observed），不发新权重。
            self._on_learned(message)
        elif kind == "checkpointed":
            self._on_checkpointed(message["name"])
        elif kind == "stopped":
            if message["checkpoint"] is not None:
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
        self._extras[slot] = _BatchExtras()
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
        # 学习端学完一批新算出的 r 随这一批的新权重一起到：之后开出第一局的镜像对用它折算偏好长度。
        if message["report"].get("preference_scale") is not None:
            self._scale = message["report"]["preference_scale"]
        self._batches.write(json.dumps(_json_safe(record), sort_keys=True) + "\n")
        self._batches.flush()
        freed = self._learning
        self._learning = None
        if self._queued is not None:
            self._send_batch(self._queued)
            self._queued = None
        probe = self.candidate.probe is not None
        if self._stopping is None and self._pause is None and not probe and self._checkpoint_due(time.monotonic()):
            # 到了该写检查点的时候：从这个批的边界起暂停，等在途的动作结清。
            self._pause = time.monotonic()
        if self._filling is None and self._stopping is None:
            self._start_filling(freed)
            self._resume()

    def _send_batch(self, batch: dict) -> None:
        """把满的批位交给学习端，连同这一刻的累计模拟步：学习率按它算。训练段汇总的镜像对数在这里累计：一批只在这里
        交一次，排着的批被撤回重填、停下时丢掉的批都不算。"""
        batch["simulation_steps"] = self._seal_windows[batch["batch"]]["simulation_steps"] = self.account.completed
        self._learning = batch["slot"]
        self._learner.send(("learn", batch))
        totals = self._totals
        for pair in batch.get("pairs", ()):
            totals.pairs_finished += 1
            totals.pairs_tied += pair.outcome == 0
            if self.candidate.probe == PROBE_PRE_CHECK:
                tier = totals.tiers.setdefault(pair.perturbation, [0, 0, 0, 0])
                tier[2] += 1
                tier[3] += pair.outcome == 0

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
                        "fork": self.checkpoints.fork,
                        "method": self.settings.method,
                        "candidate": self.candidate.as_dict(),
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
                "method_settings": method_settings(settings, self.learner_settings, self.candidate),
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
        run = self._next_run()
        if run is None:
            return  # 冻结权重的试跑排到的局都开出去了：这台宿主空着
        self._open_preference(run)
        grant = self._top_up(host)
        self.account.start_run(host.launch_id, run.run_id)
        host.run = run
        host.pending = None
        host.claimed = 0
        host.run_rows = 0
        host.quiet = False
        self._send(
            host,
            lambda: host.connection.start_run(
                run.seed,
                run.ascension,
                self._character,
                self.settings.step_limit,
                run.run_id,
                grant=grant,
                segment_id=self.settings.segment,
                launch_id=host.launch_id,
            ),
        )

    def _next_run(self) -> _Run | None:
        """宿主空出来时接的下一局：先接排好了还没开的（镜像对缺的另一半），没有才领一个新的训练种子、按排法排下它的各局。
        冻结权重的试跑领到 probe_seeds 为止，之后返回 None。"""
        if self._unstarted:
            return self._unstarted.popleft()
        limit = self.candidate.probe_seeds
        if limit is not None and self.seeds.count >= limit:
            return None
        skipped = len(self.seeds.skipped)
        index, seed, ascension = self.seeds.take()
        for skip in self.seeds.skipped[skipped:]:
            print(f"训练种子计数 {skip} 派生出的种子是评测种子，跳过", flush=True)
        pairs: dict[int, _Pair] = {}
        runs = []
        for position, planned in enumerate(self._plan):
            run_id = index * len(self._plan) + position
            if planned.pair is not None and planned.pair not in pairs:
                pairs[planned.pair] = _Pair(run_id, index, planned.perturbation)
            pair = None if planned.pair is None else pairs[planned.pair]
            runs.append(_Run(index, run_id, seed, ascension, planned.perturbation, pair))
        self._unstarted.extend(runs[1:])
        return runs[0]

    def _open_preference(self, run: _Run) -> None:
        """一局开局时定下它整局带的整局偏好。镜像对在第一局开局时抽方向、按这一刻的 r 折算长度、随机定先开的这一局带
        正还是负，第二局带相反的；还没有 r 时两局都不带。不成对的局（备选）各抽各的。"""
        if not run.perturbation:
            return
        generator, width = self._preference_generator, self._forward.network.width
        pair = run.pair
        if pair is None:
            if self._scale is not None:
                length = preference_length(run.perturbation, width, self._scale)
                direction = draw_direction(generator, width)
                run.preference = draw_sign(generator) * length * direction
            return
        if pair.opened:
            sign = -pair.first_sign
        else:
            pair.opened = True
            if self._scale is not None:
                pair.length = preference_length(run.perturbation, width, self._scale)
                pair.direction = draw_direction(generator, width)
                pair.first_sign = draw_sign(generator)
            sign = pair.first_sign
        run.positive = sign > 0
        if pair.direction is not None:
            run.preference = sign * pair.length * pair.direction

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
                if host.run.pair is not None:
                    # 整局回报按这一局的全部事实算，包括第一个网络决策之前的那几条。
                    host.run.returns.add(facts)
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
        receipt = Receipt(self.settings.segment, host.launch_id, host.run.run_id, completed_steps)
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
        if outcome.run_id != run.run_id:
            raise ProtocolError(f"结局是局 {outcome.run_id} 的，这台宿主在打局 {run.run_id}")
        self._settle(host, outcome.steps)
        # 触顶的局照常进数据、照常成对，结尾和死亡一样：之后的价值是 0，不补奖励。
        end = RunEnd(outcome.end_reason, outcome.hp, outcome.max_hp)
        if run.pair is not None:
            run.returns.add(outcome.facts, end)
        reason = outcome.end_reason.name.lower()
        totals = self._totals
        totals.runs_finished += 1
        totals.runs_by_end[reason] = totals.runs_by_end.get(reason, 0) + 1
        fields = summary_fields(run.seed, run.ascension, run.run_id, outcome)
        # simulation_steps 是这一局结束、结算之后的累计模拟步：曲线数字按它分窗口。
        fields.update(
            stream=self.settings.stream,
            seed_index=run.index,
            segment=self.settings.segment,
            slot=host.slot,
            launch=host.launch,
            simulation_steps=self.account.completed,
        )
        if self.settings.method != METHOD_CONTROL:
            fields.update(
                perturbation=run.applied,
                pair=None if run.pair is None else run.pair.key,
                run_return=run.returns.value if run.pair is not None else None,
            )
        self._summaries.write(json.dumps(fields, sort_keys=True) + "\n")
        self._summaries.flush()
        if self._stopping is not None:
            # 这一局结束了：它在等学习端的那一批里的行不再是没打完的局的，宿主之后断开也不丢。
            host.run = None
            host.run_rows = 0
            return
        if self.candidate.probe == PROBE_PRE_CHECK:
            tier = totals.tiers.setdefault(run.applied, [0, 0, 0, 0])
            tier[0] += 1
            tier[1] += outcome.total_floor
        if host.pending is not None:
            self._commit(host, outcome.facts, end)
        else:
            self._run_ended(run)
        host.run = None
        if self._filling is not None and self._pause is None:
            self._start_run(host)

    def _run_ended(self, run: _Run) -> None:
        """一局打完了，它的最后一行（有的话）已经写进正在填的批位：镜像对的两局都打完时，这一对落在这一批里，随这一批
        交给学习端。作废的对、第一局开局时还没有折算量的对不交。"""
        pair = run.pair
        if pair is None:
            return
        pair.returns[0 if run.positive else 1] = run.returns
        if None in pair.returns or pair.voided:
            return
        if pair.direction is None:
            self._totals.pairs_without_preference += 1
            return
        positive, negative = pair.returns
        outcome = (positive.units > negative.units) - (positive.units < negative.units)
        self._extras[self._filling].pairs.append(
            FinishedPair(pair.key, pair.seed_index, pair.perturbation, tuple(pair.direction.tolist()), outcome, (positive.value, negative.value))
        )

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
        offsets = None
        if any(host.run.preference is not None for host in ready):
            # 带整局偏好的局：这一行的偏移是它的整局偏好，加在战斗外那组权重上；其余行是零。记下的概率是带偏好的。
            offsets = torch.zeros(self.settings.hosts, self._forward.network.width)
            for row, host in enumerate(ready):
                if host.run.preference is not None:
                    offsets[row] = host.run.preference
            offsets = offsets.to(self.device)
        outputs = self._forward(batch, offsets)
        scores, values, dangling = outputs.scores, outputs.values, outputs.dangling
        for tally in (self._window, self._totals):
            tally.forwards += 1
            tally.requests += len(ready)
            tally.fallback_forwards += int(outputs.attention_length == self._forward.fallback_length)
            tally.attention_count_max = max(tally.attention_count_max, outputs.attention_count_max)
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
        run = host.run
        if host.slot_rows == 0:
            host.slot_claimed = host.claimed
        preference = self._extras[self._filling].preference_id(run)
        slot.append(pending.payload, host.slot, pending.action, pending.log_prob, pending.values, facts, end, preference)
        self._totals.decisions += 1
        host.pending = None
        host.slot_rows += 1
        host.last_ended = end is not None
        if end is not None:
            host.claimed = 0
            host.run_rows = 0
            self._run_ended(run)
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
        extras = self._extras[index]
        batch = {"slot": index, "batch": self._sealed, "rows": slot.count}
        self._seal_windows[self._sealed] = {
            "batch": self._sealed,
            "seconds_since_start": now - self._started,
            "window_seconds": elapsed,
            "window_steps": window.steps,
            "low_ascension_step_share": window.low_ascension_steps / window.steps if window.steps else 0.0,
            "forwards": window.forwards,
            "requests_per_forward": window.requests / window.forwards if window.forwards else 0.0,
            "fallback_forwards": window.fallback_forwards,
            "attention_count_max": window.attention_count_max,
            "host_wait_share": window.host_wait / elapsed,
            "slot_wait_share": window.slot_wait / elapsed,
        }
        if self.settings.method != METHOD_CONTROL:
            # 偏好表和打完的镜像对随交批的消息走，不进批位。
            batch.update(preferences=extras.table(), pairs=tuple(extras.pairs))
            self._seal_windows[self._sealed].update(
                rows=slot.count, pairs=len(extras.pairs), tied_pairs=sum(pair.outcome == 0 for pair in extras.pairs)
            )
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
                if self._stopping is None:
                    self._totals.runs_discarded_by_crash += 1
                    self._void(host.run)
                host.run = None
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

    def _void(self, run: _Run) -> None:
        """镜像对里有一局崩溃了：另一局照常打完、它的行照常交给学习端，这一对作废，不进整局回报那一步；这个训练种子不重打。"""
        pair = run.pair
        if pair is not None and not pair.voided:
            pair.voided = True
            self._totals.pairs_voided += 1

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
            elif self._probe_done():
                self._begin_stop(RESULT_PROBE)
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
        probe = self.candidate.probe is not None
        if self._stopping == RESULT_PROBE and self._filling is not None and self._slots[self._filling].count:
            # 冻结权重的试跑打完了排下的局：没攒满的那一批也交给学习端，打完的镜像对一个不落；学完它再停。这时每一局都已
            # 打完，批里没有接到下一批的局。别的缘故停下时照常丢掉它：落在里面的镜像对整对不算，前面批里的不受影响。
            self._seal()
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
        # 冻结权重的试跑不写检查点和权重文件：学习端只写下它攒的量。
        checkpoint = None if probe else self._checkpoint_request(kind)
        self._learner.send(("stop", {"directory": str(self.directory), "checkpoint": checkpoint}))

    def _probe_done(self) -> bool:
        """冻结权重的试跑领到了 probe_seeds 个训练种子，排下的局都开出去了，也都打完了（或者崩溃了）。"""
        limit = self.candidate.probe_seeds
        return (
            limit is not None
            and self.seeds.count >= limit
            and not self._unstarted
            and all(host.run is None for host in self._hosts)
        )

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
        """让学习端写一份检查点：采样端这一刻的累计模拟步、累计训练时间、流名、训练种子的计数、按概率挑动作和抽整局偏好
        用的两份随机数状态（对照组没有后一份），和身份项。kind 不给时：累计训练时间过了下一个里程碑的点，这一份就是里程碑
        检查点，否则是续训检查点。"""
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
                "preference_generator": None
                if self._preference_generator is None
                else bytes(self._preference_generator.get_state().tolist()),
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
            "attention_count_max": totals.attention_count_max,
            "host_wait_share": totals.host_wait / elapsed,
            "slot_wait_share": totals.slot_wait / elapsed,
            "slot_waits": totals.slot_waits,
            "learner_busy_share": totals.learner_busy / elapsed,
            "learner": _summarize_reports(totals.learner_reports),
            "host": None if self._hello is None else host_identity(self._hello),
        }
        if self.settings.method != METHOD_CONTROL:
            status["candidate"] = self._candidate_status()
        report_finished(self._master, status)
        raise _Finished(status)

    def _candidate_status(self) -> dict:
        """候选做法按训练段汇总的量：交给学习端的镜像对数、其中整局回报相等的、作废的、第一局开局时还没有折算量的，
        收场时的 r；预查另有各档实际带的 τ 上打完的局数、平均到达层数、交给学习端的镜像对数和整局回报相等的对占比
        （0 是不带偏好的局）。"""
        totals = self._totals
        status: dict[str, object] = {
            "probe": self.candidate.probe,
            "pairs_finished": totals.pairs_finished,
            "pairs_tied": totals.pairs_tied,
            "pairs_voided": totals.pairs_voided,
            "pairs_without_preference": totals.pairs_without_preference,
            "preference_scale": self._scale,
        }
        if self.candidate.probe == PROBE_PRE_CHECK:
            status["tiers"] = [
                {
                    "perturbation": perturbation,
                    "runs": runs,
                    "mean_total_floor": floors / runs if runs else None,
                    "pairs": pairs,
                    "tied_share": tied / pairs if pairs else None,
                }
                for perturbation, (runs, floors, pairs, tied) in sorted(totals.tiers.items())
            ]
        return status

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
        self._selector.close()
        self._control.close()
        os.close(self._timer)


# 协调进程报完收场后等主控收掉宿主的最长时间：主控收到收场就结束全部宿主，然后关掉控制连接。
HOSTS_STOPPED_WAIT = 60.0


def report_finished(master: Connection | None, status: dict) -> None:
    """把收场报给主控，等它结束全部宿主（它随后关掉控制连接）再返回，之后协调进程才关和宿主的连接。
    先关连接的话，停在一局当中等动作的宿主会读到断开，当成局内意外断开写一份半截对局记录。"""
    if master is None:
        return
    try:
        master.send(("finished", status))
        deadline = time.monotonic() + HOSTS_STOPPED_WAIT
        while master.poll(max(0.0, deadline - time.monotonic())):
            master.recv()
    except (EOFError, OSError):
        pass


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
    被 GradScaler 跳过的步数取合计。不是数的批（NaN）不进平均，这一批没有的量（空）不算这一批；隔若干批才记一次的量
    不汇总。"""
    summary: dict[str, object] = {}
    for key, values in reports.items():
        present = [value for value in values if value is not None]
        if key == "batch" or not present:
            continue
        if key == "skipped_steps":
            summary[key] = sum(present)
        elif isinstance(present[0], (list, tuple)):
            summary[key] = [_mean(column) for column in zip(*present)]
        elif isinstance(present[0], (int, float)):
            finite = [value for value in present if math.isfinite(value)]
            summary[key] = max(finite, default=None) if key in ("gradient_norm_max", "ratio_deviation_max") else _mean(finite)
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
        CandidateSettings.from_dict(config["candidate"]),
    )
    status = sampler.run()
    return 0 if status["result"] in (RESULT_TARGET, RESULT_STOPPED, RESULT_PROBE) else 1


if __name__ == "__main__":
    sys.exit(main())
