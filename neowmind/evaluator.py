"""评测端进程：评测模式下代替采样端，没有学习端。它连着全部无界面宿主，按齐步走用静态组把一份评测检查点在该读的池上
评完，每评完一组整份写下这一组的结果。

一个线程、一个循环。评测的规矩写在 docs/evaluation-protocol.md，进程和留下的文件写在 docs/training-design.md 的
"评测模式"一节；改这里要同时改那两处。
"""

from __future__ import annotations

import argparse
import io
import json
import selectors
import sys
import time
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, Listener
from pathlib import Path

import torch

from neowmind.checkpoint import KIND_EVALUATION, CheckpointRefused, check_content, read_checkpoint
from neowmind.evaluation import (
    ACTION_CHOICE,
    ADMITTED_BY,
    DECISIONS,
    DEFAULT_GROUP_SIZE,
    END_HOST_CRASH,
    FIRST_GROUP,
    GROUPS,
    RECORDS,
    STATES,
    SUMMARY,
    EvaluationRefused,
    Group,
    action_seed,
    checkpoint_run_kind,
    group_path,
    is_formal,
    owed_groups,
    run_id,
    run_name,
    summarize,
)
from neowmind.evaluation_pools import DEVELOPMENT, load_pools
from neowmind.files import write_atomically, write_json
from neowmind.host_protocol import (
    EXIT_FRAME_CAPACITY,
    FAULT_FRAME_CAPACITY,
    GLOBAL_STEP,
    HostConnection,
    HostFault,
    HostListener,
    MessageType,
    ProtocolError,
    frame_header,
    parse_outcome,
)
from neowmind.network_inputs import build_static_inputs, raw_batch
from neowmind.policy_network import PolicyNetwork, SamplingForward
from neowmind.qualification import host_mismatch
from neowmind.random_runs import summary_fields
from neowmind.sampler import DEFAULT_STEP_LIMIT, RESULT_CAPACITY, RESULT_ERROR, RESULT_STOPPED, host_identity, report_finished

RESULT_COMPLETED = "completed"  # 欠着的组都评完了
RESULT_REFUSED = "evaluation_refused"  # 检查点和这次握手的内容、或者评测的设置和已评完的组对不上：没有开评
GLOBAL_ACT = 3
GLOBAL_TOTAL_FLOOR = 4


@dataclass(frozen=True)
class EvaluationSettings:
    """评测模式的设置。每组局数、单局步数上限和帧的上限（宿主握手时报）属于定数清单。"""

    hosts: int
    group_size: int = DEFAULT_GROUP_SIZE
    step_limit: int = DEFAULT_STEP_LIMIT
    device: str = "cuda"
    fp16: bool = True
    character: str = "CHARACTER.IRONCLAD"
    host_timeout: float = 120.0  # 一条消息读到一半最多等这么久


@dataclass
class _Member:
    """一组里的一局：槽位按种子的序号固定，就是它在这一组每次前向里的行。generator 是这一局按概率抽动作用的随机数，
    起点只由种子和进阶定（evaluation.action_seed）。"""

    seed_index: int
    seed: str
    ascension: int
    run_id: int
    host: _Host | None = None
    request: bytes | None = None  # 等着回答的帧
    last_globals: tuple[int, ...] | None = None
    result: dict | None = None  # 这一局完了（结局到了，或者宿主崩溃）
    steps: list[int] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    values: list[torch.Tensor] = field(default_factory=list)
    scores: list[torch.Tensor] = field(default_factory=list)
    probabilities: list[torch.Tensor] = field(default_factory=list)
    generator: torch.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.generator = torch.Generator().manual_seed(action_seed(self.seed, self.ascension))


@dataclass
class _Running:
    group: Group
    block: int
    members: list[_Member]
    started: float
    started_at: float
    forwards: int = 0
    attention_count_max: int = 0  # 这一组前向实际最多的过注意力条数


@dataclass
class _Host:
    slot: int
    listener: HostListener
    launch: int = 0
    connection: HostConnection | None = None
    member: _Member | None = None


class _Finished(Exception):
    """评测模式收场了。"""


class Evaluator:
    def __init__(
        self,
        settings: EvaluationSettings,
        checkpoint: Path,
        results: Path,
        socket_directory: Path,
        session: int,
        *,
        groups: list[Group] | None = None,
        admitted_by: str | None = None,
        expected_host: dict | None = None,
    ) -> None:
        """groups 不给时评这份评测检查点上欠着的组，评完写汇总；给了（资格生成的一遍、复评）只评这几组，只能是开发池的，
        不写汇总。admitted_by 是放行这次评测的通过记录的名字，记进每一组的结果。expected_host 是环境钥匙里由宿主定的
        几项，第一台宿主握手时核对。"""
        if settings.hosts < settings.group_size:
            raise EvaluationRefused(f"宿主数 {settings.hosts} 不到每组局数 {settings.group_size}")
        if groups is not None and any(group.pool != DEVELOPMENT for group in groups):
            raise EvaluationRefused("另指的组只能是开发池的：别的池读不读只由评测检查点自己的评测点决定")
        self.settings = settings
        self.results = results
        self.session = session
        self.checkpoint = checkpoint
        self.admitted_by = admitted_by
        self.expected_host = expected_host
        saved = read_checkpoint(checkpoint)
        identity = saved["identity"]
        if identity["provenance"]["kind"] != KIND_EVALUATION:
            raise EvaluationRefused(f"{checkpoint.name} 不是评测检查点：只有评测检查点能评")
        self.run_kind = checkpoint_run_kind(identity)
        self.network_size = identity["structure"]["network_size"]
        self.steps = saved["state"]["simulation_steps"]
        self._content = identity["content"]
        self._averaged = saved["state"]["averaged_weights"]
        self._fixing_list = identity["written"]["fixing_list"]
        self.summarizes = groups is None
        self.pending = owed_groups(results, self.run_kind, self.steps, settings.group_size) if groups is None else list(groups)
        self.owed_at_start = len(self.pending)
        self.pools = load_pools()
        self.device = torch.device(settings.device)
        (results / GROUPS).mkdir(parents=True, exist_ok=True)
        (results / DECISIONS).mkdir(exist_ok=True)
        self._control_listener = Listener(str(socket_directory / "control.sock"), family="AF_UNIX")
        self._hosts = [_Host(slot, HostListener(socket_directory / f"host-{slot:02d}.sock")) for slot in range(settings.hosts)]
        self._blocks: list[_Running | None] = [None] * (settings.hosts // settings.group_size)
        self._selector = selectors.DefaultSelector()
        self._master: Connection | None = None
        self._hello = None
        self._character = 0
        self._forward: SamplingForward | None = None
        self._settings: dict | None = None
        self._stopping = False
        self._started = time.monotonic()
        self._done = 0
        self._forwards = 0
        self._evaluation_steps = 0
        self._host_exits = 0

    # ---- 主循环 ----

    def run(self) -> dict:
        try:
            self._master = self._control_listener.accept()
            kind, role = self._master.recv()
            if kind != "hello" or role != "master":
                raise RuntimeError(f"控制套接字上来了不认得的一方：{kind!r} {role!r}")
            self._selector.register(self._master, selectors.EVENT_READ, ("master", None))
            for host in self._hosts:
                self._selector.register(host.listener, selectors.EVENT_READ, ("listener", host))
            if not self.pending:
                self._finish(RESULT_COMPLETED, "没有欠着的组")
            while True:
                self._turn()
        except _Finished as finished:
            return finished.args[0]
        finally:
            for host in self._hosts:
                if host.connection is not None:
                    host.connection.close()
                host.listener.close()
            self._control_listener.close()

    def _turn(self) -> None:
        events = self._selector.select(1.0)
        # 主控的消息先读完：一台宿主连上来之前，主控说它是第几次启动的那条消息已经在路上了。
        for key, _ in sorted(events, key=lambda event: event[0].data[0] != "master"):
            kind, host = key.data
            if kind == "master":
                while self._master.poll():
                    self._on_master()
            elif kind == "listener":
                self._on_connect(host)
            elif host.connection is not None:
                self._on_host(host)
        if self._stopping:
            self._finish(RESULT_STOPPED, None)
        self._advance()

    def _advance(self) -> None:
        """齐步走：一组里还在打的局都等到了下一帧，就这一组走一次前向；全组打完写下结果；空出来的一块宿主开下一组。"""
        for block, running in enumerate(self._blocks):
            if running is None:
                continue
            active = [member for member in running.members if member.result is None]
            if not active:
                self._complete(running)
                self._blocks[block] = None
            elif all(member.request is not None for member in active):
                self._step(running)
        for block, running in enumerate(self._blocks):
            if running is None and self.pending and self._forward is not None:
                self._open(block)
        if not self.pending and all(running is None for running in self._blocks):
            if self.summarizes:
                write_json(self.results / SUMMARY, summarize(self.results, self.run_kind, self.steps, self.settings.group_size))
            self._finish(RESULT_COMPLETED, None)

    # ---- 主控 ----

    def _on_master(self) -> None:
        try:
            message = self._master.recv()
        except (EOFError, OSError):
            self._finish(RESULT_ERROR, "主控的连接断了")
        kind = message[0]
        if kind == "launching":
            _, slot, launch = message
            self._hosts[slot].launch = launch
        elif kind == "exited":
            _, slot, launch, returncode = message
            host = self._hosts[slot]
            if launch != host.launch:
                return
            self._host_exits += 1
            if returncode == EXIT_FRAME_CAPACITY:
                self._finish(RESULT_CAPACITY, f"位置 {slot} 的宿主以退出码 {returncode} 结束：格式容量不足")
            self._lose(host, f"进程以 {returncode} 退出")
            if not self._stopping:
                self._master.send(("settled", slot, launch))
        elif kind == "stop":
            self._stopping = True
        else:
            self._finish(RESULT_ERROR, f"主控发来不认得的消息 {kind!r}")

    # ---- 宿主 ----

    def _on_connect(self, host: _Host) -> None:
        try:
            connection = host.listener.accept(self.settings.host_timeout)
        except (ProtocolError, HostFault, OSError) as error:
            print(f"位置 {host.slot} 的宿主握手没成：{error}", flush=True)
            self._master.send(("kill", host.slot, host.launch))
            return
        if host.connection is not None:
            self._finish(RESULT_ERROR, f"位置 {host.slot} 的上一个宿主还没退出，又来了一个")
        hello = connection.hello
        if self._hello is None:
            self._prepare(hello)
        elif (hello.vocabulary_sha256, hello.content_table_sha256, hello.entity_limit, hello.candidate_limit) != (
            self._hello.vocabulary_sha256,
            self._hello.content_table_sha256,
            self._hello.entity_limit,
            self._hello.candidate_limit,
        ):
            self._finish(RESULT_ERROR, f"位置 {host.slot} 的宿主报的词表、内容表或帧的上限与第一台不同")
        connection.settimeout(self.settings.host_timeout)
        host.connection = connection
        self._selector.register(connection, selectors.EVENT_READ, ("host", host))

    def _prepare(self, hello) -> None:
        """第一台宿主握了手：核对宿主报的和环境钥匙一样、检查点的内容，核对评测的设置和这个评测点上已评完的组一样，建评测的
        前向，换上滑动平均权重。"""
        self._hello = hello
        if self.expected_host is not None and (mismatch := host_mismatch(self.expected_host, hello)) is not None:
            self._finish(RESULT_REFUSED, f"宿主报的和环境钥匙对不上：{mismatch}")
        static = build_static_inputs(hello.vocabulary, hello.content_table)
        try:
            check_content(self._content, static.vocabulary_sha256, static.columns_sha256)
        except CheckpointRefused as error:
            self._finish(RESULT_REFUSED, str(error))
        settings = self.settings
        self._settings = {
            "group_size": settings.group_size,
            "step_limit": settings.step_limit,
            "entity_limit": hello.entity_limit,
            "candidate_limit": hello.candidate_limit,
            "character": settings.character,
            "fp16": settings.fp16,
            "device": self.device.type,
            "action_choice": ACTION_CHOICE,
        }
        for path in sorted((self.results / GROUPS).glob("*.json")):
            earlier = json.loads(path.read_text(encoding="utf-8"))["settings"]
            if earlier != self._settings:
                changed = "；".join(f"{key} 从 {earlier.get(key)!r} 变成 {value!r}" for key, value in self._settings.items() if earlier.get(key) != value)
                if earlier.get("action_choice") != ACTION_CHOICE:
                    changed += "（已评的组是用别的办法选动作评的：要用现在的办法重取读数，用 evaluate --again）"
                self._finish(RESULT_REFUSED, f"评测的设置和这个评测点上已评完的组不一样：{changed}")
            break
        if is_formal(self.run_kind):
            # 正式训练的评测点用这一遍定下的每组局数、单局步数上限和帧的上限评，和它的检查点里记下的一样。
            changed = "；".join(
                f"{key} 从 {self._fixing_list.get(key)!r} 变成 {self._settings[key]!r}"
                for key in ("group_size", "step_limit", "entity_limit", "candidate_limit")
                if self._fixing_list.get(key) != self._settings[key]
            )
            if changed:
                self._finish(RESULT_REFUSED, f"正式训练的评测检查点只照它记下的定数清单评：{changed}")
        self._character = hello.vocabulary_names().index(f"model:{settings.character}")
        network = PolicyNetwork(self.network_size, static)
        # 评测的前向：不编译，每次都补到保底档，批量固定为每组局数。评滑动平均权重，静态表示的表随之重算。
        self._forward = SamplingForward(
            network,
            entity_limit=hello.entity_limit,
            candidate_limit=hello.candidate_limit,
            common_length=None,
            compiled=False,
            fp16=settings.fp16,
        ).to(self.device)
        self._forward.load_weights(self._averaged)
        self._averaged = None

    def _open(self, block: int) -> None:
        """这一块宿主都连着、手上都没有局时，开下一组：组里第 j 局交给这一块的第 j 台宿主。"""
        size = self.settings.group_size
        hosts = self._hosts[block * size : (block + 1) * size]
        if any(host.connection is None or host.member is not None for host in hosts):
            return
        group = self.pending.pop(0)
        seeds = self.pools[group.pool]
        members = [_Member(index, seeds[index], group.ascension, run_id(group.pool, group.ascension, index)) for index in group.seed_indexes]
        # 这一组上次评到一半停下过：上一次留下的对局记录、状态摘要和决策细节不属于这一次的结果，先删掉。
        for member in members:
            for directory, suffix in ((RECORDS, "record"), (STATES, "states"), (DECISIONS, "decisions")):
                (self.results / directory / f"{run_name(member.run_id)}.{suffix}").unlink(missing_ok=True)
        self._blocks[block] = _Running(group, block, members, time.monotonic(), time.time())
        for host, member in zip(hosts, members):
            host.member = member
            member.host = host
            self._send(
                host,
                lambda: host.connection.start_run(member.seed, group.ascension, self._character, self.settings.step_limit, member.run_id),
            )

    def _send(self, host: _Host, send) -> None:
        try:
            send()
        except OSError as error:
            self._lose(host, f"发不出去：{error}")

    def _on_host(self, host: _Host) -> None:
        member = host.member
        try:
            kind, payload = host.connection.receive_raw()
            if member is None:
                raise ProtocolError(f"没有开局却收到了 {kind!r}")
            if kind == MessageType.STEP:
                member.request = payload
                member.last_globals = frame_header(payload)[0]
            elif kind == MessageType.OUTCOME:
                outcome = parse_outcome(payload)
                if outcome.run_id != member.run_id:
                    raise ProtocolError(f"结局是局 {outcome.run_id} 的，这台宿主在打局 {member.run_id}")
                member.result = summary_fields(member.seed, member.ascension, member.run_id, outcome)
                self._evaluation_steps += outcome.steps
                host.member = None
                member.host = None
            else:
                raise ProtocolError(f"评测局当中收到了 {kind!r}")
        except HostFault as error:
            if error.code == FAULT_FRAME_CAPACITY:
                self._finish(RESULT_CAPACITY, f"位置 {host.slot} 的宿主：{error}")
            self._lose(host, str(error))
        except (ProtocolError, TimeoutError, OSError) as error:
            self._lose(host, str(error))

    def _lose(self, host: _Host, why: str) -> None:
        """这台宿主的连接坏了：它手上那一局计为宿主崩溃（输），让主控确保它退出，退出之后照常重启这个位置。"""
        if host.connection is None:
            return
        print(f"位置 {host.slot} 第 {host.launch} 次启动的宿主断了：{why}", flush=True)
        self._selector.unregister(host.connection)
        host.connection.close()
        host.connection = None
        member = host.member
        host.member = None
        if member is not None and member.result is None:
            member.result = self._crashed(member)
            member.host = None
            member.request = None
        self._master.send(("kill", host.slot, host.launch))

    def _crashed(self, member: _Member) -> dict:
        """宿主崩溃的局：计为输。进第二幕、进第三幕和到达层数取它最后一帧上的，打到最终 Boss 计为没有；完成的步数记到
        最后一帧为止。"""
        last = member.last_globals
        act = last[GLOBAL_ACT] if last else 0
        steps = last[GLOBAL_STEP] if last else 0
        self._evaluation_steps += steps
        return {
            "run_id": member.run_id,
            "seed": member.seed,
            "ascension": member.ascension,
            "end_reason": END_HOST_CRASH,
            "steps": steps,
            "client_decisions": len(member.actions),
            "act_index": act,
            "total_floor": last[GLOBAL_TOTAL_FLOOR] if last else 0,
            "entered_second_act": act >= 1,
            "entered_third_act": act >= 2,
            "reached_final_boss": False,
        }

    # ---- 前向和结果 ----

    def _step(self, running: _Running) -> None:
        """一组走一次前向：行数固定是每组局数，第 j 行是组里第 j 局，打完了的局补全零的帧。每一局按网络给的概率抽一个
        候选动作，用这一局自己的随机数（_Member.generator）：分数逐位相同时抽到的也相同，和同组还有谁、每组几局都无关。"""
        hello = self._hello
        blank = bytes(hello.step_bytes)
        payloads = [member.request if member.result is None else blank for member in running.members]
        batch = raw_batch(
            payloads,
            hello.entity_limit,
            hello.candidate_limit,
            entity_length=hello.entity_limit,
            candidate_length=hello.candidate_limit,
            rows=self.settings.group_size,
        ).to(self.device)
        outputs = self._forward(batch)
        scores, values, dangling = outputs.scores.cpu(), outputs.values.cpu(), outputs.dangling
        probabilities = torch.softmax(scores, dim=1)
        running.forwards += 1
        running.attention_count_max = max(running.attention_count_max, outputs.attention_count_max)
        self._forwards += 1
        for row, member in enumerate(running.members):
            if member.result is not None:
                continue
            host = member.host
            if dangling[row]:
                self._lose(host, "帧里有效候选动作的指针指到补齐位或小于 -1")
                continue
            step = member.last_globals[GLOBAL_STEP]
            action = int(torch.multinomial(probabilities[row], 1, generator=member.generator))
            member.steps.append(step)
            member.actions.append(action)
            member.values.append(values[row])
            member.scores.append(scores[row])
            member.probabilities.append(probabilities[row])
            member.request = None
            self._send(host, lambda: host.connection.act(step, action))

    def _complete(self, running: _Running) -> None:
        """一组打完了：每一局的决策细节各写一个文件；过了准入的评测在开发池的第一组上另存一份每步的分数，给下一个评测点
        的复评比；最后整份写下这一组的结果。组的结果在，这一组就算评完了。"""
        group = running.group
        runs = []
        for member in running.members:
            if member.actions:
                buffer = io.BytesIO()
                torch.save(
                    {
                        "run_id": member.run_id,
                        "seed": member.seed,
                        "ascension": group.ascension,
                        "steps": torch.tensor(member.steps, dtype=torch.int64),
                        "actions": torch.tensor(member.actions, dtype=torch.int64),
                        "values": torch.stack(member.values),
                        "scores": torch.stack(member.scores),
                        "probabilities": torch.stack(member.probabilities),
                    },
                    buffer,
                )
                write_atomically(self.results / DECISIONS / f"{run_name(member.run_id)}.decisions", buffer.getbuffer())
            runs.append({**member.result, "pool": group.pool, "seed_index": member.seed_index})
        result = {
            "checkpoint": self.checkpoint.name,
            "run_kind": self.run_kind,
            "simulation_steps": self.steps,
            "pool": group.pool,
            "ascension": group.ascension,
            "group": group.index,
            "settings": self._settings,
            "session": self.session,
            "started_at": running.started_at,
            "seconds": time.monotonic() - running.started,
            "forwards": running.forwards,
            "attention_count_max": running.attention_count_max,
            "evaluation_steps": sum(run["steps"] for run in runs),
            "runs": runs,
        }
        if self.admitted_by is not None:
            result[ADMITTED_BY] = self.admitted_by
            if group.pool == DEVELOPMENT and group.index == 0:
                self._keep_first_group(running)
        write_json(group_path(self.results, group), result)
        self._done += 1

    def _keep_first_group(self, running: _Running) -> None:
        stored = {
            member.run_id: None
            if not member.actions
            else {
                "steps": torch.tensor(member.steps, dtype=torch.int64),
                "actions": torch.tensor(member.actions, dtype=torch.int64),
                "scores": torch.stack(member.scores),
            }
            for member in running.members
        }
        buffer = io.BytesIO()
        torch.save(stored, buffer)
        (self.results / FIRST_GROUP).mkdir(exist_ok=True)
        write_atomically(self.results / FIRST_GROUP / f"{running.group.name}.pt", buffer.getbuffer())

    def _finish(self, result: str, detail: str | None) -> None:
        if detail:
            print(f"评测模式收场（{result}）：{detail}", flush=True)
        status = {
            "result": result,
            "detail": detail,
            "checkpoint": self.checkpoint.name,
            "run_kind": self.run_kind,
            "simulation_steps": self.steps,
            "groups_owed_at_start": self.owed_at_start,
            "groups_done": self._done,
            "groups_left": len(self.pending) + sum(running is not None for running in self._blocks),
            "forwards": self._forwards,
            "evaluation_steps": self._evaluation_steps,
            "seconds": time.monotonic() - self._started,
            "host_exits": self._host_exits,
            "settings": self._settings,
            "host": None if self._hello is None else host_identity(self._hello),
        }
        report_finished(self._master, status)
        raise _Finished(status)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评测端进程，由主控起")
    parser.add_argument("--config", required=True, help="主控写的设置文件")
    arguments = parser.parse_args(argv)
    config = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    evaluator = Evaluator(
        EvaluationSettings(**config["settings"]),
        Path(config["checkpoint"]),
        Path(config["results"]),
        Path(config["socket_directory"]),
        config["session"],
        groups=None if config["groups"] is None else [Group(*group) for group in config["groups"]],
        admitted_by=config["admitted_by"],
        expected_host=config["expected_host"],
    )
    status = evaluator.run()
    return 0 if status["result"] in (RESULT_COMPLETED, RESULT_STOPPED) else 1


if __name__ == "__main__":
    sys.exit(main())
