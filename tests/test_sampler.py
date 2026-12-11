"""采样端一条消息一条消息地走：测试自己当主控、学习端和各台宿主，采样端是进程里的一个线程，网络在 CPU 上。

看的是别处看不到的边界：交给学习端的批里到底是哪些行，两个批位都满时宿主收不收得到东西，哪些情形让训练段收场。
帧是假宿主（tests/fake_host.py）编的小帧；进程、计步合计和真宿主上的验收在别的测试里。
"""

import copy
import json
import math
import shutil
import socket
import statistics
import struct
import tempfile
import threading
import time
from dataclasses import dataclass
from multiprocessing.connection import Client, Connection
from pathlib import Path

import pytest
import torch

import fake_host
import neowmind.sampler as sampler_module
from neowmind.batch_slots import BatchSlot
from neowmind.candidate import CandidateSettings
from neowmind.checkpoint import list_checkpoints, read_checkpoint, write_checkpoint
from neowmind.host_protocol import EndReason
from neowmind.learner import LearnerSettings
from neowmind.learner_process import save_checkpoint, weights_message
from neowmind.network_inputs import build_static_inputs
from neowmind.policy_network import PolicyNetwork
from neowmind.sampler import CheckpointPlan, Sampler, SamplerSettings, launch_id, ledger_name
from neowmind.step_account import LedgerState, write_ledger
from neowmind.training_seeds import training_seed
from test_learner import learner_for

WAIT = 20.0  # 等一条该来的消息最多等这么久
SILENCE = 0.5  # 这么久没有东西来，算采样端没有发
SHIFT = 1000.0  # 换上的权重把价值头的输出整体抬这么多，好认出一行是哪份权重抽的


@dataclass(frozen=True)
class Row:
    host: int
    values: tuple[float, ...]
    end: EndReason | None
    preference: int = 0  # 这一行带的整局偏好在这一批偏好表里的编号


class Host:
    """一台照协议说话的宿主，一步一步由测试推。和真宿主一样，一启动就建计步账本，然后才握手。"""

    def __init__(self, bench: "Bench", slot: int, launch: int = 1) -> None:
        self.slot = slot
        self.launch = launch
        self.ledger = bench.directory / "ledgers" / ledger_name(slot, launch)
        write_ledger(self.ledger, LedgerState(False, 0, 0, 0, 0, 0, 0, 0, 0))
        bench.master.send(("launching", slot, launch))
        self.channel = fake_host.Channel(str(bench.sockets / f"host-{slot:02d}.sock"))
        self.channel.sock.settimeout(WAIT)
        self.channel.send(fake_host.HELLO, fake_host.hello())
        self.run_id = -1
        self.seed = ""
        self.ascension = 0
        self.step = 0  # 这一局已经完成的模拟步数

    def started(self) -> int:
        """等开局消息，返回它带来的额度。"""
        kind, payload = self.channel.receive()
        assert kind == fake_host.START_RUN
        seed, self.ascension, _character, _limit, self.run_id, grant, _segment, _launch = struct.unpack("<16s3i4xQi4xQQ", payload)
        self.seed = seed.rstrip(b"\0").decode()
        self.step = 0
        return grant

    def ask(self) -> None:
        """发一帧：这一局走到了第 step 步，等采样端选动作。"""
        self.channel.send(fake_host.STEP, fake_host.frame(self.step, 0, self.ascension, True, []))

    def answered(self) -> None:
        """等采样端回动作，然后把这一步算作走完。"""
        kind, payload = self.channel.receive()
        _candidate, step, _grant = struct.unpack_from("<3i", payload)
        assert (kind, step) == (fake_host.ACTION, self.step)
        self.step += 1

    def decide(self) -> None:
        self.ask()
        self.answered()

    def end(self, reason: int = fake_host.DEATH) -> None:
        """这一局结束了。"""
        self.channel.send(fake_host.OUTCOME, fake_host.outcome(self.run_id, reason, self.step, self.step, [], b"record"))

    def granted(self) -> int:
        """等额度消息，返回追加的额度。"""
        kind, payload = self.channel.receive()
        assert kind == fake_host.QUOTA
        return struct.unpack_from("<i", payload)[0]

    def silent(self) -> bool:
        """采样端这一阵没有给它发任何东西。"""
        self.channel.sock.settimeout(SILENCE)
        try:
            self.channel.sock.recv(1, socket.MSG_PEEK)
        except TimeoutError:
            return True
        finally:
            self.channel.sock.settimeout(WAIT)
        return False

    def book(self, completed: int, granted: int) -> None:
        """它的计步账本：这一局完成了 completed 步，没有在途的动作。"""
        write_ledger(self.ledger, LedgerState(False, 1, launch_id(self.slot, self.launch), self.run_id, completed, completed, granted, completed, completed))


class Bench:
    def __init__(
        self,
        directory: Path,
        *,
        hosts: int,
        batch: int,
        target: int = 10**6,
        gather_wait: float = 0.05,
        start: Path | None = None,
        candidate: CandidateSettings = CandidateSettings(),
        **settings,
    ) -> None:
        self.directory = directory
        (directory / "ledgers").mkdir(parents=True)
        (directory / "checkpoints").mkdir()
        # Unix 域套接字的路径有长度上限：不放在测试的临时目录下。
        self.sockets = Path(tempfile.mkdtemp(prefix="nm-"))
        sampler_settings = SamplerSettings(
            stream="bench",
            segment=1,
            target_steps=target,
            hosts=hosts,
            gather_wait=gather_wait,
            network_size="128x4",
            common_length=10,
            device="cpu",
            compiled=False,
            fp16=False,
            host_timeout=1.0,
            **settings,
        )
        plan = CheckpointPlan(directory / "checkpoints", start)
        self.sampler = Sampler(sampler_settings, LearnerSettings(batch_decisions=batch), directory, self.sockets, plan, candidate=candidate)
        self.status: dict | None = None
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        control = str(self.sockets / "control.sock")
        self.master = Client(control, family="AF_UNIX")
        self.master.send(("hello", "master"))
        self.learner = Client(control, family="AF_UNIX")
        self.learner.send(("hello", "learner"))
        self.hosts: list[Host] = []
        self.slots: list[BatchSlot] = []
        self.network: PolicyNetwork | None = None
        self.stop_request: dict | None = None  # 停下时采样端让学习端写的那一份

    def _run(self) -> None:
        try:
            self.status = self.sampler.run()
        except BaseException as error:  # 留给 close 报出来
            self.error = error

    def open(self, count: int, scale: float | None = None) -> list[Host]:
        """count 台宿主连上来，学习端发初始权重（随带折算量 scale），各台开局。"""
        self.hosts = [Host(self, slot) for slot in range(count)]
        kind, start = self.receive(self.learner)
        assert kind == "init"
        rows = start["learner_settings"]["batch_decisions"]
        self.slots = [BatchSlot.attach(name, rows, start["hosts"], start["step_bytes"]) for name in start["slots"]]
        torch.manual_seed(0)
        self.network = PolicyNetwork(start["network_size"], build_static_inputs(start["vocabulary"], start["content_table"]))
        self.learner.send(("weights", {"version": 0, "preference_scale": scale}))
        self.learner.send_bytes(weights_message(self.network))
        for host in self.hosts:
            host.started()
        return self.hosts

    def shifted_network(self) -> PolicyNetwork:
        """和初始权重只差价值头输出的偏置。"""
        network = copy.deepcopy(self.network)
        with torch.no_grad():
            network.value_out.bias += SHIFT
        return network

    def receive(self, connection: Connection):
        assert connection.poll(WAIT), "等不到消息"
        return connection.recv()

    def verdict(self) -> tuple:
        """主控收到的下一条消息，请它杀进程的那种不算。"""
        while (message := self.receive(self.master))[0] == "kill":
            pass
        return message

    def handed_over(self) -> dict:
        """学习端收到了一批。"""
        kind, batch = self.receive(self.learner)
        assert kind == "learn"
        return batch

    def rows(self, batch: dict) -> list[Row]:
        """这一批的各行，按写入的先后。"""
        slot = self.slots[batch["slot"]]
        owners = [slot.host_of(row) for row in range(batch["rows"])]
        segments = dict(zip(sorted(set(owners)), slot.segments(batch["rows"])))
        taken = dict.fromkeys(segments, 0)
        rows = []
        for owner in owners:
            decision = segments[owner].decisions[taken[owner]]
            taken[owner] += 1
            rows.append(Row(owner, decision.values, decision.end.reason if decision.end else None, decision.preference))
        return rows

    def learned(self, batch: dict, network: PolicyNetwork | None = None, scale: float | None = None) -> None:
        """学习端学完了这一批，发回权重和这一批算出的折算量；等采样端收到。"""
        log = self.directory / "batches.jsonl"
        before = len(log.read_text().splitlines())
        learned = {"batch": batch["batch"], "preference_scale": scale}
        report = {"slot": batch["slot"], "batch": batch["batch"], "version": batch["batch"] + 1, "report": learned, "seconds": 0.0}
        self.learner.send(("learned", report))
        self.learner.send_bytes(weights_message(network or self.network))
        deadline = time.monotonic() + WAIT
        while len(log.read_text().splitlines()) == before:
            assert time.monotonic() < deadline, "采样端没有收下学完的消息"
            time.sleep(0.01)

    def caught_up(self) -> None:
        """等采样端把已经到了的消息处理完。"""
        time.sleep(SILENCE)

    def exited(self, host: Host, returncode: int = -9) -> None:
        """主控认定这台宿主的进程退出了。"""
        host.channel.sock.close()
        self.master.send(("exited", host.slot, host.launch, returncode))

    def stop(self) -> dict:
        """主控让采样端停下；学习端学完交来的批，各台宿主被请走时照办。返回采样端收场时记的量。"""
        self.master.send(("stop",))
        deadline = time.monotonic() + WAIT
        while time.monotonic() < deadline:
            if self.learner.poll(0.01):
                kind, message = self.learner.recv()
                if kind == "learn":
                    self.learned(message)
                elif kind == "stop":
                    self.stop_request = message
                    self.learner.send(("stopped", {"checkpoint": message["checkpoint"]["name"]}))
            if self.master.poll(0.01):
                message = self.master.recv()
                if message[0] == "kill":
                    self.exited(self.hosts[message[1]])
                elif message[0] == "finished":
                    return message[1]
        raise AssertionError("采样端没有收场")

    def close(self) -> None:
        if self.thread is None:
            return
        # 主控和学习端的连接一断采样端就收场；宿主的连接等它收场之后再关，免得它这时还在给宿主发东西。
        for connection in (self.master, self.learner):
            connection.close()
        self.thread.join(WAIT)
        for host in self.hosts:
            host.channel.sock.close()
        for slot in self.slots:
            slot.close()
        shutil.rmtree(self.sockets, ignore_errors=True)
        alive = self.thread.is_alive()
        self.thread = None
        assert not alive, "采样端没有退出"
        if self.error is not None:
            raise self.error


@pytest.fixture
def bench(tmp_path):
    benches: list[Bench] = []

    def make(**options) -> Bench:
        benches.append(Bench(tmp_path / f"segment-{len(benches)}", **options))
        return benches[-1]

    yield make
    for made in benches:
        made.close()


def test_no_host_is_answered_while_both_batch_slots_are_full(bench):
    table = bench(hosts=2, batch=2)
    first, _ = table.open(2)
    for _ in range(3):
        first.decide()
    learning = table.handed_over()
    first.decide()

    # 这一帧让第二个批位也满了，学习端还在学上一批。
    first.ask()
    assert first.silent()

    table.learned(learning)
    first.answered()


def test_no_run_starts_and_no_quota_is_granted_while_both_batch_slots_are_full(bench):
    # 目标正好是三台宿主开局时各拿的 16 步：之后没有可发的额度，直到有宿主把没用的还回来。
    table = bench(hosts=3, batch=2, target=48)
    first, waiting, idle = table.open(3)
    waiting.step = 16
    waiting.channel.send(fake_host.RECEIPT, fake_host.receipt(1, launch_id(waiting.slot, 1), waiting.run_id, 16))
    for _ in range(3):
        first.decide()
    learning = table.handed_over()
    first.decide()

    # 这一局的结局让第二个批位也满了。
    first.end()
    assert first.silent()
    # 一台宿主退出，还回 16 步额度：等额度的那一台这时也不该拿到。
    table.exited(idle)
    assert table.verdict() == ("settled", idle.slot, 1)
    assert waiting.silent()

    table.learned(learning)
    # first 上一局还剩 12 步额度，开局时补到 16；还回来的其余 12 步给了等额度的那一台。
    assert first.started() == 4
    assert waiting.granted() == 12


def test_a_crashed_run_leaves_the_full_batch_that_was_still_waiting_for_the_learner(bench):
    table = bench(hosts=2, batch=2)
    first, crashing = table.open(2)
    for _ in range(3):
        first.decide()
    learning = table.handed_over()
    crashing.decide()
    crashing.decide()
    # 第二个批位满了：里面一行是 crashing 的，一行是 first 的。学习端还在学上一批，这一批还没交。
    first.ask()
    table.caught_up()

    table.exited(crashing)
    assert table.verdict() == ("settled", crashing.slot, 1)
    # 少了一行，批位不满了：first 接着走，再填满它。
    first.answered()
    first.ask()
    table.learned(learning)

    assert [row.host for row in table.rows(table.handed_over())] == [first.slot, first.slot]


def test_a_run_whose_connection_broke_is_dropped_before_its_batch_is_handed_over(bench):
    table = bench(hosts=2, batch=2)
    first, broken = table.open(2)
    broken.decide()
    broken.decide()
    broken.channel.sock.close()
    assert table.receive(table.master) == ("kill", broken.slot, 1)

    # 主控还没认定那个进程退出，批位就又进了行。
    for _ in range(3):
        first.decide()

    assert [row.host for row in table.rows(table.handed_over())] == [first.slot, first.slot]


def test_only_the_pending_decision_of_a_host_is_carried_across_a_change_of_weights(bench):
    table = bench(hosts=2, batch=2, gather_wait=0.3)
    first, second = table.open(2)
    first.decide()
    first.decide()
    second.decide()
    first.decide()
    table.learned(table.handed_over(), table.shifted_network())
    second.decide()

    # 两台的帧进同一次前向（还是旧权重）。first 的结果填满了批位，采样端在这里换上新权重；second 的结果还没处理。
    first.ask()
    second.ask()
    first.answered()
    second.answered()
    table.learned(table.handed_over(), table.shifted_network())
    second.decide()

    # second 在新的一批里有两行：换权重时待定的那一行是旧权重抽的，之后的那一行要是新权重抽的。
    rows = table.rows(table.handed_over())
    assert [row.host for row in rows] == [second.slot, second.slot]
    assert [row.values[0] > SHIFT / 2 for row in rows] == [False, True]


def test_the_last_decision_of_a_run_that_hit_the_step_limit_is_handed_over_with_its_end(bench):
    table = bench(hosts=2, batch=2)
    first, _ = table.open(2)
    first.decide()
    first.decide()

    first.end(fake_host.STEP_LIMIT)

    rows = table.rows(table.handed_over())
    assert [(row.host, row.end) for row in rows] == [(first.slot, None), (first.slot, EndReason.STEP_LIMIT)]


@pytest.mark.parametrize("after_stop", [False, True])
@pytest.mark.parametrize("report_arrives_first", [True, False])
def test_a_host_that_cannot_fit_a_frame_ends_the_segment(bench, report_arrives_first, after_stop):
    table = bench(hosts=2, batch=2)
    first, _ = table.open(2)
    first.decide()
    if after_stop:
        # 停下的命令到的时候，first 还在走它的最后一步。
        table.master.send(("stop",))

    if report_arrives_first:
        first.channel.send(fake_host.FAULT, struct.pack("<i252s", 1, "基本记录放不下".encode()))
    else:
        table.exited(first, returncode=8)

    verdict = table.verdict()
    assert verdict[0] == "finished" and verdict[1]["result"] == "format_capacity"
    assert table.receive(table.learner) == ("abort", None)


def test_a_batch_that_waited_for_the_learner_is_handed_over_with_the_step_count_of_that_moment(bench):
    table = bench(hosts=2, batch=2)
    first, other = table.open(2)
    for _ in range(3):
        first.decide()
    learning = table.handed_over()
    first.decide()
    first.ask()
    table.caught_up()
    assert learning["simulation_steps"] == 2
    # 第二批满的时候累计 4 步。它等学习端的时候，另一台宿主退出，账本里有 5 步完成了还没结算。
    other.book(completed=5, granted=16)
    table.exited(other)
    assert table.verdict() == ("settled", other.slot, 1)

    table.learned(learning)

    assert table.handed_over()["simulation_steps"] == 9


def test_a_receipt_for_another_launch_is_not_settled(bench):
    table = bench(hosts=2, batch=2)
    first, second = table.open(2)

    first.channel.send(fake_host.RECEIPT, fake_host.receipt(1, launch_id(second.slot, 1), second.run_id, 3))

    assert table.stop()["simulation_steps"] == 0


def test_a_launch_whose_ledger_is_gone_ends_the_segment(bench):
    table = bench(hosts=2, batch=2)
    first, _ = table.open(2)
    first.decide()
    first.ledger.unlink()

    table.exited(first)

    verdict = table.verdict()
    assert verdict[0] == "finished" and verdict[1]["result"] == "error" and "账本" in verdict[1]["detail"]


@pytest.mark.parametrize("after_stop", [False, True])
def test_a_host_killed_with_a_step_in_flight_leaves_its_crash_and_confirmed_steps_in_the_record(bench, after_stop):
    table = bench(hosts=2, batch=2)
    first, _ = table.open(2)
    first.decide()
    first.decide()
    # 采样端从帧里只结算到第 1 步。账本里记下完成的有 3 步，第 4 步登记了在途。
    write_ledger(first.ledger, LedgerState(True, 1, launch_id(first.slot, 1), first.run_id, 3, 4, 17, 4, 3))
    if after_stop:
        table.master.send(("stop",))

    table.exited(first)

    verdict = table.verdict()
    assert verdict[0] == "finished"
    record = verdict[1]
    assert (record["result"], record["host_crashes"], record["simulation_steps"]) == ("ambiguous_step", 1, 3)
    # 发出去的 33 步额度里只结算了确认完成的 3 步：在途的那一步没算，也没收回。
    assert record["outstanding_quota"] == 30
    assert table.receive(table.learner) == ("abort", None)


@pytest.mark.parametrize("run_had_ended", [True, False])
def test_a_host_lost_while_stopping_takes_only_an_unfinished_run_out_of_the_waiting_batch(bench, run_had_ended):
    table = bench(hosts=2, batch=2)
    first, other = table.open(2)
    for _ in range(3):
        first.decide()
    learning = table.handed_over()
    first.decide()
    other.decide()
    # 第二个批位满了，first 和 other 各一行。学习端还在学上一批，这一批等着。
    other.ask()
    table.caught_up()
    table.master.send(("stop",))
    if run_had_ended:
        first.end()
        table.caught_up()

    table.exited(first)
    table.learned(learning)

    if run_had_ended:
        # 那一局在宿主断开之前已经结束：它的行留在等着的那一批里，这一批照常交给学习端。
        assert [row.host for row in table.rows(table.handed_over())] == [first.slot, other.slot]
    else:
        # 没打完的局的行去掉了，那一批不满，停下时丢掉：学习端接着收到的是停下。
        assert table.receive(table.learner)[0] == "stop"


# 假宿主帧里候选动作那一段的起点：全局字段 40 个，公开奖励事实 8 × 3，实体记录 ENTITY_LIMIT × 20。
CANDIDATES = 40 + 8 * 3 + fake_host.ENTITY_LIMIT * 20


@pytest.mark.parametrize(
    ("pointer", "rejected"),
    # 战斗帧有 3 条实体记录：3 是第一个补齐位，2 是最后一条实际的记录。
    [(3, True), (-2, True), (2, False), (-1, False)],
)
def test_a_frame_whose_valid_candidate_points_at_padding_or_below_minus_one_disconnects_its_host(bench, pointer, rejected):
    table = bench(hosts=2, batch=2, gather_wait=0.3)
    checked, other = table.open(2)
    payload = fake_host.frame(checked.step, 0, checked.ascension, True, [])
    ints = list(struct.unpack(f"<{len(payload) // 4}i", payload))
    # 第二个候选动作（有效）的第一个指针；第三个候选动作位是补齐的，上面的指针不查。
    ints[CANDIDATES + 8 + 1] = pointer
    ints[CANDIDATES + 2 * 8 + 1] = -5
    checked.channel.send(fake_host.STEP, struct.pack(f"<{len(ints)}i", *ints))
    other.ask()

    # 两帧在同一次前向里：另一台照常得到动作。
    other.answered()
    if rejected:
        # 没有动作，不成行：连接被关掉，请主控杀进程，退出之后照崩溃结清。
        assert checked.channel.receive() is None
        assert table.receive(table.master) == ("kill", checked.slot, 1)
        table.exited(checked)
        assert table.verdict() == ("settled", checked.slot, 1)
    else:
        checked.answered()

    record = table.stop()
    assert (record["forwards"], record["requests_per_forward"]) == (1, 2.0)
    assert (record["host_crashes"], record["runs_discarded_by_crash"]) == (int(rejected), int(rejected))


# ---------------------------------------------------------------------------
# 前向的读数和攒批截止
# ---------------------------------------------------------------------------


def long_combat_frame(step: int, ascension: int) -> bytes:
    """战斗帧多两张手牌：过注意力 1 个全局槽 + 5 个池化槽 + 5 条记录 = 11 条，超过台架的常用档 10，不到保底档 14。"""
    payload = fake_host.frame(step, 0, ascension, True, [])
    ints = list(struct.unpack(f"<{len(payload) // 4}i", payload))
    entities = 40 + 8 * 3  # 实体记录那一段的起点：全局字段 40 个，公开奖励事实 8 × 3
    hand_card = [fake_host.HAND_CARD, fake_host.ALPHA, 1, -1, 0, 2] + [0] * 14
    for index in (3, 4):
        ints[entities + index * 20 : entities + (index + 1) * 20] = hand_card
    ints[21] = ints[23] = 5
    return struct.pack(f"<{len(ints)}i", *ints)


def test_batch_records_and_the_finishing_status_carry_the_longest_attention_count_of_their_forwards(bench):
    table = bench(hosts=1, batch=2)
    (host,) = table.open(1)

    def decide(payload: bytes) -> None:
        host.channel.send(fake_host.STEP, payload)
        host.answered()

    # 第一批三次前向：先是 11 条（走保底档），再是两次 9 条的普通战斗帧；第二批两次战斗外 7 条。
    decide(long_combat_frame(host.step, host.ascension))
    for _ in range(2):
        decide(fake_host.frame(host.step, 0, host.ascension, True, []))
    table.learned(table.handed_over())
    for _ in range(2):
        decide(fake_host.frame(host.step, 0, host.ascension, False, []))
    table.learned(table.handed_over())
    record = table.stop()

    batches = [json.loads(line) for line in (table.directory / "batches.jsonl").read_text().splitlines()]
    # 批记录取这一批各次前向里最大的，不是最后一次的；保底次数照实数。
    assert [(batch["attention_count_max"], batch["fallback_forwards"]) for batch in batches] == [(11, 1), (7, 0)]
    # 收场时交给主控、写进训练段记录的读数取各批里最大的，不是最后一批的。
    assert (record["attention_count_max"], record["fallback_forwards"]) == (11, 1)


def recorded(sampler: Sampler) -> tuple[list, list]:
    """记下采样端读到每台宿主消息的时刻，和每次前向开始的时刻、那时的攒批截止和带的是哪几台。只包一层记录，不改行为。"""
    arrivals: list[tuple[float, int]] = []
    forwards: list[tuple[float, float | None, tuple[int, ...]]] = []
    on_host, run_forward = sampler._on_host, sampler._run_forward

    def recorded_on_host(host) -> None:
        arrivals.append((time.monotonic(), host.slot))
        on_host(host)

    def recorded_run_forward(ready) -> None:
        forwards.append((time.monotonic(), sampler._gather_deadline, tuple(host.slot for host in ready)))
        run_forward(ready)

    sampler._on_host, sampler._run_forward = recorded_on_host, recorded_run_forward
    return arrivals, forwards


def microseconds(values: list[float]) -> str:
    if not values:
        return "n=0"
    return f"n={len(values)} 中位 {statistics.median(values) * 1e6:.0f} µs，最小 {min(values) * 1e6:.0f}，最大 {max(values) * 1e6:.0f}"


SAMPLES = 30  # 每档至少这么多个落在区间内的样本
GAP = (300e-6, 450e-6)  # 次帧在首帧被读到之后这么久发出


class Pacing:
    """测量循环里发次帧之前睡多久：按上一次的实测间隔往区间中间调，一次 10 µs，不小于 0。"""

    def __init__(self, interval: tuple[float, float]) -> None:
        self.middle = sum(interval) / 2
        self.pause = self.middle - 50e-6

    def observe(self, gap: float) -> None:
        self.pause = max(0.0, self.pause + (10e-6 if gap < self.middle else -10e-6))


def test_the_measurement_pacing_recovers_from_a_run_of_oversleeps():
    pacing = Pacing(GAP)
    for _ in range(33):
        pacing.observe(GAP[1] * 3)
        assert pacing.pause >= 0
        time.sleep(pacing.pause)
    for _ in range(5):
        pacing.observe(GAP[0] / 2)
    assert pacing.pause == pytest.approx(50e-6)


@pytest.mark.parametrize(("gather_wait", "joins"), [(200e-6, False), (500e-6, True)])
def test_a_second_frame_joins_the_forward_of_the_first_only_within_the_gather_wait(bench, gather_wait, joins):
    # 三台宿主，第三台一直不发帧：每次前向都要等到攒批截止，不会因为每台都有请求提前走。
    table = bench(hosts=3, batch=1024, gather_wait=gather_wait)
    arrivals, forwards = recorded(table.sampler)
    first, second, _idle = table.open(3)

    # 只有一台发帧：前向开始比"读到这一帧 + 攒批等待"晚多少。按读到的时刻算，不按采样端自己定的截止，截止定错了也量得出。
    lateness = []
    for _ in range(SAMPLES * 2):
        read, done = len(arrivals), len(forwards)
        first.decide()
        began, _, slots = forwards[done]
        assert slots == (first.slot,)
        lateness.append(began - arrivals[read][0] - gather_wait)

    # 两台先后发帧。间隔取"采样端读到首帧"到"测试发出次帧"：采样端正在前向时要等前向完才读次帧，读到的时刻不代表它何时到的。
    # 次帧先构好，发送前后各取一次时刻；两个时刻都落在区间里的样本才计。sleep 让出 GIL，采样端线程照常醒。
    gaps, joined = [], []
    pacing = Pacing(GAP)
    for _ in range(SAMPLES * 20):
        if len(gaps) >= SAMPLES:
            break
        read, done = len(arrivals), len(forwards)
        payload = fake_host.frame(second.step, 0, second.ascension, True, [])
        first.ask()
        time.sleep(pacing.pause)
        before = time.monotonic()
        second.channel.send(fake_host.STEP, payload)
        after = time.monotonic()
        first.answered()
        second.answered()
        received = next(when for when, slot in arrivals[read:] if slot == first.slot)
        pacing.observe(before - received)
        if GAP[0] <= before - received and after - received <= GAP[1]:
            gaps.append(before - received)
            joined.append(any(set(slots) == {first.slot, second.slot} for _, _, slots in forwards[done:]))

    report = (
        f"攒批等待 {gather_wait * 1e6:.0f} µs；只有一台发帧时前向比读到它加攒批等待晚：{microseconds(lateness)}；"
        f"间隔落在 {GAP[0] * 1e6:.0f}–{GAP[1] * 1e6:.0f} µs 的有效样本（{microseconds(gaps)}）里并进首帧那一波的 {sum(joined)} 次"
    )
    print(report)
    assert len(gaps) >= SAMPLES, report
    # 两档都不在攒批等待过完之前前向（没等够）、也不拖到之后很久（被拉长到毫秒）。读到的时刻记在采样端醒来之后，比截止的起点
    # 晚几微秒，所以下限留四分之一个攒批等待的余量；不等的采样端会早整整一个攒批等待。
    assert min(lateness) > -gather_wait / 4 and statistics.median(lateness) < 250e-6, report
    if joins:
        assert sum(joined) * 5 >= len(joined) * 4, report
    else:
        assert sum(joined) * 5 <= len(joined), report


def test_a_forward_starts_as_soon_as_every_host_has_a_request(bench):
    table = bench(hosts=3, batch=1024, gather_wait=0.05)
    arrivals, forwards = recorded(table.sampler)
    hosts = table.open(3)
    delays = []
    for _ in range(SAMPLES * 2):
        read, done = len(arrivals), len(forwards)
        for host in hosts:
            host.ask()
        for host in hosts:
            host.answered()
        began, _, slots = forwards[done]
        assert sorted(slots) == [host.slot for host in hosts]
        delays.append(began - max(when for when, _ in arrivals[read:]))

    report = f"最后一台的请求读到之后到前向开始：{microseconds(delays)}"
    print(report)
    assert statistics.median(delays) < 150e-6, report


class HeldSelector:
    """包住采样端的选择器：布置好之后，采样端下一次带着攒批截止去等时先停住，测试放行了才真的等。"""

    def __init__(self, sampler: Sampler) -> None:
        self.sampler = sampler
        self.selector = sampler._selector
        self.armed = False
        self.holding = threading.Event()
        self.release = threading.Event()

    def __getattr__(self, name: str):
        return getattr(self.selector, name)

    def select(self, timeout: float | None = None):
        if self.armed and self.sampler._gather_deadline is not None:
            self.armed = False
            self.holding.set()
            assert self.release.wait(WAIT)
        return self.selector.select(timeout)


def test_a_request_read_together_with_the_expired_gather_timer_goes_into_the_next_forward(bench):
    gather_wait = 0.05
    table = bench(hosts=3, batch=1024, gather_wait=gather_wait)
    _, forwards = recorded(table.sampler)
    first, second, _idle = table.open(3)
    held = HeldSelector(table.sampler)
    table.sampler._selector = held
    held.armed = True

    first.ask()
    # 采样端读到了 first 的请求、定下截止，正要去等。等它的时候截止过去，second 的请求也到了：两样在同一次等待里一起就绪。
    assert held.holding.wait(WAIT)
    second.ask()
    time.sleep(2 * gather_wait)
    held.release.set()
    first.answered()
    second.answered()

    assert [slots for _, _, slots in forwards] == [(first.slot,), (second.slot,)]


def test_a_request_left_for_the_next_forward_waits_from_when_it_was_read_not_from_the_end_of_the_forward(bench):
    gather_wait = 0.05
    table = bench(hosts=3, batch=1024, gather_wait=gather_wait)
    _, forwards = recorded(table.sampler)
    first, second, third = table.open(3)
    held = HeldSelector(table.sampler)
    table.sampler._selector = held
    held.armed = True
    forwarding, proceed = threading.Event(), threading.Event()
    run_forward = table.sampler._run_forward

    def slow_first_forward(ready) -> None:
        if not forwarding.is_set():
            forwarding.set()
            assert proceed.wait(WAIT)
        run_forward(ready)

    table.sampler._run_forward = slow_first_forward

    # first 的截止和 second 的请求在同一次等待里就绪：second 读到了，留到下一波。
    first.ask()
    assert held.holding.wait(WAIT)
    second.ask()
    time.sleep(2 * gather_wait)
    held.release.set()
    # first 那一波的前向拖得比一个攒批等待还长：second 的等待期在这期间过去，之后 third 才发帧。
    assert forwarding.wait(WAIT)
    time.sleep(2 * gather_wait)
    third.ask()
    proceed.set()
    for host in (first, second, third):
        host.answered()

    assert [slots for _, _, slots in forwards] == [(first.slot,), (second.slot,), (third.slot,)]


# ---------------------------------------------------------------------------
# 检查点：什么时候让学习端写，写进去的是哪一刻的数，接着训时核对什么
# ---------------------------------------------------------------------------


def paused_for_a_checkpoint(table: Bench) -> tuple[Host, Host]:
    """走到学完第一批、该写检查点的那一刻：first 和 other 各有一步发了动作还没走完。"""
    first, other = table.open(2)
    for _ in range(3):
        first.decide()
    learning = table.handed_over()
    other.decide()
    table.learned(learning)
    return first, other


def write_out(request: dict, change=None) -> Path:
    """把采样端让学习端写的那份检查点写成文件。学习端自己的那几项这里的测试用不到，不放。"""
    state = dict(request["state"])
    generator = state["action_generator"]
    state["action_generator"] = {"device": generator["device"], "state": torch.frombuffer(bytearray(generator["state"]), dtype=torch.uint8)}
    identity = copy.deepcopy(request["identity"])
    if change is not None:
        change(identity)
    write_checkpoint(Path(request["directory"]), request["name"], {"state": state, "identity": identity})
    return Path(request["directory"]) / request["name"]


def first_checkpoint(table: Bench) -> dict:
    """一份周期性检查点的内容：两台宿主各走到一半时取的。取完这张台子就收掉，一个进程里只放得下一个采样端的批位。"""
    first, other = paused_for_a_checkpoint(table)
    first.ask()
    other.ask()
    kind, request = table.receive(table.learner)
    assert kind == "checkpoint"
    table.close()
    return request


def test_a_periodic_checkpoint_waits_for_steps_in_flight_and_leaves_the_runs_going(bench):
    table = bench(hosts=2, batch=2, checkpoint_interval=0.01)
    first, other = paused_for_a_checkpoint(table)

    # 两台宿主的动作都还在途：这时不取检查点。
    assert not table.learner.poll(SILENCE)
    first.ask()
    other.ask()

    kind, request = table.receive(table.learner)
    assert kind == "checkpoint"
    # 取的是在途的动作都结清的那一刻：first 完成 3 步、other 完成 1 步，各开了一局。
    state = request["state"]
    assert (state["simulation_steps"], state["training_seed_count"], state["stream"]) == (4, 2, "bench")
    assert request["identity"]["provenance"]["sequence"] == 1 and request["name"] == "checkpoint-000001-resume.pt"
    # 学习端写的时候，采样端不回动作。
    assert first.silent() and other.silent()

    table.learner.send(("checkpointed", {"name": request["name"]}))
    # 写完接着发：两台都接着打手上的那一局，没有重新开局。
    first.answered()
    other.answered()


def test_stopping_with_a_full_batch_waiting_learns_it_before_the_checkpoint_is_written(bench):
    table = bench(hosts=2, batch=2)
    first, idle = table.open(2)
    for _ in range(3):
        first.decide()
    learning = table.handed_over()
    first.decide()
    first.ask()
    table.caught_up()
    # 第二个批位满了，学习端还在学上一批。这时停下。
    table.master.send(("stop",))
    idle.ask()
    table.learned(learning)

    waiting = table.handed_over()
    assert [row.host for row in table.rows(waiting)] == [first.slot, first.slot]
    table.learned(waiting)
    kind, message = table.receive(table.learner)
    assert kind == "stop"
    # 检查点里的累计模拟步是全部结清之后的；没攒满的只有 first 待定的那一行，丢掉。
    assert message["checkpoint"]["state"]["simulation_steps"] == 4
    table.learner.send(("stopped", {"checkpoint": message["checkpoint"]["name"]}))
    record = table.verdict()[1]
    assert (record["result"], record["batches_learned"], record["discarded_decisions"]) == ("stopped", 2, 1)
    assert record["last_checkpoint"] == "checkpoint-000001-resume.pt"


def test_a_step_that_cannot_be_settled_ends_the_segment_without_a_new_checkpoint(bench):
    table = bench(hosts=2, batch=2, checkpoint_interval=0.01)
    first, other = paused_for_a_checkpoint(table)
    # 采样端在等在途的动作结清。other 的那一步登记了在途、没有记下完成，进程就退出了。
    write_ledger(other.ledger, LedgerState(True, 1, launch_id(other.slot, 1), other.run_id, 1, 2, 17, 2, 1))
    first.ask()

    table.exited(other)

    verdict = table.verdict()
    assert verdict[0] == "finished" and (verdict[1]["result"], verdict[1]["checkpoints_written"]) == ("ambiguous_step", 0)
    # 暂停结清期间中止：这一次暂停算进暂停占比。
    assert verdict[1]["checkpoint_pause_share"] > 0
    assert table.receive(table.learner) == ("abort", None)


def test_resuming_takes_the_counts_and_the_sequence_on_from_the_checkpoint(bench):
    request = first_checkpoint(bench(hosts=2, batch=2, checkpoint_interval=0.01))
    path = write_out(request)

    table = bench(hosts=2, batch=2, start=path, start_steps=4, start_seed_count=2, checkpoint_interval=0.01)
    hosts = [Host(table, slot) for slot in range(2)]
    kind, start = table.receive(table.learner)
    assert kind == "init" and start["resume"] == str(path)
    table.learner.send(("weights", {"version": 0}))
    table.learner.send_bytes(weights_message(PolicyNetwork(start["network_size"], build_static_inputs(start["vocabulary"], start["content_table"]))))
    for host in hosts:
        host.started()
    # 训练种子的计数从检查点里的数接着发；累计模拟步从检查点里的数接着算。
    assert sorted(host.run_id for host in hosts) == [2, 3]
    table.hosts = hosts
    record = table.stop()
    assert (record["simulation_steps"], record["training_seed_count"], record["last_checkpoint"]) == (4, 4, "checkpoint-000002-resume.pt")
    assert record["settings_changed"] == {}
    # 还没抽过动作：停下时交出去的按概率挑动作的随机数状态就是检查点里的那一份。
    assert table.stop_request["checkpoint"]["state"]["action_generator"] == request["state"]["action_generator"]


@pytest.mark.parametrize("key", ["vocabulary_sha256", "content_columns_sha256"])
def test_a_checkpoint_for_other_content_is_not_loaded(bench, key):
    request = first_checkpoint(bench(hosts=2, batch=2, checkpoint_interval=0.01))
    path = write_out(request, lambda identity: identity["content"].update({key: "00" * 32}))

    table = bench(hosts=2, batch=2, start=path, start_steps=4, start_seed_count=2, start_training_seconds=12.5)
    Host(table, 0)

    verdict = table.verdict()
    assert verdict[0] == "finished" and verdict[1]["result"] == "checkpoint_refused" and key in verdict[1]["detail"]
    # 还没开打就被拒：累计训练时间不多算。
    assert verdict[1]["training_seconds"] == 12.5
    # 学习端没有收到开工消息：检查点没有被加载。
    assert table.receive(table.learner) == ("abort", None)


@pytest.mark.parametrize("run_kind", ["exploration", "trial"])
def test_a_frame_limit_that_differs_from_the_checkpoint_stops_formal_training_and_is_recorded_in_a_trial(bench, run_kind):
    request = first_checkpoint(bench(hosts=2, batch=2, checkpoint_interval=0.01))
    # 检查点是在实体记录条数上限 192 的宿主上写的，这次握手的宿主是 8。
    path = write_out(request, lambda identity: identity["written"]["fixing_list"].update(entity_limit=192))

    table = bench(hosts=2, batch=2, start=path, start_steps=4, start_seed_count=2, run_kind=run_kind)
    table.hosts = [Host(table, 0)]

    if run_kind == "exploration":
        verdict = table.verdict()
        assert verdict[0] == "finished" and verdict[1]["result"] == "checkpoint_refused" and "entity_limit" in verdict[1]["detail"]
        assert table.receive(table.learner) == ("abort", None)
    else:
        assert table.receive(table.learner)[0] == "init"
        record = table.stop()
        assert record["settings_changed"] == {"fixing_list.entity_limit": [192, fake_host.ENTITY_LIMIT]}


def test_a_host_that_has_not_answered_yet_is_waited_for_before_the_stop_checkpoint(bench):
    # 目标 1 步：first 拿到唯一的一步额度，late 开了局、手上没有额度，第一帧还没发来。
    table = bench(hosts=2, batch=2, target=1)
    first, late = table.open(2)
    first.decide()
    first.ask()

    # 累计模拟步到了目标，额度全部结清；late 还没停稳，这时不能让学习端写检查点。
    assert not table.learner.poll(SILENCE)
    late.channel.send(fake_host.FAULT, struct.pack("<i252s", 1, "基本记录放不下".encode()))

    verdict = table.verdict()
    assert verdict[0] == "finished" and verdict[1]["result"] == "format_capacity"
    assert table.receive(table.learner) == ("abort", None)


@pytest.mark.parametrize(("evaluation_point", "name"), [(True, "checkpoint-000001-evaluation.pt"), (False, "checkpoint-000001-resume.pt")])
def test_a_stop_that_arrives_just_before_the_last_step_of_an_evaluation_point_still_leaves_its_evaluation_checkpoint(bench, evaluation_point, name):
    # 目标 1 步：唯一的一步回了动作、还在途时收到停下的命令，随后这一步结清，累计模拟步恰到目标。
    table = bench(hosts=1, batch=2, target=1, evaluation_point=evaluation_point)
    (only,) = table.open(1)
    only.decide()
    table.master.send(("stop",))
    table.caught_up()
    only.book(1, 1)
    only.ask()

    kind, message = table.receive(table.learner)
    assert kind == "stop" and message["checkpoint"]["name"] == name
    table.learner.send(("stopped", {"checkpoint": name}))
    record = table.verdict()[1]
    assert (record["result"], record["simulation_steps"], record["last_checkpoint"]) == ("stopped", 1, name)


class Clock:
    """采样端读的时钟：真的时钟加上测试拨过去的秒数。攒批截止的计时器仍按真的时钟走，所以只给一台宿主的台架用：
    一台宿主总是全员就绪，不等截止。"""

    CLOCK_MONOTONIC = time.CLOCK_MONOTONIC

    def __init__(self) -> None:
        self.ahead = 0.0

    def monotonic(self) -> float:
        return time.monotonic() + self.ahead

    def time(self) -> float:
        return time.time() + self.ahead


def test_every_milestone_is_kept_and_only_the_last_three_resume_checkpoints(bench, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(sampler_module, "time", clock)
    # 每到一个批的边界之前把钟拨快 45 秒：隔 30 秒一份续训检查点，所以每个边界都写一份；累计训练时间每过 100 秒的
    # 那一份是里程碑。一台宿主：暂停时只等它一台停稳。
    table = bench(hosts=1, batch=2, checkpoint_interval=30.0, milestone_interval=100.0)
    (only,) = table.open(1)
    learner = learner_for()
    kinds = []
    for cycle in range(9):
        for _ in range(3 if cycle == 0 else 1):
            only.decide()
        batch = table.handed_over()
        clock.ahead += 45.0
        table.learned(batch)
        only.ask()
        kind, request = table.receive(table.learner)
        assert kind == "checkpoint"
        kinds.append(request["identity"]["provenance"]["kind"])
        # 测试当学习端：照学习端进程的写法写下这一份，顺带只留最近 3 份续训检查点。
        save_checkpoint(learner, request)
        table.learner.send(("checkpointed", {"name": request["name"]}))
        only.answered()

    # 累计训练时间依次是 45、90、135……405 秒：第 3、5、7、9 份过了 100、200、300、400 秒。
    assert kinds == ["resume", "resume", "milestone", "resume", "milestone", "resume", "milestone", "resume", "milestone"]
    found = list_checkpoints(table.directory / "checkpoints")
    assert [(sequence, kind) for sequence, kind, _ in found] == [
        (3, "milestone"), (4, "resume"), (5, "milestone"), (6, "resume"), (7, "milestone"), (8, "resume"), (9, "milestone")
    ]  # fmt: skip
    marks = [int(read_checkpoint(path)["state"]["training_seconds"] // 100) for _, kind, path in found if kind == "milestone"]
    assert marks == [1, 2, 3, 4]


# ---------------------------------------------------------------------------
# 候选做法：镜像对、整局偏好、作废和试跑的收场
# ---------------------------------------------------------------------------

PREFERRED = CandidateSettings(perturbation=0.5, pair_weight=0.01)
SCALE = 2.0  # 学习端发来的折算量 r


def test_a_mirror_pair_shares_its_seed_and_opposite_preferences_and_a_freed_host_takes_the_missing_half_first(bench):
    table = bench(hosts=3, batch=2, method="preferred", candidate=PREFERRED)
    first, second, third = table.open(3, scale=SCALE)
    # 训练段启动时成对开：前两台是第 0 个训练种子的两局，第三台开第 1 个种子的第一局，另一半挂着。
    assert [host.run_id for host in (first, second, third)] == [0, 1, 2]
    assert first.seed == second.seed == training_seed("bench", 0) and third.seed == training_seed("bench", 1)
    first.decide()
    first.end()
    # 空出来的宿主先接还缺另一半的镜像对，用同一个种子。
    first.started()
    assert (first.run_id, first.seed, first.ascension) == (3, third.seed, third.ascension)
    second.decide()
    second.end()
    second.started()
    assert (second.run_id, second.seed) == (4, training_seed("bench", 2))

    batch = table.handed_over()
    preferences = batch["preferences"]
    assert [row.preference for row in table.rows(batch)] == [1, 2] and preferences.pairs == (0, 0)
    plus, minus = (torch.tensor(vector) for vector in preferences.vectors)
    # 两局的整局偏好相反，长度是 τ√d / r。
    assert torch.equal(plus, -minus)
    assert float(plus.norm()) == pytest.approx(0.5 * math.sqrt(128) / SCALE, rel=1e-5)
    (pair,) = batch["pairs"]
    assert (pair.key, pair.seed_index, pair.perturbation, pair.outcome, pair.returns) == (0, 0, 0.5, 0, (0.0, 0.0))
    assert torch.allclose(torch.tensor(pair.direction).abs(), plus.abs() / plus.norm())


def test_a_finished_pair_goes_with_the_batch_holding_the_last_row_of_its_later_run(bench):
    table = bench(hosts=2, batch=2, method="preferred", candidate=PREFERRED)
    early, late = table.open(2, scale=SCALE)
    early.decide()
    early.decide()
    early.end(fake_host.VICTORY)
    first = table.handed_over()
    # 先打完的那一局的行都在第一批里，另一局还没打完：这一对不在第一批里。
    assert first["pairs"] == ()
    table.learned(first, scale=SCALE)
    early.started()
    late.decide()
    late.end()
    early.decide()
    early.decide()

    second = table.handed_over()
    (pair,) = second["pairs"]
    # 符号是带 +ẑ 的那一局的整局回报减另一局的：通关的那一局（1.0）高。
    early_positive = float(torch.dot(torch.tensor(first["preferences"].vectors[0]), torch.tensor(pair.direction))) > 0
    assert pair.returns == ((1.0, 0.0) if early_positive else (0.0, 1.0))
    assert pair.outcome == (1 if early_positive else -1)


def test_a_crash_voids_the_pair_while_the_other_run_still_reaches_the_learner(bench):
    table = bench(hosts=2, batch=2, method="preferred", candidate=PREFERRED)
    survivor, crashing = table.open(2, scale=SCALE)
    crashing.decide()
    table.exited(crashing)
    assert table.verdict() == ("settled", crashing.slot, 1)
    survivor.decide()
    survivor.decide()
    survivor.end(fake_host.VICTORY)

    batch = table.handed_over()
    rows = table.rows(batch)
    assert [row.host for row in rows] == [survivor.slot] * 2 and all(row.preference == 1 for row in rows)
    assert batch["pairs"] == ()
    table.learned(batch, scale=SCALE)
    status = table.stop()
    assert status["runs_discarded_by_crash"] == 1
    assert (status["candidate"]["pairs_voided"], status["candidate"]["pairs_finished"]) == (1, 0)


def test_a_pair_in_a_full_batch_reopened_after_a_crash_is_counted_once_when_that_batch_is_handed_over(bench):
    table = bench(hosts=3, batch=3, method="preferred", candidate=PREFERRED)
    first, second, crashing = table.open(3, scale=SCALE)
    for _ in range(4):
        crashing.decide()
    learning = table.handed_over()
    # 第二个批位：crashing 那一局没打完的一行，加上第 0 个种子那一对两局的最后一行。满了，学习端还在学上一批，排着没交。
    crashing.decide()
    first.decide()
    first.end()
    second.decide()
    second.end()
    table.caught_up()
    # crashing 崩溃：排着的那一批去掉它的行、重新接着填，first 补上一行之后再满一次。
    table.exited(crashing)
    assert table.verdict() == ("settled", crashing.slot, 1)
    first.started()
    first.decide()
    # 这一帧让 first 待定的那一行进批位：批位又满了，两个批位都满，这一帧的动作压着不回。
    first.ask()
    table.caught_up()
    table.learned(learning, scale=SCALE)
    handed = table.handed_over()
    assert len(handed["pairs"]) == 1
    table.learned(handed, scale=SCALE)
    status = table.stop()
    # 训练段汇总只算交给学习端的批里的对：这一对随这一批交了一次，就算一次。
    assert (status["candidate"]["pairs_finished"], status["candidate"]["pairs_tied"]) == (1, 1)


def test_pairs_opened_before_the_first_r_carry_no_preference_and_never_reach_the_pair_step(bench):
    table = bench(hosts=2, batch=2, method="preferred", candidate=PREFERRED)
    first, second = table.open(2)
    first.decide()
    first.end()
    second.decide()
    second.end()
    batch = table.handed_over()
    assert [row.preference for row in table.rows(batch)] == [0, 0]
    assert batch["preferences"].vectors == () and batch["pairs"] == ()
    # 第 1 个种子的两局也是在 r 到之前开的。学完第一批带回 r，之后开出第一局的镜像对才带偏好。
    first.started()
    second.started()
    table.learned(batch, scale=SCALE)
    first.decide()
    first.end()
    first.started()
    assert first.run_id == 4
    first.decide()
    first.decide()

    later = table.handed_over()
    assert [row.preference for row in table.rows(later)] == [0, 1]
    table.learned(later, scale=SCALE)
    status = table.stop()
    assert (status["candidate"]["pairs_without_preference"], status["candidate"]["pairs_finished"]) == (1, 0)


def test_a_probe_stops_once_its_seeds_are_played_and_hands_over_the_last_partial_batch(bench):
    probe = CandidateSettings(perturbation=0.5, probe="signal_check", probe_seeds=1)
    table = bench(hosts=2, batch=8, method="preferred", candidate=probe)
    first, second = table.open(2, scale=SCALE)
    first.decide()
    first.end(fake_host.VICTORY)
    second.decide()
    second.end()

    # 排到的局都打完了，没有新的局可开：没攒满的那一批也交给学习端，带着打完的这一对。
    batch = table.handed_over()
    assert batch["rows"] == 2 and [pair.key for pair in batch["pairs"]] == [0] and batch["pairs"][0].outcome != 0
    assert first.silent() and second.silent()
    report = {"slot": batch["slot"], "batch": batch["batch"], "report": {"batch": 0, "rows": 2, "pairs": 1}, "seconds": 0.0}
    table.learner.send(("observed", report))
    # 冻结权重的试跑停下时不写检查点。
    kind, message = table.receive(table.learner)
    assert kind == "stop" and message["checkpoint"] is None
    table.learner.send(("stopped", {"batches": 1, "checkpoint": None}))
    kind, status = table.verdict()
    assert (kind, status["result"], status["checkpoints_written"], status["candidate"]["pairs_finished"]) == ("finished", "probe_finished", 0, 1)
