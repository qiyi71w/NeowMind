"""全局训练计步对着真的宿主：额度用完时宿主停在动作之前，完成记录在宿主被杀之后还读得到，回执重送不重算。

这里直接用协议的客户端和 StepAccount 一步一步地给额度，好把宿主停在指定的动作之前再杀；一条命令起的整套训练程序
对着真宿主的情形（到点停下、杀一台接着训、在途时被杀）在 tests/test_real_host_training.py。
"""

import os
import select
import subprocess
from pathlib import Path

import pytest

from neowmind import host_protocol as protocol
from neowmind.random_runs import character_id
from neowmind.step_account import StepAccount, read_ledger

REPO_ROOT = Path(__file__).resolve().parents[1]
HOST_BINARY = REPO_ROOT / "host" / "NeowMind.Host" / "bin" / "Release" / "net9.0" / "linux-x64" / "neowmind-host"

pytestmark = pytest.mark.skipif(
    "NEOWMIND_GAME_DIR" not in os.environ or not HOST_BINARY.exists(),
    reason="要有构建好的宿主和 NEOWMIND_GAME_DIR 指向的固定版本副本",
)

SEGMENT = 1
STEP_LIMIT = 20_000
GLOBAL_AUTO_STEPS = 25  # 上一帧之后宿主自己走了几步

# 固定版本副本上的一局（种子、进阶，每个客户端选的步选帧里的第几个候选动作）：第 16 步是客户端选的"继续"，
# 之后宿主连着自己走三步（走到下一个地图点、离开商店、再走到下一个地图点），第 20 步才又问客户端。
SEED, ASCENSION = "G6SCH0XBVH4F", 10
CHOICES = {0: 2, 1: 3, 2: 4, 3: 3, 5: 4, 6: 3, 7: 3, 9: 4, 10: 4, 11: 3, 13: 3, 14: 2, 15: 0, 16: 1}
LAST_STEP = 16
AUTOS_AFTER = 3
# 另一局的头两步，给第二台宿主用。
OTHER_SEED, OTHER_ASCENSION, OTHER_CHOICES = "JPDB21L2WY1A", 0, {0: 2, 1: 1}


class Launch:
    """真宿主的一次启动：一个进程、一条连接、一个计步账本。"""

    def __init__(self, directory: Path, slot: int, launch: int) -> None:
        self.launch_id = slot << 32 | launch
        self.ledger_path = directory / f"slot-{slot}-launch-{launch}.ledger"
        socket_path = directory / f"host-{slot}-{launch}.sock"
        with protocol.HostListener(socket_path) as listener:
            self.process = subprocess.Popen(
                [str(HOST_BINARY), "serve", "--socket", str(socket_path), "--ledger", str(self.ledger_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.connection = listener.accept(timeout=120)
        self.connection.settimeout(60)

    def ledger(self):
        return read_ledger(self.ledger_path)

    def quiet(self, seconds: float = 0.3) -> bool:
        """这么久之内宿主没有再发任何东西。"""
        readable, _, _ = select.select([self.connection], [], [], seconds)
        return not readable

    def kill(self) -> None:
        self.process.kill()
        self.process.wait()
        self.connection.close()


@pytest.fixture
def launches(tmp_path):
    started: list[Launch] = []

    def start(slot: int, launch: int) -> Launch:
        started.append(Launch(tmp_path, slot, launch))
        return started[-1]

    yield start
    for launch in started:
        if launch.process.poll() is None:
            launch.kill()


def advance(launch: Launch, account: StepAccount, run_id: int, seed: str, ascension: int, choices: dict[int, int], until: int) -> protocol.Step:
    """开计步的一局，照写好的选法答到第 until 步的那一帧为止（这一帧不答）。额度一步一步地给，手上从不多留。"""
    connection = launch.connection
    account.start_run(launch.launch_id, run_id)
    connection.start_run(
        seed, ascension, character_id(connection, "CHARACTER.IRONCLAD"), STEP_LIMIT, run_id, segment_id=SEGMENT, launch_id=launch.launch_id
    )
    while True:
        message = connection.receive()
        if isinstance(message, protocol.Receipt):
            # 宿主停在自己要走的一步之前等额度。
            account.settle(message)
            account.grant(launch.launch_id, 1)
            connection.grant_quota(1)
            continue
        assert isinstance(message, protocol.Step)
        # 帧到了：这一局里它之前的步都已经完成。
        account.settle(protocol.Receipt(SEGMENT, launch.launch_id, run_id, message.step))
        if message.step == until:
            return message
        account.grant(launch.launch_id, 1)
        connection.act(message.step, choices[message.step], grant=1)


def test_at_one_step_short_of_the_target_only_one_more_step_completes(launches, tmp_path):
    account = StepAccount(SEGMENT, target=10**9)
    first, second = launches(0, 1), launches(1, 1)
    account.open_launch(first.launch_id)
    account.open_launch(second.launch_id)
    frame = advance(first, account, 1, SEED, ASCENSION, CHOICES, LAST_STEP)
    other = advance(second, account, 2, OTHER_SEED, OTHER_ASCENSION, OTHER_CHOICES, 2)
    assert (account.completed, account.outstanding) == (frame.step + other.step, 0)

    # 两台宿主都在等回答，离目标只差一步。
    target = account.target = account.completed + 1
    assert account.available == 1
    account.grant(first.launch_id, 1)
    first.connection.act(frame.step, CHOICES[frame.step], grant=1)
    with pytest.raises(ValueError, match="只剩 0 步"):
        account.grant(second.launch_id, 1)

    # 获准的那台走完这一步，停在第一步自走之前，发来完成回执；没有额度可给了。
    receipt = first.connection.receive()
    assert receipt == protocol.Receipt(SEGMENT, first.launch_id, 1, frame.step + 1, quota_left=0)
    assert account.settle(receipt) == 1
    assert (account.completed, account.outstanding, account.available) == (target, 0, 0)
    assert first.quiet() and second.quiet()
    book, other_book = first.ledger(), second.ledger()
    assert (book.in_flight, book.completed, book.registered, book.granted) == (False, frame.step + 1, frame.step + 1, frame.step + 1)
    assert (other_book.in_flight, other_book.completed, other_book.registered) == (False, other.step, other.step)

    # 停下：两台宿主退出之后凭账本结清，一步不多、没有收回的额度。
    for launch in (first, second):
        launch.kill()
        assert account.close_launch(launch.launch_id, launch.ledger()) == (0, 0)
    assert (account.completed, account.outstanding) == (target, 0)


def test_steps_completed_before_a_kill_are_counted_once_however_often_the_receipt_arrives(launches):
    account = StepAccount(SEGMENT, target=10**9)
    receipts = []
    for run_id, autos in ((1, 1), (2, 2)):
        # 同一起点开两次局（第二次是同一个位置重启之后）：过最后一帧之后分别让宿主完成一步、两步自走。
        launch = launches(0, run_id)
        account.open_launch(launch.launch_id)
        frame = advance(launch, account, run_id, SEED, ASCENSION, CHOICES, LAST_STEP)
        # 宿主重启、同一起点重开一局之后，上一次启动的回执再送来也不加。
        assert [account.settle(late) for late in receipts] == [0] * len(receipts)
        before = account.completed
        account.grant(launch.launch_id, 1 + autos)
        launch.connection.act(frame.step, CHOICES[frame.step], grant=1 + autos)
        # 额度用完，宿主停在下一步自走之前：完成记录写了，下一帧还没发。
        receipt = launch.connection.receive()
        assert receipt == protocol.Receipt(SEGMENT, launch.launch_id, run_id, frame.step + 1 + autos, quota_left=0)
        assert autos < AUTOS_AFTER and launch.quiet()
        launch.kill()
        book = launch.ledger()
        assert (book.in_flight, book.run_completed, book.granted - book.registered) == (False, frame.step + 1 + autos, 0)
        if autos == 1:
            # 回执先到，再凭账本结清。
            assert account.settle(receipt) == 1 + autos
            assert account.close_launch(launch.launch_id, book) == (0, 0)
        else:
            # 回执没到宿主就死了：凭账本结清。
            assert account.close_launch(launch.launch_id, book) == (1 + autos, 0)
        assert account.completed == before + 1 + autos
        receipts += [receipt, book.receipt]
        # 回执重送、之后宿主重启开新的一局，都不再加。
        for late in receipts:
            assert account.settle(late) == 0
        assert (account.completed, account.outstanding) == (before + 1 + autos, 0)

    # 换了训练段，旧段的回执不算。
    following = StepAccount(SEGMENT + 1, target=10**9)
    following.open_launch(launch.launch_id)
    following.start_run(launch.launch_id, 2)
    assert [following.settle(late) for late in receipts] == [0, 0, 0, 0] and following.completed == 0


def test_the_fixed_run_still_has_three_host_steps_after_its_last_frame(launches):
    """上面两条靠这一局的走向：换了游戏版本走向变了，要在这里先看出来。"""
    launch = launches(0, 1)
    connection = launch.connection
    connection.start_run(SEED, ASCENSION, character_id(connection, "CHARACTER.IRONCLAD"), STEP_LIMIT, 1)
    while True:
        message = connection.receive()
        assert isinstance(message, protocol.Step)
        if message.step > LAST_STEP:
            break
        connection.act(message.step, CHOICES[message.step])
    assert (message.step, message.globals[GLOBAL_AUTO_STEPS]) == (LAST_STEP + 1 + AUTOS_AFTER, AUTOS_AFTER)
    connection.close()
    launch.process.wait(timeout=30)
