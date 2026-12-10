"""全局训练计步：采样端按目标 N 发额度、凭完成回执结算。

始终保持 已结算的完成步数 C + 在途额度 L ≤ N。额度发给宿主的某一次启动；宿主每执行一个模拟步用掉一步。完成回执按
（训练段、宿主这一次启动、局）识别，带这一局的完成步序，重复和迟到的回执不重算。宿主退出之后凭它留下的计步账本结清：
账本里没有在途的动作时，结算完成步序、收回没用掉的额度；有在途的动作时，账本里记下完成的步照样结算，在途的那一步没法
认定，报 AmbiguousStep，这个训练段不能再往下走。规则写在 docs/training-design.md 的"全局训练计步"一节，账本文件的布局在
docs/host-design.md。
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path

from neowmind.host_protocol import Receipt

LEDGER_BYTES = 64
LEDGER_MAGIC = 0x4C4D574E
LEDGER_VERSION = 1
_LEDGER = struct.Struct("<IHHQQQiiqqq")


@dataclass(frozen=True)
class LedgerState:
    """计步账本里的一份状态（宿主一次启动一个文件）。"""

    in_flight: bool  # 有一个动作已经登记、还没有记下完成
    segment_id: int
    launch_id: int
    run_id: int
    run_completed: int  # 当前这一局的完成步序
    run_registered: int
    granted: int  # 这一次启动以来宿主收到的额度合计
    registered: int  # 用掉的额度合计
    completed: int  # 完成的模拟步合计

    @property
    def receipt(self) -> Receipt:
        """账本里最后一份完成回执。"""
        return Receipt(self.segment_id, self.launch_id, self.run_id, self.run_completed, self.granted - self.registered)


class LedgerError(Exception):
    """账本文件读不出来或者不是这个版本的。"""


def read_ledger(path: str | Path) -> LedgerState:
    name = Path(path).name
    try:
        data = Path(path).read_bytes()
    except OSError as error:
        raise LedgerError(f"计步账本 {name} 读不出来：{error.strerror}") from error
    if len(data) != LEDGER_BYTES:
        raise LedgerError(f"计步账本 {name} 有 {len(data)} 字节，应为 {LEDGER_BYTES} 字节")
    magic, version, in_flight, *rest = _LEDGER.unpack(data)
    if magic != LEDGER_MAGIC or version != LEDGER_VERSION:
        raise LedgerError(f"{name} 不是这个版本的计步账本")
    return LedgerState(bool(in_flight), *rest)


def write_ledger(path: str | Path, state: LedgerState) -> None:
    """照宿主的布局和写法写一份账本：原位覆盖开头的 64 字节，不先清空，写到一半被杀也不会留下空文件。只给假宿主和
    测试用；真宿主自己写。"""
    record = _LEDGER.pack(
        LEDGER_MAGIC,
        LEDGER_VERSION,
        int(state.in_flight),
        state.segment_id,
        state.launch_id,
        state.run_id,
        state.run_completed,
        state.run_registered,
        state.granted,
        state.registered,
        state.completed,
    )
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        os.pwrite(descriptor, record, 0)
    finally:
        os.close(descriptor)


class AccountingError(Exception):
    """宿主报的数和发给它的额度对不上：完成的步比额度多，或者回执指向还没开的局。"""


class AmbiguousStep(Exception):
    """宿主退出时有一个动作登记了在途、没有记下完成：最后一步不能算成 0，也不能算成 1。

    settled 是抛出之前凭这份账本新算进 C 的步数：在途的那一步之前记下完成的。
    """

    def __init__(self, message: str, settled: int = 0) -> None:
        super().__init__(message)
        self.settled = settled


@dataclass
class _Launch:
    granted: int = 0
    settled: int = 0
    run_id: int | None = None
    run_settled: int = 0
    closed: bool = False


class StepAccount:
    """一个训练段的计步。target 是最近的目标 N，completed 是这个训练段开始时已有的累计模拟步。"""

    def __init__(self, segment_id: int, target: int, completed: int = 0) -> None:
        if segment_id <= 0:
            raise ValueError("训练段编号要是正数（0 留给不计步的局）")
        if completed > target:
            raise ValueError(f"累计模拟步 {completed} 已经超过目标 {target}")
        self.segment_id = segment_id
        self.target = target
        self.completed = completed  # C
        self.outstanding = 0  # L
        self._launches: dict[int, _Launch] = {}

    @property
    def available(self) -> int:
        """还能发出去的额度：N − C − L。"""
        return self.target - self.completed - self.outstanding

    def open_launch(self, launch_id: int) -> None:
        if launch_id in self._launches:
            raise ValueError(f"启动编号 {launch_id} 用过了")
        self._launches[launch_id] = _Launch()

    def balance(self, launch_id: int) -> int:
        """这次启动手上还没结算的额度。宿主停在等客户端的地方时，这就是它没用掉的额度。"""
        launch = self._launches[launch_id]
        return launch.granted - launch.settled

    def grant(self, launch_id: int, count: int) -> None:
        """发 count 步额度给这次启动。调用方接着要把同样的数发给宿主。"""
        launch = self._launches[launch_id]
        if launch.closed:
            raise ValueError(f"启动 {launch_id} 已经结清，不能再发额度")
        if not 0 <= count <= self.available:
            raise ValueError(f"要发 {count} 步额度，只剩 {self.available} 步可发")
        launch.granted += count
        self.outstanding += count

    def start_run(self, launch_id: int, run_id: int) -> None:
        """这次启动开了新的一局。上一局的回执从此算迟到的。"""
        launch = self._launches[launch_id]
        if launch.run_id is not None and run_id <= launch.run_id:
            raise ValueError(f"局编号要递增：上一局是 {launch.run_id}，新的是 {run_id}")
        launch.run_id = run_id
        launch.run_settled = 0

    def settle(self, receipt: Receipt) -> int:
        """结算一份完成回执，返回新算进 C 的步数。别的训练段的、已结清的启动的、上一局的、重复的回执都是 0。"""
        if receipt.segment_id != self.segment_id:
            return 0
        launch = self._launches.get(receipt.launch_id)
        if launch is None or launch.closed or launch.run_id is None or receipt.run_id < launch.run_id:
            return 0
        if receipt.run_id > launch.run_id:
            raise AccountingError(f"回执指向局 {receipt.run_id}，这次启动才开到局 {launch.run_id}")
        added = receipt.completed_steps - launch.run_settled
        if added <= 0:
            return 0
        if added > launch.granted - launch.settled:
            raise AccountingError(
                f"启动 {receipt.launch_id} 报局 {receipt.run_id} 完成到第 {receipt.completed_steps} 步，"
                f"比发给它的额度多 {added - (launch.granted - launch.settled)} 步"
            )
        launch.run_settled = receipt.completed_steps
        launch.settled += added
        self.completed += added
        self.outstanding -= added
        return added

    def close_launch(self, launch_id: int, ledger: LedgerState) -> tuple[int, int]:
        """宿主的这次启动已经退出、不会再用额度：凭账本结清，返回（新算进 C 的步数，收回的额度）。

        没用掉的额度要凭账本才收得回：宿主一启动就建账本，读不到账本的启动不能结清。账本里有在途的动作时，把它
        记下完成的步结算掉再抛 AmbiguousStep：在途的那一步不算完成，额度不收回，这次启动不结清。
        """
        launch = self._launches[launch_id]
        if launch.closed:
            return 0, 0
        if ledger.in_flight:
            settled = self.settle(ledger.receipt) if ledger.launch_id == launch_id else 0
            raise AmbiguousStep(f"启动 {launch_id} 退出时局 {ledger.run_id} 的第 {ledger.run_registered} 步登记了在途、没有记下完成", settled)
        if ledger.launch_id not in (0, launch_id):
            raise AccountingError(f"启动 {launch_id} 的账本里记的是启动 {ledger.launch_id}")
        # 启动编号是 0 的账本：这次启动还没开过计步的局，没有可结算的。
        added = self.settle(ledger.receipt) if ledger.launch_id == launch_id else 0
        reclaimed = launch.granted - launch.settled
        self.outstanding -= reclaimed
        launch.granted = launch.settled
        launch.closed = True
        return added, reclaimed
