"""批位：采样端和学习端之间放一批网络决策的共享内存。一共两个，一个在填、一个在学。

一行是一个完整的网络决策：它的帧、选了哪个候选动作、采样时的对数概率和价值读数、采样时带的整局偏好在这一批偏好表里
的编号，以及它执行之后到这一局下一个网络决策之前宿主报的公开奖励事实和结局。每台宿主另留三样：它在这一批的第一行之前
这一局已领的一次性奖励；它最后一行之后这一局没结束时，下一个网络决策的帧和价值读数。采样端用 struct 和内存视图逐行写，
学习端整批读成片段。偏好表本身不在这里，随交批的消息走。
"""

from __future__ import annotations

import struct
from multiprocessing import shared_memory

import torch

from neowmind.advantages import Decision, NextDecision, RunEnd, Segment
from neowmind.host_protocol import FACT_FIELD_COUNT, FACT_SLOT_COUNT, EndReason

VALUE_OUTPUTS = 8
# 一行除帧以外的部分：宿主的位置、选的候选动作、事实条数、结束原因（0 是没结束）、结束时的生命和最大生命，
# 采样时的对数概率、价值头的 8 个输出，8 个事实位置，整局偏好的编号。一共 160 字节。
_ROW = struct.Struct(f"<6if{VALUE_OUTPUTS}f{FACT_SLOT_COUNT * FACT_FIELD_COUNT}ii")
_ROW_INTS = _ROW.size // 4
_ROW_FLOATS = slice(6, 7 + VALUE_OUTPUTS)
_ROW_FACTS = 7 + VALUE_OUTPUTS
_ROW_PREFERENCE = _ROW_FACTS + FACT_SLOT_COUNT * FACT_FIELD_COUNT
# 每台宿主：已领的一次性奖励、有没有下一个网络决策、它的价值读数；其后是它的帧。
_HOST = struct.Struct(f"<2i8x{VALUE_OUTPUTS}f")
_NO_FACTS = (0,) * (FACT_SLOT_COUNT * FACT_FIELD_COUNT)


class BatchSlot:
    """一个批位。rows 是一批的网络决策数，hosts 是宿主的位置数，step_bytes 是一帧的字节数。"""

    def __init__(self, memory: shared_memory.SharedMemory, rows: int, hosts: int, step_bytes: int) -> None:
        self._memory = memory
        self.rows = rows
        self.hosts = hosts
        self.step_bytes = step_bytes
        self._buffer = memory.buf
        self._row_base = rows * step_bytes
        self._host_base = self._row_base + rows * _ROW.size
        self._host_bytes = _HOST.size + step_bytes
        self.count = 0  # 已经写了几行

    @staticmethod
    def size(rows: int, hosts: int, step_bytes: int) -> int:
        return rows * (step_bytes + _ROW.size) + hosts * (_HOST.size + step_bytes)

    @classmethod
    def create(cls, name: str, rows: int, hosts: int, step_bytes: int) -> BatchSlot:
        return cls(shared_memory.SharedMemory(name=name, create=True, size=cls.size(rows, hosts, step_bytes)), rows, hosts, step_bytes)

    @classmethod
    def attach(cls, name: str, rows: int, hosts: int, step_bytes: int) -> BatchSlot:
        """接上别的进程建的批位。不登记给资源跟踪器：批位由建它的进程删。"""
        return cls(shared_memory.SharedMemory(name=name, track=False), rows, hosts, step_bytes)

    @property
    def name(self) -> str:
        return self._memory.name

    @property
    def full(self) -> bool:
        return self.count == self.rows

    def close(self, *, unlink: bool = False) -> None:
        self._buffer = None
        self._memory.close()
        if unlink:
            self._memory.unlink()

    def clear(self) -> None:
        """开始填新的一批：每台宿主的三样清掉。"""
        self.count = 0
        self._buffer[self._host_base : self._host_base + self.hosts * self._host_bytes] = bytes(self.hosts * self._host_bytes)

    def append(
        self,
        payload: bytes,
        host: int,
        action: int,
        log_prob: float,
        values: tuple[float, ...],
        facts: tuple[tuple[int, int, int], ...],
        end: RunEnd | None,
        preference: int = 0,
    ) -> int:
        """写一行，返回它是第几行。preference 是采样时带的整局偏好在这一批偏好表里的编号，0 是不带。"""
        row = self.count
        if row == self.rows:
            raise ValueError("批位满了")
        self._buffer[row * self.step_bytes : (row + 1) * self.step_bytes] = payload
        flat = [value for fact in facts for value in fact]
        _ROW.pack_into(
            self._buffer,
            self._row_base + row * _ROW.size,
            host,
            action,
            len(facts),
            0 if end is None else int(end.reason),
            0 if end is None else end.hp,
            0 if end is None else end.max_hp,
            log_prob,
            *values,
            *flat,
            *_NO_FACTS[len(flat) :],
            preference,
        )
        self.count = row + 1
        return row

    def set_host(self, host: int, claimed: int, next_decision: NextDecision | None) -> None:
        """这台宿主在这一批的第一行之前已领的一次性奖励，和最后一行之后这一局的下一个网络决策（这一局结束了就没有）。"""
        base = self._host_base + host * self._host_bytes
        values = (0.0,) * VALUE_OUTPUTS if next_decision is None else next_decision.values
        _HOST.pack_into(self._buffer, base, claimed, int(next_decision is not None), *values)
        if next_decision is not None:
            self._buffer[base + _HOST.size : base + self._host_bytes] = next_decision.payload

    def remove(self, keep: list[bool]) -> None:
        """去掉 keep 里是假的那些行，其余的行往前挪，先后不变。"""
        index = torch.tensor([row for row, kept in enumerate(keep) if kept], dtype=torch.long)
        for base, width in ((0, self.step_bytes), (self._row_base, _ROW.size)):
            table = torch.frombuffer(self._buffer, dtype=torch.uint8, count=self.count * width, offset=base).view(self.count, width)
            table[: len(index)] = table[index]
        self.count = len(index)

    def host_of(self, row: int) -> int:
        return _ROW.unpack_from(self._buffer, self._row_base + row * _ROW.size)[0]

    def segments(self, count: int) -> list[Segment]:
        """这一批的前 count 行按宿主分成片段：每台宿主的行按写入的先后连成一段。帧是指向共享内存的视图，用完之前不能重填这个批位。"""
        ints = torch.frombuffer(self._buffer, dtype=torch.int32, count=count * _ROW_INTS, offset=self._row_base).view(count, _ROW_INTS)
        floats = torch.frombuffer(self._buffer, dtype=torch.float32, count=count * _ROW_INTS, offset=self._row_base).view(count, _ROW_INTS)
        heads = ints[:, :6].tolist()
        readouts = floats[:, _ROW_FLOATS].tolist()
        facts = ints[:, _ROW_FACTS : _ROW_FACTS + FACT_SLOT_COUNT * FACT_FIELD_COUNT].tolist()
        preferences = ints[:, _ROW_PREFERENCE].tolist()
        frames = self._buffer
        by_host: dict[int, list[Decision]] = {}
        for row, (host, action, fact_count, reason, hp, max_hp) in enumerate(heads):
            by_host.setdefault(host, []).append(
                Decision(
                    payload=frames[row * self.step_bytes : (row + 1) * self.step_bytes],
                    action=action,
                    log_prob=readouts[row][0],
                    values=tuple(readouts[row][1:]),
                    facts=tuple(tuple(facts[row][FACT_FIELD_COUNT * i : FACT_FIELD_COUNT * (i + 1)]) for i in range(fact_count)),
                    end=RunEnd(EndReason(reason), hp, max_hp) if reason else None,
                    preference=preferences[row],
                )
            )
        segments = []
        for host in sorted(by_host):
            base = self._host_base + host * self._host_bytes
            claimed, has_next, *values = _HOST.unpack_from(frames, base)
            following = NextDecision(frames[base + _HOST.size : base + self._host_bytes], tuple(values)) if has_next else None
            segments.append(Segment(tuple(by_host[host]), claimed, following))
        return segments
