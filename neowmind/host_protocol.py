"""宿主协议的客户端一侧：在 Unix 域套接字上监听，等宿主连上来，收握手、发开局、逐帧收观测并回动作。

各消息和字段的定义在宿主一侧的 host/NeowMind.Protocol/Wire.cs 和 docs/host-design.md；
这里的常量与格式版本 2 对应，握手时会与宿主报的数逐项核对。
"""

from __future__ import annotations

import hashlib
import os
import socket
import struct
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

MAGIC = 0x484D574E
FORMAT_VERSION = 3

GLOBAL_FIELD_COUNT = 40
ENTITY_FIELD_COUNT = 20
CANDIDATE_FIELD_COUNT = 8
FACT_SLOT_COUNT = 8
FACT_FIELD_COUNT = 3
NAMESPACE_COUNT = 4
NAMESPACES = ("model", "enum", "event_option", "monster_move")

# "这个字段在这里不适用或没有值"。
ABSENT = -(2**31)
PADDING_ID = 0
UNKNOWN_ID = 1
FIRST_VOCABULARY_ID = 2

SEED_BYTES = 16
START_RUN_BYTES = 64
ACTION_BYTES = 16
OUTCOME_BYTES = 256
FAULT_BYTES = 256
HELLO_FIXED_BYTES = 384

# 全局字段的下标（只列客户端自己要用的；完整的表见设计文档）。
GLOBAL_STEP = 0
GLOBAL_OCCASION = 1
GLOBAL_OVERFLOW = 20
GLOBAL_ENTITY_COUNT = 21
GLOBAL_CANDIDATE_COUNT = 22
GLOBAL_FACT_COUNT = 26

_HEADER = struct.Struct("<IHHII")
_HELLO_INTS = struct.Struct("<16i")
_START_RUN = struct.Struct(f"<{SEED_BYTES}s3i4xQ{START_RUN_BYTES - SEED_BYTES - 24}x")
_ACTION = struct.Struct(f"<2i{ACTION_BYTES - 8}x")
_OUTCOME_HEAD = struct.Struct("<Q22i")


class MessageType(IntEnum):
    HELLO = 1
    START_RUN = 2
    STEP = 3
    ACTION = 4
    OUTCOME = 5
    FAULT = 6


class EndReason(IntEnum):
    VICTORY = 1
    DEATH = 2
    STEP_LIMIT = 3
    COVERAGE_END = 4


class ProtocolError(Exception):
    """对端发来的东西不合协议，或者连接中途断了。"""


class HostFault(Exception):
    """宿主报告自己停下了。"""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"宿主停下了（原因编号 {code}）：{message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Hello:
    """握手：格式版本在消息头里核对过，这里是其余的内容。"""

    entity_limit: int
    candidate_limit: int
    vocabulary_size: int
    namespace_first_ids: tuple[int, ...]
    namespace_counts: tuple[int, ...]
    vocabulary_sha256: bytes
    content_table_sha256: bytes
    main_assembly_sha256: bytes
    profile_progress_sha256: bytes
    profile_manifest_sha256: bytes
    language: str
    game_version: str
    steam_build_id: str
    profile_name: str
    vocabulary: bytes
    content_table: bytes

    @property
    def step_bytes(self) -> int:
        return 4 * (
            GLOBAL_FIELD_COUNT
            + FACT_SLOT_COUNT * FACT_FIELD_COUNT
            + self.entity_limit * ENTITY_FIELD_COUNT
            + self.candidate_limit * CANDIDATE_FIELD_COUNT
        )

    def vocabulary_names(self) -> list[str]:
        """按编号排的名字表：下标就是词表编号，0 和 1 是保留的两项。"""
        return ["<padding>", "<unknown>", *self.vocabulary.decode("utf-8").splitlines()]


@dataclass(frozen=True)
class Step:
    """一个决策点的帧。数值都是原始值，没有缩放。"""

    globals: tuple[int, ...]
    facts: tuple[tuple[int, int, int], ...]
    entities: tuple[tuple[int, ...], ...]
    candidates: tuple[tuple[int, ...], ...]
    payload: bytes

    @property
    def step(self) -> int:
        return self.globals[GLOBAL_STEP]


@dataclass(frozen=True)
class Outcome:
    """一局的结局，连同每局摘要里只有宿主知道的字段。"""

    run_id: int
    end_reason: EndReason
    hp: int
    max_hp: int
    steps: int
    client_decisions: int
    act_index: int
    total_floor: int
    act_floor: int
    entered_second_act: bool
    entered_third_act: bool
    reached_final_boss: bool
    overflow_frames: int
    max_entities_before_truncation: int
    max_candidates_before_truncation: int
    crystal_sphere_encounters: int
    crystal_sphere_curses: int
    elites_fought: tuple[int, ...]
    elites_won: tuple[int, ...]
    facts: tuple[tuple[int, int, int], ...]
    record_sha256: bytes


class HostConnection:
    """一条到宿主的连接。每个宿主一条；收的时候阻塞在读上。"""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._sent = 0
        self._received = 0
        self.hello = self._read_hello()

    def close(self) -> None:
        self._sock.close()

    def start_run(self, seed: str, ascension: int, character: int, step_limit: int, run_id: int) -> None:
        """开一局。character 是角色的词表编号。"""
        encoded = seed.encode("utf-8")
        if len(encoded) > SEED_BYTES:
            raise ValueError(f"种子 {seed!r} 超过 {SEED_BYTES} 字节")
        self._send(MessageType.START_RUN, _START_RUN.pack(encoded, ascension, character, step_limit, run_id))

    def receive(self) -> Step | Outcome:
        """等宿主的下一条消息：一帧，或者这一局的结局。"""
        kind, payload = self._receive()
        if kind == MessageType.STEP:
            return self._parse_step(payload)
        if kind == MessageType.OUTCOME:
            return _parse_outcome(payload)
        raise ProtocolError(f"一局当中收到了 {kind!r}")

    def act(self, step: int, candidate: int) -> None:
        """回答一帧：选帧里的第几个候选动作。"""
        self._send(MessageType.ACTION, _ACTION.pack(candidate, step))

    def _read_hello(self) -> Hello:
        kind, payload = self._receive()
        if kind != MessageType.HELLO:
            raise ProtocolError(f"连接上的第一条消息是 {kind!r}，应为握手")
        ints = _HELLO_INTS.unpack_from(payload, 0)
        entity_limit, candidate_limit, global_fields, entity_fields, candidate_fields, fact_slots, size, spaces = ints[:8]
        expected = (GLOBAL_FIELD_COUNT, ENTITY_FIELD_COUNT, CANDIDATE_FIELD_COUNT, FACT_SLOT_COUNT, NAMESPACE_COUNT)
        if (global_fields, entity_fields, candidate_fields, fact_slots, spaces) != expected:
            raise ProtocolError(
                f"宿主报的字段数 {(global_fields, entity_fields, candidate_fields, fact_slots, spaces)} 与客户端的 {expected} 不一致"
            )
        offset = _HELLO_INTS.size
        hashes = [payload[offset + 32 * i : offset + 32 * (i + 1)] for i in range(5)]
        offset += 32 * 5
        vocabulary_bytes, content_bytes = struct.unpack_from("<2i", payload, offset)
        offset += 8
        texts = []
        for width in (8, 16, 16, 48):
            texts.append(payload[offset : offset + width].split(b"\0", 1)[0].decode("utf-8"))
            offset += width
        if len(payload) != HELLO_FIXED_BYTES + vocabulary_bytes + content_bytes:
            raise ProtocolError("握手的长度与它自己报的词表、内容表长度对不上")
        vocabulary = payload[HELLO_FIXED_BYTES : HELLO_FIXED_BYTES + vocabulary_bytes]
        content_table = payload[HELLO_FIXED_BYTES + vocabulary_bytes :]
        if hashlib.sha256(vocabulary).digest() != hashes[0]:
            raise ProtocolError("词表的内容与握手里的词表哈希不符")
        if hashlib.sha256(content_table).digest() != hashes[1]:
            raise ProtocolError("内容表的内容与握手里的内容表哈希不符")
        return Hello(
            entity_limit=entity_limit,
            candidate_limit=candidate_limit,
            vocabulary_size=size,
            namespace_first_ids=ints[8:12],
            namespace_counts=ints[12:16],
            vocabulary_sha256=hashes[0],
            content_table_sha256=hashes[1],
            main_assembly_sha256=hashes[2],
            profile_progress_sha256=hashes[3],
            profile_manifest_sha256=hashes[4],
            language=texts[0],
            game_version=texts[1],
            steam_build_id=texts[2],
            profile_name=texts[3],
            vocabulary=vocabulary,
            content_table=content_table,
        )

    def _parse_step(self, payload: bytes) -> Step:
        if len(payload) != self.hello.step_bytes:
            raise ProtocolError(f"帧有 {len(payload)} 字节，按握手里的上限应为 {self.hello.step_bytes} 字节")
        values = struct.unpack(f"<{len(payload) // 4}i", payload)
        header = values[:GLOBAL_FIELD_COUNT]
        fact_base = GLOBAL_FIELD_COUNT
        entity_base = fact_base + FACT_SLOT_COUNT * FACT_FIELD_COUNT
        candidate_base = entity_base + self.hello.entity_limit * ENTITY_FIELD_COUNT
        return Step(
            globals=header,
            facts=tuple(
                values[fact_base + FACT_FIELD_COUNT * i : fact_base + FACT_FIELD_COUNT * (i + 1)]
                for i in range(header[GLOBAL_FACT_COUNT])
            ),
            entities=tuple(
                values[entity_base + ENTITY_FIELD_COUNT * i : entity_base + ENTITY_FIELD_COUNT * (i + 1)]
                for i in range(header[GLOBAL_ENTITY_COUNT])
            ),
            candidates=tuple(
                values[candidate_base + CANDIDATE_FIELD_COUNT * i : candidate_base + CANDIDATE_FIELD_COUNT * (i + 1)]
                for i in range(header[GLOBAL_CANDIDATE_COUNT])
            ),
            payload=payload,
        )

    def _send(self, kind: MessageType, payload: bytes) -> None:
        self._sock.sendall(_HEADER.pack(MAGIC, FORMAT_VERSION, kind, len(payload), self._sent) + payload)
        self._sent += 1

    def _receive(self) -> tuple[MessageType, bytes]:
        magic, version, kind, length, sequence = _HEADER.unpack(self._read_exactly(_HEADER.size))
        if magic != MAGIC:
            raise ProtocolError(f"消息头的魔数是 {magic:#010x}，应为 {MAGIC:#010x}")
        if version != FORMAT_VERSION:
            raise ProtocolError(f"宿主的格式版本是 {version}，客户端是 {FORMAT_VERSION}")
        if sequence != self._received:
            raise ProtocolError(f"消息序号是 {sequence}，应为 {self._received}")
        self._received += 1
        payload = self._read_exactly(length)
        if kind == MessageType.FAULT:
            (code,) = struct.unpack_from("<i", payload, 0)
            raise HostFault(code, payload[4:].split(b"\0", 1)[0].decode("utf-8", errors="replace"))
        return MessageType(kind), payload

    def _read_exactly(self, length: int) -> bytes:
        buffer = bytearray(length)
        view = memoryview(buffer)
        filled = 0
        while filled < length:
            read = self._sock.recv_into(view[filled:])
            if read == 0:
                raise ProtocolError("宿主关了连接")
            filled += read
        return bytes(buffer)


def _parse_outcome(payload: bytes) -> Outcome:
    if len(payload) != OUTCOME_BYTES:
        raise ProtocolError(f"结局有 {len(payload)} 字节，应为 {OUTCOME_BYTES} 字节")
    head = _OUTCOME_HEAD.unpack_from(payload, 0)
    offset = _OUTCOME_HEAD.size
    (fact_count,) = struct.unpack_from("<i", payload, offset)
    offset += 4
    facts = struct.unpack_from(f"<{FACT_SLOT_COUNT * FACT_FIELD_COUNT}i", payload, offset)
    offset += 4 * FACT_SLOT_COUNT * FACT_FIELD_COUNT
    return Outcome(
        run_id=head[0],
        end_reason=EndReason(head[1]),
        hp=head[2],
        max_hp=head[3],
        steps=head[4],
        client_decisions=head[5],
        act_index=head[6],
        total_floor=head[7],
        act_floor=head[8],
        entered_second_act=bool(head[9]),
        entered_third_act=bool(head[10]),
        reached_final_boss=bool(head[11]),
        overflow_frames=head[12],
        max_entities_before_truncation=head[13],
        max_candidates_before_truncation=head[14],
        crystal_sphere_encounters=head[15],
        crystal_sphere_curses=head[16],
        elites_fought=head[17:20],
        elites_won=head[20:23],
        facts=tuple(facts[FACT_FIELD_COUNT * i : FACT_FIELD_COUNT * (i + 1)] for i in range(fact_count)),
        record_sha256=payload[offset : offset + 32],
    )


class HostListener:
    """在一个套接字路径上监听，等一个宿主连上来。用完删掉套接字文件。"""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.path.unlink(missing_ok=True)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(self.path))
        self._sock.listen(1)

    def accept(self, timeout: float | None = None) -> HostConnection:
        self._sock.settimeout(timeout)
        connection, _ = self._sock.accept()
        connection.settimeout(None)
        return HostConnection(connection)

    def close(self) -> None:
        self._sock.close()
        self.path.unlink(missing_ok=True)

    def __enter__(self) -> HostListener:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
