"""宿主协议的客户端：对着手工按布局拼出来的字节测，再对着真的宿主进程跑一遍。"""

import hashlib
import os
import socket
import struct
from pathlib import Path

import pytest

from neowmind import host_protocol as protocol
from neowmind.random_runs import generate_seeds, run_batch

REPO_ROOT = Path(__file__).resolve().parents[1]
HOST_BINARY = REPO_ROOT / "host" / "NeowMind.Host" / "bin" / "Release" / "net9.0" / "linux-x64" / "neowmind-host"

ENTITY_LIMIT = 4
CANDIDATE_LIMIT = 3
VOCABULARY = b"model:CHARACTER.IRONCLAD\nenum:IntentType.Attack\n"
CONTENT_TABLE = b"{}\n{}\n"


def message(kind: int, sequence: int, payload: bytes) -> bytes:
    """一条消息：16 字节的头（魔数、格式版本、种类、载荷长度、序号）加载荷。"""
    return struct.pack("<IHHII", 0x484D574E, protocol.FORMAT_VERSION, kind, len(payload), sequence) + payload


def hello_payload(*, global_fields: int = 40, vocabulary: bytes = VOCABULARY) -> bytes:
    fixed = struct.pack("<8i", ENTITY_LIMIT, CANDIDATE_LIMIT, global_fields, 20, 8, 8, 4, 4)
    fixed += struct.pack("<4i", 2, 3, 4, 4) + struct.pack("<4i", 1, 1, 0, 0)
    fixed += hashlib.sha256(VOCABULARY).digest() + hashlib.sha256(CONTENT_TABLE).digest()
    fixed += bytes([3]) * 32 + bytes([4]) * 32 + bytes([5]) * 32
    fixed += struct.pack("<2i", len(vocabulary), len(CONTENT_TABLE))
    fixed += b"zhs".ljust(8, b"\0") + b"v0.111.1".ljust(16, b"\0") + b"26655341".ljust(16, b"\0")
    fixed += b"full-unlock-v0.111.1-r1".ljust(48, b"\0")
    return fixed.ljust(384, b"\0") + vocabulary + CONTENT_TABLE


def connect(hello: bytes) -> tuple[protocol.HostConnection, socket.socket]:
    """一条握过手的连接，和扮宿主的那一头。"""
    client, host = socket.socketpair()
    host.sendall(message(protocol.MessageType.HELLO, 0, hello))
    return protocol.HostConnection(client), host


def read_message(host: socket.socket) -> tuple[int, int, bytes]:
    magic, version, kind, length, sequence = struct.unpack("<IHHII", host.recv(16, socket.MSG_WAITALL))
    assert (magic, version) == (0x484D574E, protocol.FORMAT_VERSION)
    return kind, sequence, host.recv(length, socket.MSG_WAITALL)


def test_handshake_carries_limits_hashes_and_both_tables():
    connection, _host = connect(hello_payload())
    hello = connection.hello
    assert (hello.entity_limit, hello.candidate_limit, hello.vocabulary_size) == (ENTITY_LIMIT, CANDIDATE_LIMIT, 4)
    assert hello.namespace_first_ids == (2, 3, 4, 4)
    assert hello.namespace_counts == (1, 1, 0, 0)
    assert hello.vocabulary_sha256 == hashlib.sha256(VOCABULARY).digest()
    assert hello.main_assembly_sha256 == bytes([3]) * 32
    assert hello.profile_manifest_sha256 == bytes([5]) * 32
    assert (hello.language, hello.game_version, hello.steam_build_id) == ("zhs", "v0.111.1", "26655341")
    assert hello.profile_name == "full-unlock-v0.111.1-r1"
    assert hello.vocabulary_names() == ["<padding>", "<unknown>", "model:CHARACTER.IRONCLAD", "enum:IntentType.Attack"]
    assert hello.content_table == CONTENT_TABLE


def test_handshake_with_other_field_counts_is_refused():
    with pytest.raises(protocol.ProtocolError, match="字段数"):
        connect(hello_payload(global_fields=41))


def test_handshake_whose_vocabulary_does_not_match_its_hash_is_refused():
    with pytest.raises(protocol.ProtocolError, match="词表哈希"):
        connect(hello_payload(vocabulary=VOCABULARY.replace(b"Attack", b"Defend")))


def test_start_run_and_action_use_the_fixed_layouts():
    connection, host = connect(hello_payload())
    connection.start_run("YJEEMT76YSMP", ascension=10, character=2, step_limit=5000, run_id=0x1122334455667788)
    connection.act(step=41, candidate=3)

    kind, sequence, payload = read_message(host)
    assert (kind, sequence, len(payload)) == (protocol.MessageType.START_RUN, 0, 64)
    assert payload[:16] == b"YJEEMT76YSMP\0\0\0\0"
    assert struct.unpack_from("<3i", payload, 16) == (10, 2, 5000)
    assert struct.unpack_from("<Q", payload, 32) == (0x1122334455667788,)
    assert payload[40:] == bytes(24)

    kind, sequence, payload = read_message(host)
    assert (kind, sequence, len(payload)) == (protocol.MessageType.ACTION, 1, 16)
    assert struct.unpack_from("<2i", payload, 0) == (3, 41)


def test_frame_is_split_into_globals_facts_entities_and_candidates():
    connection, host = connect(hello_payload())
    header = [0] * 40
    header[0], header[1], header[21], header[22], header[26] = 7, 1, 2, 1, 1
    facts = [1, 0, 3] + [0] * 21
    entities = [1, 2, 0, -1, 0] + [80, 80, 99, 3, protocol.ABSENT] + [0] * 10
    entities += [5, 3, 1, -1, 0] + [-1] + [0] * 14
    entities += [0] * 40
    candidates = [1, 1, -1, protocol.ABSENT, 0, 0, 0, 0] + [0] * 16
    host.sendall(message(protocol.MessageType.STEP, 1, struct.pack(f"<{40 + 24 + 80 + 24}i", *header, *facts, *entities, *candidates)))

    step = connection.receive()

    assert isinstance(step, protocol.Step)
    assert step.step == 7
    assert step.facts == ((1, 0, 3),)
    assert len(step.entities) == 2
    assert step.entities[0][:5] == (1, 2, 0, -1, 0)
    # 数值是原始值：哨兵值 -1 和"没有值"都原样到手。
    assert step.entities[0][9] == protocol.ABSENT
    assert step.entities[1][5] == -1
    assert step.candidates == ((1, 1, -1, protocol.ABSENT, 0, 0, 0, 0),)


def test_outcome_fields_are_read_from_their_offsets():
    connection, host = connect(hello_payload())
    head = [3, 36, 80, 20, 17, 0, 2, 2, 0, 1, 0, 1, 74, 6, 2, 1, 1, 2, 3, 1, 1, 0]
    payload = struct.pack("<Q22i", 77, *head) + struct.pack("<i", 1) + struct.pack("<24i", 1, 0, 2, *[0] * 21) + bytes(range(32))
    host.sendall(message(protocol.MessageType.OUTCOME, 1, payload.ljust(256, b"\0")))

    outcome = connection.receive()

    assert isinstance(outcome, protocol.Outcome)
    assert (outcome.run_id, outcome.end_reason) == (77, protocol.EndReason.STEP_LIMIT)
    assert (outcome.hp, outcome.max_hp, outcome.steps, outcome.client_decisions) == (36, 80, 20, 17)
    assert (outcome.crystal_sphere_encounters, outcome.crystal_sphere_curses) == (2, 1)
    assert (outcome.entered_second_act, outcome.entered_third_act, outcome.reached_final_boss) == (False, True, False)
    assert (outcome.overflow_frames, outcome.max_entities_before_truncation, outcome.max_candidates_before_truncation) == (1, 74, 6)
    assert (outcome.elites_fought, outcome.elites_won) == ((1, 2, 3), (1, 1, 0))
    assert outcome.facts == ((1, 0, 2),)
    assert outcome.record_sha256 == bytes(range(32))


def test_fault_from_host_is_raised_with_its_reason():
    connection, host = connect(hello_payload())
    host.sendall(message(protocol.MessageType.FAULT, 1, (struct.pack("<i", 1) + "格式容量不足".encode()).ljust(256, b"\0")))

    with pytest.raises(protocol.HostFault) as raised:
        connection.receive()

    assert raised.value.code == 1
    assert raised.value.message == "格式容量不足"


def test_out_of_order_message_is_refused():
    connection, host = connect(hello_payload())
    host.sendall(message(protocol.MessageType.STEP, 5, bytes(4 * 168)))

    with pytest.raises(protocol.ProtocolError, match="序号"):
        connection.receive()


def test_generated_seeds_depend_only_on_the_batch_seed():
    seeds = generate_seeds(5, batch_seed=3)
    assert seeds == generate_seeds(5, batch_seed=3)
    assert seeds != generate_seeds(5, batch_seed=4)
    assert all(len(seed) == 12 and set(seed) <= set("0123456789ABCDEFGHJKLMNPQRSTUVWXYZ") for seed in seeds)


@pytest.mark.skipif(
    "NEOWMIND_GAME_DIR" not in os.environ or not HOST_BINARY.exists(),
    reason="要有构建好的宿主和 NEOWMIND_GAME_DIR 指向的固定版本副本",
)
def test_random_policy_plays_through_the_real_host_and_repeats_exactly(tmp_path):
    runs = [("YJEEMT76YSMP", 0), ("YJEEMT76YSMP", 10)]

    def play(name: str) -> list[protocol.Outcome]:
        command = [str(HOST_BINARY), "serve", "--record-dir", str(tmp_path / name)]
        return [outcome for *_, outcome in run_batch(command, runs, character="CHARACTER.IRONCLAD", step_limit=5000, policy_seed=7)]

    first = play("a")
    second = play("b")

    assert [outcome.end_reason for outcome in first] and all(
        outcome.end_reason in (protocol.EndReason.VICTORY, protocol.EndReason.DEATH, protocol.EndReason.STEP_LIMIT) for outcome in first
    )
    assert all(0 < outcome.client_decisions <= outcome.steps for outcome in first)
    # 同样的种子、进阶和策略随机数，两个宿主进程各打一遍，对局记录逐字节相同。
    assert [outcome.record_sha256 for outcome in first] == [outcome.record_sha256 for outcome in second]
    for run_id, outcome in enumerate(first):
        record = (tmp_path / "a" / f"run-{run_id:016x}.record").read_bytes()
        assert hashlib.sha256(record).digest() == outcome.record_sha256
