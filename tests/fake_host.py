"""假宿主：照宿主协议（格式版本 7）说话的夹具，不加载游戏。命令行和真宿主的 serve 相同，训练程序的主控可以直接起它。

它只对协议和计步这一层算证据：帧是编造的小帧，一局的走向按环境变量 NEOWMIND_FAKE_HOST 里的 JSON 定：

- decisions：一局有几个网络决策（默认 6）。
- autos：每个网络决策之后宿主自己走几步（默认 1）。
- crashes：一组 {"slot", "launch", "step", "phase"}。那个位置的那一次启动，在它启动以来的第 step 个模拟步上自己退出：
  phase 是 "in_flight" 时在登记了在途、还没记下完成的时候退出；是 "completed" 时在记下完成之后、发下一条消息之前退出；
  是 "stall" 时不退出，记下完成之后就停住、什么都不再发：这一步已经落账，采样端还不知道。
- crash_runs：一组局编号。打这一局的宿主回完第一个动作之后自己退出（给不计步的评测局用）。
- win_on_digit：为真时种子以数字开头的局通关，其余照旧死亡。
- floors_follow_action：为真时一个网络决策之后到了新的一层，当且仅当选的是第 1 个候选动作：同一个种子上的两局，整局
  回报随所选动作不同（镜像对的两局分得出高低）。默认是每隔一个网络决策到一层，和选的动作无关。
- replay_differs：一组局编号。replay 子命令重走这几局时报不同（退出码 10）。

按 crashes 或 crash_runs 在一局当中退出时（stall 除外），给了 --crash-record 就像真宿主那样先把这一局到那时为止的对局记录
写到那里，末尾一行是 failure 和退出码 9。一局当中等动作或额度时客户端关了连接也像真宿主那样写一份，退出码 7。

计步的局（开局消息里训练段编号不是 0）照真宿主的规矩把额度、在途标志和完成步序记进计步账本；不计步的局（评测局）
不用额度，命令行上也可以不给账本。

握手时报的主程序集哈希是 NEOWMIND_GAME_DIR 下 data_sts2_windows_x86_64/sts2.dll 的 SHA-256（没有这个文件时是全零），
和真宿主核对的是同一个文件。replay 子命令只核对对局记录和状态摘要都在，照 replay_differs 报相同或不同。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import stat
import struct
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neowmind.step_account import LedgerState, write_ledger  # noqa: E402

MAGIC = 0x484D574E
VERSION = 7
HELLO, START_RUN, STEP, ACTION, OUTCOME, FAULT, QUOTA, RECEIPT = range(1, 9)
ENTITY_LIMIT = 8
CANDIDATE_LIMIT = 4
VICTORY, DEATH, STEP_LIMIT = 1, 2, 3
PLAYER, ENEMY, HAND_CARD, OPTION = 1, 2, 5, 9


class Crash:
    """一局当中退出时写半截对局记录用的：--crash-record 给的路径，和正在打的那一局已经写下的各行（两局之间是 None）。"""

    path: str | None = None
    lines: list[str] | None = None


def crash(code: int = 9, message: str = "假宿主按配置退出") -> None:
    """宿主在一局当中出错退出：先写这一局的半截对局记录（给了路径时），再以这个退出码退出。"""
    if Crash.path and Crash.lines is not None:
        path = Path(Crash.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{line}\n" for line in [*Crash.lines, f"failure {code} {message}"]))
    os._exit(code)


def disconnected() -> None:
    """客户端在一局当中关了连接：两局之间不算（没有正在打的局，不写记录）。"""
    crash(7, "与客户端的连接出错：一局当中连接断了")


def make_fake_host(directory: Path) -> Path:
    """在 directory/host/ 下写一个起假宿主的脚本，返回它的路径。假宿主放在自己的目录里：主控每个训练段把宿主所在的
    整个目录存一份。"""
    (directory / "host").mkdir()
    script = directory / "host" / "fake-host"
    script.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).resolve()}" "$@"\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


# 编造的词表和内容表，不含游戏内容。第 i 行的编号是 i + 2。
VOCABULARY_NAMES = [
    "model:CHARACTER.IRONCLAD",
    "model:CARD.ALPHA",
    "model:CARD.BETA",
    "model:MONSTER.FOE",
    "enum:CardType.Attack",
    "event_option:SOME_EVENT.LEAVE",
]
HERO, ALPHA, BETA, FOE, ATTACK_TYPE, LEAVE = range(2, 8)


def _card(cost: int, damage: int) -> dict:
    level = {"cost": cost, "costs_x": False, "star_cost": -1, "star_costs_x": False, "keywords": [], "vars": [{"name": "Damage", "type": "DamageVar", "value": damage}]}
    return {"kind": "card", "type": ATTACK_TYPE, "pool": 0, "max_upgrade_level": 0, "gains_block": cost == 1, "tags": [], "levels": [level], "commands": ["Cmd.Hit"], "hooks": ["OnPlay"], "names": []}


CONTENT_ROWS = {ALPHA: _card(2, 6), BETA: _card(1, 9), FOE: {"kind": "monster", "min_initial_hp": 40, "max_initial_hp": 44}}
VOCABULARY = "".join(f"{name}\n" for name in VOCABULARY_NAMES).encode()
CONTENT_TABLE = "".join(json.dumps(CONTENT_ROWS.get(index + 2, {})) + "\n" for index in range(len(VOCABULARY_NAMES))).encode()


def frame(step: int, autos_before: int, ascension: int, in_combat: bool, facts: list[tuple[int, int, int]]) -> bytes:
    """一帧：玩家、一个敌人或两个选项，两个候选动作。"""
    header = [0] * 40
    entities: list[list[int]] = [[PLAYER, HERO, 0, -1, 0, 60, 80] + [0] * 13]
    candidates: list[list[int]]
    if in_combat:
        entities.append([ENEMY, FOE, 0, -1, 0, 30, 44] + [0] * 13)
        entities.append([HAND_CARD, ALPHA, 1, -1, 0, 2] + [0] * 14)
        candidates = [[2, -1, -1, 0, 0, 0, 0, 0], [1, 2, 1, 6, 0, 0, 0, 0]]
    else:
        # 两个选项的金额不同：两个候选动作打分头最后一层的输入不同，折算量 r 不是 0。
        entities.append([OPTION, LEAVE, 0, -1, 0] + [0] * 15)
        entities.append([OPTION, LEAVE, 0, -1, 0, 0, 25] + [0] * 13)
        candidates = [[7, 1, -1, 0, 0, 0, 0, 0], [7, 2, -1, 0, 0, 0, 0, 0]]
    header[0], header[1], header[2], header[7] = step, 1 if in_combat else 2, ascension, int(in_combat)
    header[21] = header[23] = len(entities)
    header[22] = header[24] = len(candidates)
    header[25], header[26] = autos_before, len(facts)
    ints = header + [value for fact in facts for value in fact] + [0] * (3 * (8 - len(facts)))
    for index in range(ENTITY_LIMIT):
        ints += entities[index] if index < len(entities) else [0] * 20
    for index in range(CANDIDATE_LIMIT):
        ints += candidates[index] if index < len(candidates) else [0] * 8
    return struct.pack(f"<{len(ints)}i", *ints)


class Channel:
    def __init__(self, path: str) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.sent = 0
        self.received = 0

    def send(self, kind: int, payload: bytes) -> None:
        self.sock.sendall(struct.pack("<IHHII", MAGIC, VERSION, kind, len(payload), self.sent) + payload)
        self.sent += 1

    def receive(self) -> tuple[int, bytes] | None:
        header = self._read(16)
        if header is None:
            return None
        magic, version, kind, length, sequence = struct.unpack("<IHHII", header)
        assert (magic, version, sequence) == (MAGIC, VERSION, self.received), "消息头不对"
        self.received += 1
        payload = self._read(length)
        assert payload is not None, "消息读到一半连接断了"
        return kind, payload

    def _read(self, length: int) -> bytes | None:
        data = b""
        while len(data) < length:
            chunk = self.sock.recv(length - len(data))
            if not chunk:
                return None
            data += chunk
        return data


class Meter:
    """宿主一侧的额度和完成记录，规矩和真宿主的一样。"""

    def __init__(self, channel: Channel, path: str, crashes: list[dict]) -> None:
        self.channel = channel
        self.path = path
        self.state = LedgerState(False, 0, 0, 0, 0, 0, 0, 0, 0)
        self.crash_at = {crash["step"]: crash["phase"] for crash in crashes}
        write_ledger(path, self.state)

    def begin_run(self, segment_id: int, launch: int, run_id: int, grant: int) -> None:
        self.state = replace(self.state, segment_id=segment_id, launch_id=launch, run_id=run_id, run_completed=0, run_registered=0, granted=self.state.granted + grant)
        write_ledger(self.path, self.state)

    def grant(self, count: int) -> None:
        self.state = replace(self.state, granted=self.state.granted + count)

    def register(self, wait: bool) -> None:
        state = self.state
        while state.granted == state.registered:
            assert wait, "回了动作却没有给额度"
            write_ledger(self.path, state)
            self.channel.send(RECEIPT, receipt(state.segment_id, state.launch_id, state.run_id, state.run_completed))
            reply = self.channel.receive()
            if reply is None:
                disconnected()
            kind, payload = reply
            assert kind == QUOTA, "等额度时收到了别的消息"
            self.grant(struct.unpack_from("<i", payload)[0])
            state = self.state
        self.state = replace(state, in_flight=True, registered=state.registered + 1, run_registered=state.run_registered + 1)
        write_ledger(self.path, self.state)
        if self.crash_at.get(self.state.registered) == "in_flight":
            crash()

    def complete(self) -> None:
        state = self.state
        if not state.in_flight:
            return
        self.state = replace(state, in_flight=False, completed=state.completed + 1, run_completed=state.run_completed + 1)
        write_ledger(self.path, self.state)
        phase = self.crash_at.get(self.state.completed)
        if phase == "completed":
            crash()
        if phase == "stall":
            time.sleep(3600)


def main_assembly_sha256() -> bytes:
    path = Path(os.environ.get("NEOWMIND_GAME_DIR", "/nonexistent"), "data_sts2_windows_x86_64", "sts2.dll")
    return hashlib.sha256(path.read_bytes()).digest() if path.is_file() else bytes(32)


def hello() -> bytes:
    fixed = struct.pack("<8i", ENTITY_LIMIT, CANDIDATE_LIMIT, 40, 20, 8, 8, len(VOCABULARY_NAMES) + 2, 4)
    fixed += struct.pack("<4i", 2, 6, 7, 8) + struct.pack("<4i", 4, 1, 1, 0)
    fixed += hashlib.sha256(VOCABULARY).digest() + hashlib.sha256(CONTENT_TABLE).digest() + main_assembly_sha256() + bytes(64)
    fixed += struct.pack("<2i", len(VOCABULARY), len(CONTENT_TABLE))
    fixed += b"zhs".ljust(8, b"\0") + b"fake".ljust(16, b"\0") + b"0".ljust(16, b"\0") + b"fake-profile".ljust(48, b"\0")
    return fixed.ljust(384, b"\0") + VOCABULARY + CONTENT_TABLE


def receipt(segment_id: int, launch: int, run_id: int, completed: int) -> bytes:
    """完成回执的载荷。"""
    return struct.pack("<QQQii16x", segment_id, launch, run_id, completed, 0)


def outcome(run_id: int, reason: int, steps: int, client_decisions: int, facts: list[tuple[int, int, int]], record: bytes) -> bytes:
    """结局的载荷。"""
    head = [reason, 0, 80, steps, client_decisions, 0, client_decisions, client_decisions, 0, 0, 0, 0, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0]
    payload = struct.pack("<Q22i", run_id, *head) + struct.pack("<i", len(facts))
    payload += struct.pack("<24i", *[value for fact in facts for value in fact], *[0] * (24 - 3 * len(facts)))
    return (payload + hashlib.sha256(record).digest()).ljust(256, b"\0")


class Uncounted:
    """不计步的局：不用额度，不记账本。"""

    def begin_run(self, segment_id: int, launch: int, run_id: int, grant: int) -> None:
        assert grant == 0 and launch == 0, "不计步的局带了额度或启动编号"

    def grant(self, count: int) -> None:
        assert count == 0, "不计步的局收到了额度"

    def register(self, wait: bool) -> None:
        pass

    def complete(self) -> None:
        pass


def play(channel: Channel, meter: Meter | None, start: bytes, config: dict, directories: dict[str, str | None]) -> None:
    seed, ascension, _character, step_limit, run_id, grant, segment_id, launch = struct.unpack("<16s3i4xQi4xQQ", start)
    if segment_id:
        assert meter is not None, "计步的局要有账本"
    else:
        meter = Uncounted()
    meter.begin_run(segment_id, launch, run_id, grant)
    seed = seed.rstrip(b"\0").decode()
    steps = 0
    answered = 0
    autos_before = 0
    facts: list[tuple[int, int, int]] = [(1, 0, 1)]
    reason = VICTORY if config.get("win_on_digit") and seed[0].isdigit() else DEATH
    # 对局记录照真宿主的格式：开头几行，然后一步一行（步序、谁走的、候选个数、选的第几个、帧的哈希、描述），最后是结局。
    lines = ["neowmind-run-record 1", f"seed {seed}", f"ascension {ascension}", f"step_limit {step_limit}"]
    Crash.lines = lines

    def record_step(kind: str, candidates: int, chosen: int) -> None:
        lines.append(f"step {steps} {kind} {candidates} {chosen} {hashlib.sha256(f'{seed} {ascension} {steps}'.encode()).hexdigest()} fake")

    for decision in range(config.get("decisions", 6)):
        meter.complete()
        if steps >= step_limit:
            reason = STEP_LIMIT
            break
        channel.send(STEP, frame(steps, autos_before, ascension, decision % 3 != 2, facts))
        reply = channel.receive()
        if reply is None:
            disconnected()
        kind, payload = reply
        candidate, step, more = struct.unpack_from("<3i", payload)
        assert kind == ACTION and step == steps and 0 <= candidate < 2, "动作不合协议"
        if run_id in config.get("crash_runs", ()):
            crash()
        meter.grant(more)
        meter.register(wait=False)
        record_step("client", 2, candidate)
        steps += 1
        answered += 1
        if config.get("floors_follow_action"):
            facts = [(1, 0, decision + 2)] if candidate == 1 else []
        else:
            facts = [(1, 0, decision + 2)] if decision % 2 else []
        autos_before = 0
        for _ in range(config.get("autos", 1)):
            meter.complete()
            if steps >= step_limit:
                break
            meter.register(wait=True)
            record_step("auto", 1, 0)
            steps += 1
            autos_before += 1
    meter.complete()
    name = f"run-{run_id:016x}"
    lines.append(f"outcome steps={steps}")
    record = "".join(f"{line}\n" for line in lines).encode()
    if directories["record"]:
        Path(directories["record"], name + ".record").write_bytes(record)
    if directories["state"]:
        Path(directories["state"], name + ".states").write_bytes(b"fake-room-states\n")
    Crash.lines = None
    channel.send(OUTCOME, outcome(run_id, reason, steps, answered, facts, record))


def replay(options: dict[str, str], config: dict) -> int:
    record, states = Path(options["--record"]), Path(options["--states"])
    identifier = int(re.search(r"run-([0-9a-f]{16})\.record$", record.name).group(1), 16)
    if not states.is_file() or identifier in config.get("replay_differs", ()):
        print("重走生成的记录与原记录不是逐字节相同。", file=sys.stderr)
        return 10
    print(f"replay_identical record_sha256={hashlib.sha256(record.read_bytes()).hexdigest()} room_states_identical rooms=1")
    return 0


def main(argv: list[str]) -> int:
    options = dict(zip(argv[1::2], argv[2::2]))
    config = json.loads(os.environ.get("NEOWMIND_FAKE_HOST", "{}"))
    if argv[0] == "replay":
        return replay(options, config)
    assert argv[0] == "serve", "假宿主只有 serve 和 replay"
    slot = int(re.search(r"host-(\d+)\.sock$", options["--socket"]).group(1))
    for key in ("--record-dir", "--state-dir"):
        if key in options:
            os.makedirs(options[key], exist_ok=True)
    channel = Channel(options["--socket"])
    Crash.path = options.get("--crash-record")
    meter = None
    if "--ledger" in options:
        # 真宿主一启动就建账本，然后才握手。
        launch = int(re.search(r"launch-(\d+)\.ledger$", options["--ledger"]).group(1))
        crashes = [crash for crash in config.get("crashes", []) if (crash["slot"], crash["launch"]) == (slot, launch)]
        meter = Meter(channel, options["--ledger"], crashes)
    channel.send(HELLO, hello())
    directories = {"record": options.get("--record-dir"), "state": options.get("--state-dir")}
    while (message := channel.receive()) is not None:
        kind, payload = message
        assert kind == START_RUN, "两局之间只接受开局"
        play(channel, meter, payload, config, directories)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
