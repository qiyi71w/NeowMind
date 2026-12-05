"""对拍比对程序：拿一份对拍记录，让宿主照记录重走，逐点比两边的规则状态。

输出"通过"，或第一处不一致的位置：哪个比对点（时点、动作序号、阶段）、哪个字段、两边各是什么。
做法和不比的字段见 docs/host-design.md 的"实机对拍"一节。宿主要用的环境变量（固定版本副本的位置）从当前环境继承。
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import subprocess
import sys
import tempfile
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cmp_to_key
from pathlib import Path
from typing import Any

EVENTS_FILE = "events.jsonl.gz"
RECORDER_MOD_ID = "NeowMindRecorder"

# 按出现先后逐个对齐的比对点。两边都由同一份采集代码在同样的时点写出。
ORDERED_KINDS = frozenset(
    {
        "capture",
        "decision",
        "action_resumed",
        "event_option",
        "choice_request",
        "rewards_offered",
        "reward_select",
        "reward_skip",
        "rest_option",
        "treasure_pick",
        "act_ready",
        "merchant_purchase",
        "merchant_card_removal",
        "minigame_started",
        "minigame_tool",
        "minigame_click",
        "minigame_rewards",
    }
)

# 按动作编号对齐的事件。玩家在动画播放时点下的动作，实机上进队列的时刻取决于界面，所以不按先后比，按编号比内容。
ACTION_KINDS = frozenset({"action_enqueued", "action_executed"})

# 宿主停下的地方是下一个决策点；记录里在玩家下一个输入之前、摆出这个决策的事件不算宿主缺的。
OFFER_KINDS = frozenset({"rewards_offered", "choice_request"})

# 选牌时摆出的牌（choice_offer）按先后逐个对位比：实机上它与比对点的先后取决于界面，不跟比对点一起排。
# 记录方的由选牌界面的 choice_options 得来，宿主方的是游戏交给选择器的选项。
# 选牌结果（choice_result）是玩家的输入本身，宿主照它作答；选择编号在每个比对点的 nextChoiceIds 里比。
CHOICE_OFFER = "choice_offer"

# 报告覆盖时逐项列出的决策场合；没碰到的写成"仍未验证"。
OCCASION_KINDS = (
    "decision",
    "event_option",
    "choice_request",
    "rewards_offered",
    "reward_select",
    "reward_skip",
    "rest_option",
    "treasure_pick",
    "act_ready",
    "merchant_purchase",
    "merchant_card_removal",
    "minigame_started",
    "minigame_tool",
    "minigame_click",
    "minigame_rewards",
)

# 每个比对点必须有的字段（路径用 / 分隔）。两边都漏采也是未通过，不当成"两边相同"。
REQUIRED_CAPTURE_FIELDS = ("in_combat", "location", "net_state", "extra/players")
REQUIRED_COMBAT_FIELDS = ("extra/combat", "extra/creatures", "extra/monsters", "extra/powers", "extra/history", "extra/action_queues")
REQUIRED_OUT_OF_COMBAT_FIELDS = ("run_save",)

# 划定一局有效范围的事件：从它起不再比。
WINDOW_END_KINDS = {
    "debug_command": "用过调试命令",
    "main_menu": "退到主菜单",
    "abandon": "放弃这一局",
    "run_cleanup": "这一局被清理（关掉了游戏）",
}

# 不比的字段。键是字段名，值是不比的理由（都不是规则状态）。只在下面写明的位置上不比。
RUN_SAVE_EXCLUDED = {
    "save_time": "存档时刻，墙钟时间",
    "start_time": "开局时刻，墙钟时间",
    "run_time": "已用时间，墙钟时间",
    "win_time": "打赢最终 Boss 时的已用时间，墙钟时间",
    "map_drawings": "玩家在地图上的涂鸦，只是界面上的笔迹",
}
ENVELOPE_EXCLUDED = {
    "seq": "事件在各自那一侧流里的序号",
    "ms": "游戏启动以来的毫秒数，只表示先后和用时",
    "run": "这次启动里的第几局（宿主一侧只有一局）",
}
MAP_OPTION_EXCLUDED = {"node": "地图界面上节点的类型，宿主没有界面"}
HISTORY_STATS_EXCLUDED = {
    "current_gold": "对局历史里离开这个地图点时的金币快照，只给对局历史界面和统计用，规则不读",
    "current_hp": "对局历史里离开这个地图点时的生命快照，同上",
    "max_hp": "对局历史里离开这个地图点时的最大生命快照，同上",
}

# 任何位置都不比的字段。
DROPPED_KEYS = {"_previewValue": "数值变量的预览值：画牌面和说明文字时算的，只给文字格式化用，规则结算不读"}

# 按需算出、缓存下来的值：第一次读时才算，读没读过取决于界面画过什么。一边还没算（null）时不比，两边都算了照比。
LAZY_CACHE_FIELDS = {
    "_pool": "卡所属卡池，第一次读时从模型库查",
    "_titleLocString": "卡名的本地化串",
    "_cachedAnimationName": "怪物意图的动画名，只给界面用",
    "_resolvedBigIconPath": "能力和遗物的大图标路径，只给界面用",
    "_dialogueSet": "先古之民的对白，只给界面用",
}
# 卡的星费：第一次读时从模型拷来并置标志（_starCostSet）。一边标志还没置时这两项都不比。
STAR_COST_FLAG, STAR_COST_VALUE = "_starCostSet", "_baseStarCost"
# 卡的费用对象：第一次读费用时按模型的费用新建（规则改费时也会直接换一个）。一边还没建（null）时，
# 另一边要是刚建出来的样子才算相同，见 _fresh_energy_cost。
ENERGY_COST = "_energyCost"

# 指向玩家的这几个键：值是玩家的网络编号，单人局里就是平台账号 ID。按"是不是本地玩家"比，不比数值。
PLAYER_ID_KEYS = frozenset({"net_id", "playerId", "$player", "owner", "player", "targetPlayerId", "mutableCardOwner"})
LOCAL_PLAYER = "<本地玩家>"

# 游戏的模型在文字说明里带进程内的对象哈希（例如校验时点的说明 "CARD.BASH (1599201)"），不是规则状态。
OBJECT_HASH = re.compile(r"(\b[A-Z_]+\.[A-Z0-9_]+) \(\d+\)")


class RecordError(Exception):
    """记录不能比：不是同一份游戏、局不算、记录本身有缺。"""


@dataclass
class Window:
    """一局里拿去比的范围：序号小于 until_seq 的事件。"""

    until_seq: int
    reason: str


@dataclass
class Mismatch:
    """一处不一致。"""

    what: str
    record_seq: int | None = None
    host_seq: int | None = None
    point: str | None = None
    action_id: int | None = None
    phase: str | None = None
    path: str | None = None
    record: Any = None
    host: Any = None

    def describe(self) -> str:
        lines = [f"不一致：{self.what}"]
        if self.point is not None:
            lines.append(f"  比对点：{self.point}")
        if self.action_id is not None:
            lines.append(f"  动作序号：{self.action_id}")
        if self.phase is not None:
            lines.append(f"  阶段：{self.phase}")
        sides = [f"记录第 {self.record_seq} 号事件" if self.record_seq is not None else None, f"宿主第 {self.host_seq} 号事件" if self.host_seq is not None else None]
        lines.append("  " + "，".join(side for side in sides if side))
        if self.path is not None:
            lines.append(f"  字段：{self.path}")
            lines.append(f"  记录：{_short(self.record)}")
            lines.append(f"  宿主：{_short(self.host)}")
        return "\n".join(lines)


@dataclass
class Result:
    """一次比对的结论。"""

    passed: bool
    window: Window
    host_end: dict[str, Any]
    compared: dict[str, int] = field(default_factory=dict)
    actions: int = 0
    coverage: dict[str, dict[str, int]] = field(default_factory=dict)
    aligned: list[tuple[int, int]] = field(default_factory=list)
    uncovered: list[str] = field(default_factory=list)
    beyond: list[str] = field(default_factory=list)
    mismatch: Mismatch | None = None

    def count(self, event: dict[str, Any], side: Side) -> None:
        self.compared[event["kind"]] = self.compared.get(event["kind"], 0) + 1
        if event["kind"] == CHOICE_OFFER:
            return
        room = self.coverage.setdefault(side.room(event), {})
        label = occasion_label(event)
        room[label] = room.get(label, 0) + 1

    def describe(self) -> str:
        counts = "、".join(f"{kind} {n}" for kind, n in sorted(self.compared.items()))
        coverage = "；".join(f"{room}：" + "、".join(f"{label} {n}" for label, n in labels.items()) for room, labels in self.coverage.items())
        lines = [
            f"比到：{self.host_end.get('reason')}（记录第 {self.cut_seq()} 号事件之前；有效范围到第 {self.window.until_seq} 号，{self.window.reason}）",
            f"对齐的比对点：{counts or '无'}；按编号比的动作事件 {self.actions} 个",
            f"覆盖：{coverage or '无'}",
        ]
        unseen = [kind for kind in OCCASION_KINDS if kind not in self.compared]
        if unseen:
            lines.append(f"这次没碰到、仍未验证的场合：{'、'.join(unseen)}")
        if self.uncovered:
            lines.append(f"宿主停下之后、玩家下一个输入之前，记录里没比的：{'、'.join(self.uncovered)}")
        if self.beyond:
            lines.append(f"记录的有效范围之后宿主接着走的，没比：{'、'.join(self.beyond)}")
        body = "\n".join(lines)
        if self.mismatch is not None:
            return f"未通过\n{body}\n{self.mismatch.describe()}"
        return f"通过\n{body}"

    def cut_seq(self) -> int:
        return cut_of(self.window, self.host_end)

    def last_aligned(self) -> tuple[int, int]:
        """最后一对对上的比对点（记录序号，宿主序号）。"""
        return self.aligned[-1] if self.aligned else (-1, -1)

    def after_window(self, host_event: dict[str, Any]) -> bool:
        """宿主一侧的这个事件在记录的有效范围之后：宿主用完了记录里的输入、在走到下一个决策点之前接着结算，
        而记录在这之前已经因为退出、调试命令或者断掉而停了。"""
        return self.host_end.get("reason") == "record_end" and host_event["seq"] > self.last_aligned()[1]


def read_events(path: Path) -> list[dict[str, Any]]:
    """读一个事件流：对拍记录（gzip，记录 mod 从不写结尾，读到最后一个刷新点）或宿主一侧的比对输入（纯文本）。

    不完整的最后一行（写的时候进程被关掉）不要。
    """
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw)
    complete, _, _ = raw.rpartition(b"\n")
    return [json.loads(line) for line in complete.split(b"\n") if line]


def write_record_events(path: Path, events: Iterable[dict[str, Any]]) -> None:
    """把事件流写成记录 mod 的格式（gzip 的 JSON Lines）。造变体时用。"""
    with gzip.open(path, "wb") as out:
        for event in events:
            out.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")


def window_of(events: list[dict[str, Any]]) -> Window:
    """第 0 局里拿去比的范围；局不算时报 RecordError。"""
    started = next((e for e in events if e["kind"] == "run_started" and e.get("run") == 0), None)
    if started is None:
        raise RecordError("记录里第 0 局没有开局（run_started）。")
    if started.get("from_save"):
        raise RecordError("第 0 局是从存档继续的，整局不算。")
    loaded = started.get("loaded_mods")
    if loaded != [RECORDER_MOD_ID]:
        raise RecordError(f"开局时加载的 mod 是 {loaded}，不止记录 mod，整局不算。")
    for event in events:
        if event["seq"] <= started["seq"]:
            continue
        kind = event["kind"]
        if kind in WINDOW_END_KINDS:
            return Window(event["seq"], f"第 {event['seq']} 号事件{WINDOW_END_KINDS[kind]}")
        if event.get("run", 0) != 0:
            return Window(event["seq"], f"第 {event['seq']} 号事件起是下一局")
        if kind == "recorder_error":
            raise RecordError(f"记录 mod 在第 {event['seq']} 号事件出错（{event.get('where')}），记录可能缺东西，要修记录 mod 后重录。")
    last = events[-1]["seq"]
    return Window(last + 1, f"记录在第 {last} 号事件之后就断了，没有退出事件")


def check_identity(record: list[dict[str, Any]], host_head: dict[str, Any]) -> None:
    """记录与宿主加载的游戏、档案要相同，否则拒绝比。"""
    launch = next((e for e in record if e["kind"] == "launch"), None)
    if launch is None:
        raise RecordError("记录里没有 launch 事件。")
    game, host_game = launch["game"], host_head["game"]
    for key, name in (("version", "游戏版本"), ("main_assembly_sha256", "主程序集 SHA-256")):
        if game.get(key) != host_game.get(key):
            raise RecordError(f"{name}不同，拒绝比：记录 {game.get(key)}，宿主 {host_game.get(key)}。")
    expected = {entry["path"].removeprefix("default/1/"): entry["sha256"] for entry in launch["profile_copy"]}
    if expected != host_head.get("profile_sha256"):
        raise RecordError("宿主载入的档案与记录开局时的档案不同。")


def cut_of(window: Window, host_end: dict[str, Any]) -> int:
    """记录里拿去比的事件：序号小于它的。宿主停在了记录的某个输入之前时，比到那个输入为止。"""
    next_seq = host_end.get("next_record_seq")
    return window.until_seq if next_seq is None else min(window.until_seq, next_seq)


@dataclass
class Side:
    """一边的事件流：本地玩家的编号；每个事件之前最后执行完的动作；每个事件所在的位置（它自己或此前最近一个带位置的事件）
    和战斗状态（它自己或此前最近一个带联机快照的比对点）。"""

    local_player: int | None
    last_executed: dict[int, int | None]
    context: dict[int, dict[str, Any] | None]
    state: dict[int, dict[str, Any] | None]

    @classmethod
    def of(cls, events: list[dict[str, Any]]) -> Side:
        last: int | None = None
        latest: dict[str, Any] | None = None
        latest_state: dict[str, Any] | None = None
        before: dict[int, int | None] = {}
        context: dict[int, dict[str, Any] | None] = {}
        state: dict[int, dict[str, Any] | None] = {}
        for event in events:
            before[event["seq"]] = last
            if "location" in event:
                latest = event
            if "net_state" in event:
                latest_state = event
            context[event["seq"]] = latest
            state[event["seq"]] = latest_state
            if event["kind"] == "action_executed":
                last = event["action"]["id"]
        return cls(local_player_id(events), before, context, state)

    def action_id(self, event: dict[str, Any]) -> int | None:
        """动作序号：时点所在的动作；时点不在某个动作上时（回合阶段、存档），是此前最后执行完的动作。"""
        if "action" in event:
            return event["action"].get("id")
        point = event.get("point") or {}
        if point.get("action_id") is not None:
            return point["action_id"]
        return self.last_executed.get(event["seq"])

    def where(self, event: dict[str, Any]) -> dict[str, Any] | None:
        return event if "location" in event else self.context.get(event["seq"])

    def room(self, event: dict[str, Any]) -> str:
        where = self.where(event)
        return (where["location"].get("room") if where else None) or "（不在房间里）"

    def locate(self, event: dict[str, Any]) -> dict[str, Any]:
        where = self.where(event)
        return {"point": point_name(event), "action_id": self.action_id(event), "phase": phase_of(where, self.state.get(event["seq"])) if where else None}


def compare(record: list[dict[str, Any]], host: list[dict[str, Any]]) -> Result:
    """逐点比对一份对拍记录和宿主照它重走时的比对输入。"""
    window = window_of(record)
    host_head = next((e for e in host if e["kind"] == "host_lockstep"), None)
    if host_head is None:
        raise RecordError("宿主一侧的比对输入没有开头（host_lockstep）。")
    check_identity(record, host_head)
    if host_head.get("until_seq") != window.until_seq:
        raise RecordError(f"宿主重走用的有效范围到第 {host_head.get('until_seq')} 号事件，记录的有效范围到第 {window.until_seq} 号。")
    host_end = next((e for e in host if e["kind"] == "host_end"), None)
    if host_end is None:
        host_end = {"reason": "failure", "message": "宿主一侧的比对输入没有结尾（host_end），宿主没有正常收尾。", "next_record_seq": None}

    in_window = [e for e in record if e.get("run") == 0 and e["seq"] < cut_of(window, host_end)]
    sides = (Side.of(in_window), Side.of(host))
    result = Result(passed=False, window=window, host_end=host_end)
    record_offers = offers_of(in_window)
    # 宿主在照记录作答时才写下摆出的牌；作答之前停下的（玩家选定在比的范围之外），那次摆出的牌不算宿主缺的。
    results = [e["seq"] for e in in_window if e["kind"] == "choice_result"]
    unanswered = {o["seq"] for o in record_offers if not any(seq > o["seq"] for seq in results)}
    # 比对点先比：后面几项用它对上的位置判断宿主多出来的事件是不是在有效范围之后。
    found = [compare_ordered(of_kinds(in_window, ORDERED_KINDS), of_kinds(host, ORDERED_KINDS), sides, result)]
    found += compare_actions(of_kinds(in_window, ACTION_KINDS), of_kinds(host, ACTION_KINDS), sides, result)
    found.append(compare_offers(record_offers, of_kinds(host, {CHOICE_OFFER}), sides, result, unanswered))
    mismatches = [m for m in found if m is not None]
    if mismatches:
        result.mismatch = min(mismatches, key=cmp_to_key(lambda a, b: earlier(a, b, result)))
    elif host_end.get("reason") == "failure":
        result.mismatch = Mismatch(what=f"宿主没能照记录走下去：{host_end.get('message')}", record_seq=host_end.get("next_record_seq"))
    result.passed = result.mismatch is None
    return result


def of_kinds(events: list[dict[str, Any]], kinds: Iterable[str]) -> list[dict[str, Any]]:
    return [e for e in events if e["kind"] in kinds]


def earlier(a: Mismatch, b: Mismatch, result: Result) -> int:
    """两处不一致哪个先发生：都有记录序号就比记录序号，都有宿主序号就比宿主序号；
    一个只有记录序号、一个只有宿主序号时，宿主一侧的按它之前最后对上的比对点换成记录里的位置。"""
    if a.record_seq is not None and b.record_seq is not None:
        return a.record_seq - b.record_seq
    if a.host_seq is not None and b.host_seq is not None:
        return a.host_seq - b.host_seq

    def position(m: Mismatch) -> float:
        if m.record_seq is not None:
            return m.record_seq
        before = [rec for rec, hst in result.aligned if hst < (m.host_seq or 0)]
        return (before[-1] if before else -1) + 0.5

    difference = position(a) - position(b)
    return (difference > 0) - (difference < 0)


def compare_ordered(record: list[dict[str, Any]], host: list[dict[str, Any]], sides: tuple[Side, Side], result: Result) -> Mismatch | None:
    """比对点按先后逐个对齐：缺失、重复、错位都在第一处报出来，不拿后面相同的状态补过。
    每对比对点之前最后执行完的动作也要相同，动作执行的先后不能跨过比对点错开。"""
    record_side, host_side = sides
    for index, rec in enumerate(record):
        if index >= len(host):
            remaining = record[index:]
            if all(e["kind"] in OFFER_KINDS for e in remaining):
                result.uncovered += [f"第 {e['seq']} 号 {e['kind']}" for e in remaining]
                return None
            missing = next(e for e in remaining if e["kind"] not in OFFER_KINDS)
            return Mismatch(what="宿主少了这个比对点（宿主在它之前就停下了）", record_seq=missing["seq"], **record_side.locate(missing))
        hst = host[index]
        if alignment_key(rec) != alignment_key(hst):
            return misaligned(record, host, index, sides)
        where = record_side.locate(rec)
        missing_field = required_missing(rec, hst, where)
        if missing_field is not None:
            return missing_field
        record_last, host_last = record_side.last_executed.get(rec["seq"]), host_side.last_executed.get(hst["seq"])
        if record_last != host_last:
            return Mismatch(
                what=f"动作执行的先后与比对点错开：这个比对点之前最后执行完的动作，记录是 {record_last}，宿主是 {host_last}",
                record_seq=rec["seq"],
                host_seq=hst["seq"],
                **where,
            )
        difference = first_difference(normalize(rec, record_side.local_player), normalize(hst, host_side.local_player))
        if difference is not None:
            return field_mismatch(difference, rec, hst, where)
        result.aligned.append((rec["seq"], hst["seq"]))
        result.count(rec, record_side)
    for extra in host[len(record) :]:
        if result.after_window(extra):
            result.beyond.append(f"宿主第 {extra['seq']} 号 {point_name(extra)}")
            continue
        return Mismatch(what="宿主多了这个比对点（记录在这之前已经到了宿主停下的地方）", host_seq=extra["seq"], **host_side.locate(extra))
    return None


def misaligned(record: list[dict[str, Any]], host: list[dict[str, Any]], index: int, sides: tuple[Side, Side]) -> Mismatch:
    """两边第 index 个比对点不是同一个：看是哪一边少了一个，还是错开了。"""
    rec, hst = record[index], host[index]
    record_side, host_side = sides
    if index + 1 < len(host) and alignment_key(host[index + 1]) == alignment_key(rec):
        return Mismatch(what="记录少了这个比对点（宿主有）", record_seq=rec["seq"], host_seq=hst["seq"], **host_side.locate(hst))
    if index + 1 < len(record) and alignment_key(record[index + 1]) == alignment_key(hst):
        return Mismatch(what="宿主少了这个比对点（记录有）", record_seq=rec["seq"], host_seq=hst["seq"], **record_side.locate(rec))
    return Mismatch(
        what=f"比对点错位：记录这里是 {point_name(rec)}，宿主这里是 {point_name(hst)}",
        record_seq=rec["seq"],
        host_seq=hst["seq"],
        **record_side.locate(rec),
    )


def field_mismatch(difference: tuple[str, Any, Any], rec: dict[str, Any], hst: dict[str, Any], where: dict[str, Any]) -> Mismatch:
    path, rec_value, host_value = difference
    return Mismatch(
        what="字段不同" if rec_value is not MISSING and host_value is not MISSING else "缺项",
        record_seq=rec["seq"],
        host_seq=hst["seq"],
        path=path,
        record="（缺）" if rec_value is MISSING else rec_value,
        host="（缺）" if host_value is MISSING else host_value,
        **where,
    )


def required_fields(event: dict[str, Any]) -> tuple[str, ...]:
    if event["kind"] != "capture":
        return ()
    if event.get("in_combat"):
        extra = REQUIRED_COMBAT_FIELDS + (REQUIRED_OUT_OF_COMBAT_FIELDS if event["point"]["source"] == "save_run" else ())
    else:
        extra = REQUIRED_OUT_OF_COMBAT_FIELDS
    return REQUIRED_CAPTURE_FIELDS + extra


def has_field(event: dict[str, Any], path: str) -> bool:
    node: Any = event
    for part in path.split("/"):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def required_missing(rec: dict[str, Any], hst: dict[str, Any], where: dict[str, Any]) -> Mismatch | None:
    """必需字段一边或两边没有：报缺项。记录没有的是记录 mod 漏采，要修了重录。"""
    for path in dict.fromkeys(required_fields(rec) + required_fields(hst)):
        in_record, in_host = has_field(rec, path), has_field(hst, path)
        if in_record and in_host:
            continue
        who = "两边都没有" if not in_record and not in_host else ("记录没有，记录 mod 漏采了，要修了重录" if not in_record else "宿主没有")
        return Mismatch(
            what=f"缺项：必需字段{who}",
            record_seq=rec["seq"],
            host_seq=hst["seq"],
            path=f"/{path}",
            record="（有）" if in_record else "（缺）",
            host="（有）" if in_host else "（缺）",
            **where,
        )
    return None


def compare_actions(record: list[dict[str, Any]], host: list[dict[str, Any]], sides: tuple[Side, Side], result: Result) -> list[Mismatch]:
    """动作事件按动作编号对上，比内容；一边有、另一边没有，或者同一个动作事件出现两次，都是不一致。
    各类问题各取第一处，由调用方从中取最早的。"""
    record_side, host_side = sides
    found: list[Mismatch] = []
    host_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for hst in host:
        key = (hst["kind"], hst["action"]["id"])
        if key not in host_by_key:
            host_by_key[key] = hst
        elif not found:
            found.append(Mismatch(what="宿主的这个动作事件出现了两次", host_seq=hst["seq"], **host_side.locate(hst)))
    seen = set()
    for rec in record:
        key = (rec["kind"], rec["action"]["id"])
        hst = host_by_key.get(key)
        if key in seen:
            found.append(Mismatch(what="记录里这个动作事件出现了两次", record_seq=rec["seq"], **record_side.locate(rec)))
            break
        seen.add(key)
        if hst is None:
            found.append(Mismatch(what="宿主没有这个动作事件", record_seq=rec["seq"], **record_side.locate(rec)))
            break
        difference = first_difference(normalize(rec, record_side.local_player), normalize(hst, host_side.local_player))
        if difference is not None:
            found.append(field_mismatch(difference, rec, hst, record_side.locate(rec)))
            break
        result.actions += 1
    else:
        # 记录这边全对上了，宿主这边没被对上的才是多出来的。
        for hst in host:
            if (hst["kind"], hst["action"]["id"]) in seen:
                continue
            if result.after_window(hst):
                result.beyond.append(f"宿主第 {hst['seq']} 号 {point_name(hst)}")
                continue
            found.append(Mismatch(what="宿主多了这个动作事件", host_seq=hst["seq"], **host_side.locate(hst)))
            break
    return found


def compare_offers(record: list[dict[str, Any]], host: list[dict[str, Any]], sides: tuple[Side, Side], result: Result, unanswered: set[int]) -> Mismatch | None:
    """选牌时摆出的牌：按先后逐个对位比。"""
    record_side, host_side = sides
    for index, rec in enumerate(record):
        if index >= len(host):
            if rec["seq"] in unanswered:
                result.uncovered.append(f"第 {rec['seq']} 号 {CHOICE_OFFER}")
                continue
            return Mismatch(what="宿主少了这次选牌时摆出的牌", record_seq=rec["seq"], **record_side.locate(rec))
        hst = host[index]
        difference = first_difference(normalize(rec, record_side.local_player), normalize(hst, host_side.local_player))
        if difference is not None:
            return field_mismatch(difference, rec, hst, record_side.locate(rec))
        result.count(rec, record_side)
    for hst in host[len(record) :]:
        if result.after_window(hst):
            result.beyond.append(f"宿主第 {hst['seq']} 号 {CHOICE_OFFER}")
            continue
        return Mismatch(what="宿主多了一次选牌时摆出的牌", host_seq=hst["seq"], **host_side.locate(hst))
    return None


def offers_of(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """记录里选牌界面摆出的牌，写成与宿主一侧 choice_offer 同样的形式。
    只给了牌堆和过滤条件的界面取过滤后可选的牌（eligible），其余取界面收到的牌。
    选牌奖励界面第一次打开时会用同一组牌再刷新一次（RefreshOptions），不算又摆了一次。"""
    offers: list[dict[str, Any]] = []
    for event in of_kinds(events, {"choice_options"}):
        args = event.get("args") or {}
        cards = event["eligible"] if "eligible" in event else args.get("cards", args.get("options"))
        if event.get("method") == "RefreshOptions" and offers and offers[-1]["cards"] == cards:
            continue
        offers.append({"seq": event["seq"], "kind": "choice_offer", "cards": cards})
    return offers


def occasion_label(event: dict[str, Any]) -> str:
    kind = event["kind"]
    if kind == "capture":
        return f"比对点 {event['point']['source']}"
    if kind == "decision":
        return f"决策 {event['action']['type']}"
    if kind == "choice_request":
        return f"选牌 {event['method']}"
    return kind


def alignment_key(event: dict[str, Any]) -> tuple[Any, ...]:
    """两边对位时要相同的部分：哪种比对点、哪个时点、哪个动作。"""
    kind = event["kind"]
    if kind == "capture":
        point = event["point"]
        return (kind, point["source"], normalize_text(point.get("context")), point.get("checksum_id"), point.get("action_id"), point.get("pre_finished_room"))
    if kind in ("decision", "action_resumed"):
        return (kind, event["action"]["type"], event["action"]["id"])
    if kind == "event_option":
        return (kind, event["index"])
    if kind == "choice_request":
        return (kind, event["method"])
    if kind == "reward_select":
        return (kind, event["reward"].get("$type"))
    return (kind,)


def point_name(event: dict[str, Any]) -> str:
    kind = event["kind"]
    if kind == "capture":
        point = event["point"]
        detail = normalize_text(point.get("context")) or point.get("pre_finished_room") or ""
        return f"capture/{point['source']} {detail}".strip()
    if "action" in event:
        return f"{kind} {event['action']['type']}"
    if kind == "choice_request":
        return f"{kind} {event['method']}"
    return kind


def phase_of(where: dict[str, Any], state: dict[str, Any] | None) -> str:
    """阶段：位置（幕、层、房间）；战斗中另加回合数和玩家所处的回合阶段，取自同一层此前最近一个带联机快照的比对点。"""
    location = where["location"]
    text = f"第 {location['act']} 幕第 {location['act_floor']} 层 {location.get('room')}"
    if state is None or not state.get("in_combat"):
        return text
    if (state["location"].get("act"), state["location"].get("act_floor")) != (location.get("act"), location.get("act_floor")):
        return text
    players = state["net_state"].get("Players") or []
    if players:
        text += f"，第 {players[0].get('turnNumber')} 回合 {players[0].get('phase')}"
    return text


def local_player_id(events: list[dict[str, Any]]) -> int | None:
    for event in events:
        if event["kind"] == "run_started":
            return event["players"][0]["net_id"]
        if event["kind"] == "host_run_started":
            return event["local_net_id"]
    return None


def normalize_text(text: str | None) -> str | None:
    return None if text is None else OBJECT_HASH.sub(r"\1 (#)", text)


def normalize(event: dict[str, Any], local: int | None) -> Any:
    """去掉不比的字段，把玩家编号换成"本地玩家"，去掉文字里的对象哈希。"""
    body = {key: value for key, value in event.items() if key not in ENVELOPE_EXCLUDED}
    if "point" in body:
        body["point"] = {**body["point"], "context": normalize_text(body["point"].get("context"))}
    if "run_save" in body:
        run_save = {key: value for key, value in body["run_save"].items() if key not in RUN_SAVE_EXCLUDED}
        if "map_point_history" in run_save:
            run_save["map_point_history"] = [
                [
                    {**entry, "player_stats": [{k: v for k, v in stats.items() if k not in HISTORY_STATS_EXCLUDED} for stats in entry["player_stats"]]}
                    if "player_stats" in entry
                    else entry
                    for entry in act
                ]
                for act in run_save["map_point_history"]
            ]
        body["run_save"] = run_save
    if "map_options" in body:
        body["map_options"] = [{k: v for k, v in option.items() if k not in MAP_OPTION_EXCLUDED} for option in body["map_options"]]
    return _scrub(body, local)


def _scrub(value: Any, local: int | None) -> Any:
    if isinstance(value, dict):
        return {
            k: (LOCAL_PLAYER if k in PLAYER_ID_KEYS and v == local and local is not None else _scrub(v, local))
            for k, v in value.items()
            if k not in DROPPED_KEYS
        }
    if isinstance(value, list):
        return [_scrub(item, local) for item in value]
    return value


def _is_runtime_object(value: Any) -> bool:
    """运行时或引擎的对象（任务、界面节点……），采集时只写了类型名。"""
    return isinstance(value, dict) and value.keys() == {"$skip"}


def _unset_caches(record: dict[str, Any], host: dict[str, Any]) -> set[str]:
    """这一层里一边还没算的按需缓存，这一回不比。"""
    unset = {key for key in LAZY_CACHE_FIELDS if key in record and key in host and (record[key] is None or host[key] is None)}
    if record.get(STAR_COST_FLAG) is False or host.get(STAR_COST_FLAG) is False:
        unset |= {STAR_COST_FLAG, STAR_COST_VALUE}
    if ENERGY_COST in record and ENERGY_COST in host and (record[ENERGY_COST] is None) != (host[ENERGY_COST] is None):
        card = record if record[ENERGY_COST] is not None else host
        if _fresh_energy_cost(card):
            unset.add(ENERGY_COST)
    return unset


def _fresh_energy_cost(card: dict[str, Any]) -> bool:
    """费用对象还是刚建出来的样子：基础费用等于它建出来时记下的费用（Canonical，X 费牌为 0），
    这份费用就是这张卡的模型费用（X 费牌除外），没有临时改动、没刚升级。"""
    cost = card[ENERGY_COST]
    return (
        isinstance(cost, dict)
        and cost.get("_base") == cost.get("Canonical")
        and (cost.get("CostsX") is True or cost.get("Canonical") == card.get("CanonicalEnergyCost"))
        and cost.get("_localModifiers") == []
        and cost.get("_capturedXValue") == 0
        and cost.get("WasJustUpgraded") is False
    )


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"


MISSING = _Missing()


def first_difference(record: Any, host: Any, path: str = "") -> tuple[str, Any, Any] | None:
    """第一处不同：路径（JSON Pointer）和两边的值。一边没有的键是缺项，不当成空值。

    运行时和引擎的对象只写了类型名，不是规则状态：两边各是什么对象、或者宿主没有界面节点（null），都算相同。
    """
    if (_is_runtime_object(record) and (host is None or _is_runtime_object(host))) or (_is_runtime_object(host) and record is None):
        return None
    if isinstance(record, dict) and isinstance(host, dict):
        skipped = _unset_caches(record, host)
        for key in record:
            if key not in host:
                return (f"{path}/{key}", record[key], MISSING)
            if key in skipped:
                continue
            found = first_difference(record[key], host[key], f"{path}/{key}")
            if found is not None:
                return found
        for key in host:
            if key not in record:
                return (f"{path}/{key}", MISSING, host[key])
        return None
    if isinstance(record, list) and isinstance(host, list):
        for index, (rec_item, host_item) in enumerate(zip(record, host)):
            found = first_difference(rec_item, host_item, f"{path}/{index}")
            if found is not None:
                return found
        if len(record) != len(host):
            index = min(len(record), len(host))
            return (f"{path}/{index}", record[index] if index < len(record) else MISSING, host[index] if index < len(host) else MISSING)
        return None
    if type(record) is not type(host) or record != host:
        return (path or "/", record, host)
    return None


def run_host(host: Path, record_dir: Path, until_seq: int, capture_out: Path) -> subprocess.CompletedProcess[str]:
    """让宿主照记录重走，写出宿主一侧的比对输入。"""
    command = [str(host), "lockstep", "--record", str(record_dir), "--until-seq", str(until_seq), "--capture-out", str(capture_out)]
    return subprocess.run(command, capture_output=True, text=True, check=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="对拍比对：宿主照对拍记录重走，逐点比两边的规则状态。")
    parser.add_argument("--record", type=Path, required=True, help="记录 mod 的输出目录（里面有 events.jsonl.gz 和 profile_at_launch/）")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--host", type=Path, help="宿主的可执行文件：现场重走")
    source.add_argument("--host-capture", type=Path, help="已有的宿主一侧比对输入：不重走，直接比")
    parser.add_argument("--keep-capture", type=Path, help="现场重走时把宿主一侧的比对输入另存到这里")
    args = parser.parse_args(argv)

    record = read_events(args.record / EVENTS_FILE)
    try:
        window = window_of(record)
    except RecordError as error:
        print(f"拒绝比：{error}", file=sys.stderr)
        return 2

    if args.host_capture is not None:
        host = read_events(args.host_capture)
    else:
        with tempfile.TemporaryDirectory(prefix="neowmind-lockstep-") as scratch:
            capture = args.keep_capture or Path(scratch) / "host.jsonl"
            finished = run_host(args.host, args.record, window.until_seq, capture)
            if finished.returncode == 11:
                print(f"拒绝比：{finished.stderr.strip()}", file=sys.stderr)
                return 2
            if finished.returncode not in (0, 10):
                print(f"宿主出错退出（{finished.returncode}）：{finished.stderr.strip()}", file=sys.stderr)
                return 3
            host = read_events(capture)

    try:
        result = compare(record, host)
    except RecordError as error:
        print(f"拒绝比：{error}", file=sys.stderr)
        return 2
    print(result.describe())
    return 0 if result.passed else 1


def _short(value: Any, limit: int = 400) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return text if len(text) <= limit else text[:limit] + "…"


if __name__ == "__main__":
    sys.exit(main())
