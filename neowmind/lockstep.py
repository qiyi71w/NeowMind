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

# 房间的种类（整局状态的本局历史 map_point_history 里记的 room_type，先古之民的点另记作 ancient）和它对应的房间类。
ROOM_CLASSES = {
    "monster": "CombatRoom",
    "elite": "CombatRoom",
    "boss": "CombatRoom",
    "event": "EventRoom",
    "ancient": "EventRoom",
    "rest_site": "RestSiteRoom",
    "shop": "MerchantRoom",
    "treasure": "TreasureRoom",
}
ANCIENT, ANCIENT_POINT = "ancient", "ancient"
# 投票选地图点时可点的点在地图上标的种类（map_options 的 point_type）；"?" 点（Unknown）按实际进的房间类。
POINT_TYPE_ROOMS = {"Monster": "monster", "Elite": "elite", "Boss": "boss", "RestSite": "rest_site", "Shop": "shop", "Treasure": "treasure", "Ancient": ANCIENT}
UNKNOWN_POINT_ROOMS = {"EventRoom": "event", "CombatRoom": "monster", "MerchantRoom": "shop", "TreasureRoom": "treasure"}

# 选牌入口直接转给另一个入口的地方（游戏的 CardSelectCmd 里只有这几处）：外层 -> 里层。
CHOICE_DELEGATIONS = {
    "FromDeckForRemoval": "FromDeckGeneric",
    "FromHandForDiscard": "FromHand",
    "FromCombatPile": "FromCombatPile",
    "FromDeckForEnchantment": "FromDeckForEnchantment",
}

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

# 记录里一局的结局（run_ended 的 victory）对应宿主停下的原因。宿主触到单局步数上限（step_limit）与哪种结局都对不上：记录方没有步数上限。
RUN_OUTCOMES = {True: "victory", False: "death"}

# 不比的字段。键是字段名，值是不比的理由（都不是规则状态）。只在下面写明的位置上不比。
RUN_SAVE_EXCLUDED = {
    "save_time": "存档时刻，墙钟时间",
    "start_time": "开局时刻，墙钟时间",
    "run_time": "已用时间，墙钟时间",
    "win_time": "打赢最终 Boss 时的已用时间，墙钟时间",
    "map_drawings": "玩家在地图上的涂鸦，只是界面上的笔迹",
}
# 整局状态的本局历史（map_point_history）里每次事件选择（player_stats 的 event_choices）抄下的选项标题变量：
# 实机的事件界面显示选项时往标题里添了事件的数值变量（NEventOptionButton._Ready），选定时游戏把标题上的变量一起记进历史；
# 宿主没有事件界面。这些变量只给本局回顾界面显示，规则不读。选的是哪一项（标题的表和键）照比。
EVENT_CHOICE_EXCLUDED = {"variables": "事件选择记进历史时抄下的选项标题变量，只给本局回顾界面显示"}
ENVELOPE_EXCLUDED = {
    "seq": "事件在各自那一侧流里的序号",
    "ms": "游戏启动以来的毫秒数，只表示先后和用时",
    "run": "这次启动里的第几局（宿主一侧只有一局）",
}
MAP_OPTION_EXCLUDED = {"node": "地图界面上节点的类型，宿主没有界面"}
# 事件选项（event_option）里事件的各段文字（说明、各选项的标题和说明）的格式化变量：实机的事件界面显示它们时往里添角色名和代词、
# 是不是联机、事件的数值变量（NEventRoom.SetDescription、NEventOptionButton._Ready），只给文字格式化用；宿主没有事件界面。
# 文字是哪一条（表和键）照比。
EVENT_TEXT_EXCLUDED = {"_variables": "事件界面显示文字时添的格式化变量，只给文字格式化用"}
# "准备进入敌方回合"执行到最后一刻的比对点（action_boundary ReadyToBeginEnemyTurnAction）上动作队列的两个标志。
# 这个动作唤醒回合流程，回合流程第一件事就是暂停玩家队列、停止取消玩家动作；实机上这段续体有时在动作结束之前就跑了、
# 有时在之后，取决于它在哪个线程上被唤醒（同一份记录里两种都有），宿主的单线程续体队列总是先跑它。这时玩家已经结束回合、
# 排不进动作，两个标志都不影响结算，之后的比对点两边都是已暂停。
TURN_HANDOFF_POINT = ("action_boundary", "ReadyToBeginEnemyTurnAction")
TURN_HANDOFF_QUEUE_EXCLUDED = {
    "isPaused": "玩家队列暂停与否：回合流程的续体跑没跑，取决于线程调度",
    "isCancellingPlayerDrivenCombatActions": "是否在取消玩家排的战斗动作：同上",
}
# 比对点的整场战斗（extra/combat）登记的全部卡（_allCards，按建出的先后）里，没有本场联机牌号、也不在任何牌堆里的卡有两种：
# 规则生成、还没进牌堆的候选牌（例如发现一张牌时摆出来的），两边都有，照比；实机上升级选牌时界面为预览升级后的样子
# 克隆的卡（NPlayerHand.SelectCardInUpgradeMode 选中一张手牌，NUpgradePreview.Reload 经 CardScope.CloneCard 克隆它），
# 克隆也会登进这份清单，宿主没有这块界面，规则拿不到界面的克隆。所以整份清单按先后与宿主对位，记录多出来、对不上的卡里，
# 只有本场战斗升级选过牌之后、不在牌堆、没有牌号、又是升级选牌前后手牌里的那种卡，才当作预览克隆不比。
COMBAT_CARD_LIST = "_allCards"
# 选牌入口名里带这个的是升级选牌（FromHandForUpgrade 等）。
UPGRADE_SELECTION = "Upgrade"

# 任何位置都不比的字段。
DROPPED_KEYS = {
    "_previewValue": "数值变量的预览值：画牌面和说明文字时算的，只给文字格式化用，规则结算不读",
    "_enchantedValue": "数值变量算上附魔之后的值：只在画牌面的预览计算里算，用来给预览值上色，规则结算不读",
    "ColorPrefix": "能量数值变量画说明文字时用的能量图标颜色，生成说明文字时才设，只给文字格式化用",
    "_ambienceHandle": "事件放环境音时音频管理器给的播放句柄，宿主不放声音",
    "_isActivating": "遗物触发时的闪光标志：DoActivateVisuals 置上、等 1 秒（Cmd.Wait）再清，只给计数显示和状态外观读；"
    "实机按界面计时等，宿主在非交互模式下不等",
}

# 按需算出、缓存下来的值：第一次读时才算，读没读过取决于界面画过什么。一边还没算（null）时不比，两边都算了照比。
LAZY_CACHE_FIELDS = {
    "_pool": "卡所属卡池，第一次读时从模型库查",
    "_titleLocString": "卡名的本地化串",
    "_cachedAnimationName": "怪物意图的动画名，只给界面用",
    "_resolvedBigIconPath": "能力和遗物的大图标路径，只给界面用",
    "_iconPath": "附魔的图标路径，只给界面用",
    "_dialogueSet": "先古之民的对白，只给界面用",
}
# 模型的数值变量集：第一次读数值时按模型的规范值新建。药水和遗物上实机画说明和悬停提示时就建了，宿主不画。
# 药水的规则不改自己的数值变量；改的几件遗物（几种茶、WingedBoots、WongosMysteryTicket）照它们自己的计数字段写，计数字段照比。
# 所以只在药水和遗物上一边还没建（null）时不比；卡、事件等其余模型照比（规则会改它们的数值，例如 Rampage 的伤害）。
MODEL_VARS = "_dynamicVars"
MODEL_VARS_LAZY_OWNERS = ("POTION.", "RELIC.")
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


class HostError(Exception):
    """宿主出错退出，没写完比对输入。"""


@dataclass
class Window:
    """一局里拿去比的范围：序号小于 until_seq 的事件。record_goes_on：记录在范围之后接着打这一局，只是不比（试录只比到第一场战斗结束）。"""

    until_seq: int
    reason: str
    record_goes_on: bool = False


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
    rooms: dict[str, int] = field(default_factory=dict)
    max_act: int | None = None
    aligned: list[tuple[int, int]] = field(default_factory=list)
    uncovered: list[str] = field(default_factory=list)
    beyond: list[str] = field(default_factory=list)
    mismatch: Mismatch | None = None
    # 记录到尽头时队列里还有没执行完的动作：记录停在结算途中。
    settling: bool = False
    # 截点：两边都有的最后一个比对点或动作事件在宿主一侧的序号（已对位、字段不同的那一点也算）。
    cut_host_seq: float = -1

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
            f"比到的房间：{'、'.join(f'{kind} {n}' for kind, n in sorted(self.rooms.items())) or '无'}"
            + (f"；最远到第 {self.max_act} 幕" if self.max_act is not None else ""),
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

    def after_window(self, host_event: dict[str, Any]) -> bool:
        """宿主一侧的这个事件在比的范围之后，不比：宿主用完了记录里的输入、在走到下一个决策点之前接着走，这个事件在截点之后，
        而记录在这之前停了，停的时候队列里还有没执行完的动作（在一个动作结算到一半时退出、用了调试命令或者断掉）；
        或者记录在范围之后接着打（试录）。记录停的时候动作都结算完了，宿主多出来的都是记录在有效范围里该有的。"""
        return (
            (self.settling or self.window.record_goes_on)
            and self.host_end.get("reason") == "record_end"
            and host_event["seq"] > self.cut_host_seq
        )


class ActionQueue:
    """一边事件流里队列中还没执行完的动作（动作编号到类型，按排进队列的先后），随事件流往下走。

    选牌暂停的动作恢复时游戏给它换了新编号（action_resumed 只带新编号）：它是队列里同类型、最早排进来的那个，换成新编号。
    动作执行完（action_executed）就出队列；战斗结束时游戏把没执行的动作取消、移出队列，不写"执行完"，
    所以带待执行动作快照（extra/action_queues）的比对点上不在快照里的动作也出队列。"""

    def __init__(self) -> None:
        self.pending: dict[int, str] = {}

    def see(self, event: dict[str, Any]) -> tuple[int, int] | None:
        """按这个事件更新；动作恢复换了编号时返回（原编号，新编号）。"""
        kind = event["kind"]
        if kind == "action_enqueued":
            self.pending[event["action"]["id"]] = event["action"]["type"]
        elif kind == "action_executed":
            self.pending.pop(event["action"]["id"], None)
        elif kind == "action_resumed":
            new, type_ = event["action"]["id"], event["action"]["type"]
            paused = next((id_ for id_, queued in self.pending.items() if queued == type_), None)
            self.pending = {new: type_, **{id_: queued for id_, queued in self.pending.items() if id_ != paused}}
            return None if paused is None else (paused, new)
        elif kind == "capture" and isinstance((event.get("extra") or {}).get("action_queues"), dict):
            queued = {action.get("Id") for queue in event["extra"]["action_queues"].get("_actionQueues") or [] for action in queue.get("actions") or []}
            self.pending = {id_: type_ for id_, type_ in self.pending.items() if id_ in queued}
        return None


def event_lines(raw: bytes, compressed: bool) -> bytes:
    """事件流里写完整的那些行：对拍记录是 gzip（记录 mod 从不写结尾，读到最后一个刷新点），宿主一侧的比对输入是纯文本。
    不完整的最后一行（写的时候进程被关掉）不要。解不开 gzip 时报 RecordError。"""
    if compressed:
        try:
            raw = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw)
        except zlib.error as error:
            raise RecordError(f"解不开 gzip：{error}") from error
    complete, _, _ = raw.rpartition(b"\n")
    return complete


def parse_events(lines: bytes) -> list[dict[str, Any]]:
    """把写完整的那些行读成事件；有一行不是 JSON（含不是 UTF-8）时报 RecordError。"""
    try:
        return [json.loads(line) for line in lines.split(b"\n") if line]
    except ValueError as error:
        raise RecordError(f"有一行不是 JSON：{error}") from error


def read_events(path: Path) -> list[dict[str, Any]]:
    """读一个事件流（.gz 是对拍记录，其余是宿主一侧的比对输入）。读不出事件时报 RecordError，带上文件名。"""
    try:
        return parse_events(event_lines(path.read_bytes(), path.suffix == ".gz"))
    except RecordError as error:
        raise RecordError(f"{path}：{error}") from error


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


def first_combat_window(events: list[dict[str, Any]]) -> Window:
    """试录拿去比的范围：有效范围里到第一场战斗收尾时的存档比对点（房间结束前的存档，pre_finished_room 是 CombatRoom）为止，含这个比对点。"""
    window = window_of(events)
    end = next(
        (
            e
            for e in events
            if e["kind"] == "capture"
            and e.get("run") == 0
            and e["seq"] < window.until_seq
            and e["point"].get("source") == "save_run"
            and e["point"].get("pre_finished_room") == "CombatRoom"
        ),
        None,
    )
    if end is None:
        raise RecordError(f"试录在有效范围里（第 {window.until_seq} 号事件之前）没有打完第一场战斗。")
    return Window(end["seq"] + 1, f"试录只比到第一场战斗结束（第 {end['seq']} 号事件是这场战斗收尾时的存档）", record_goes_on=True)


def launch_of(record: list[dict[str, Any]]) -> dict[str, Any]:
    launch = next((e for e in record if e["kind"] == "launch"), None)
    if launch is None:
        raise RecordError("记录里没有 launch 事件。")
    return launch


def check_recorder_hooks(record: list[dict[str, Any]]) -> None:
    """记录 mod 的挂钩都要装上（launch 的 patches 里 error 都是空的），否则拒绝比：没装上的挂钩不写事件，记录会缺东西。
    读出记录后第一个查，在其他检查和宿主重走之前。"""
    failed = [patch for patch in launch_of(record).get("patches") or [] if patch.get("error")]
    if failed:
        first = failed[0]
        raise RecordError(f"记录 mod 有 {len(failed)} 个挂钩没装上（第一个是 {first.get('target')}：{first['error']}），记录可能缺事件，要修了记录 mod 重录。")


def check_identity(record: list[dict[str, Any]], host_head: dict[str, Any]) -> None:
    """记录与宿主加载的游戏、档案要相同，否则拒绝比。"""
    game, host_game = launch_of(record)["game"], host_head["game"]
    for key, name in (("version", "游戏版本"), ("main_assembly_sha256", "主程序集 SHA-256")):
        if game.get(key) != host_game.get(key):
            raise RecordError(f"{name}不同，拒绝比：记录 {game.get(key)}，宿主 {host_game.get(key)}。")
    if profile_sha256(record) != host_head.get("profile_sha256"):
        raise RecordError("宿主载入的档案与记录开局时的档案不同。")


def profile_sha256(record: list[dict[str, Any]]) -> dict[str, str]:
    """记录开局时档案各文件的 SHA-256（记录 mod 抄下的档案副本），键是档案里的相对路径。"""
    return {entry["path"].removeprefix("default/1/"): entry["sha256"] for entry in launch_of(record)["profile_copy"]}


def cut_of(window: Window, host_end: dict[str, Any]) -> int:
    """记录里拿去比的事件：序号小于它的。宿主停在了记录的某个输入之前时，比到那个输入为止。"""
    next_seq = host_end.get("next_record_seq")
    return window.until_seq if next_seq is None else min(window.until_seq, next_seq)


@dataclass
class RoomTypes:
    """认房间的种类：按游戏自己记下的本局历史。事件流里最后一份整局状态的 map_point_history 每幕按层列出走过的点，
    点上记着点的种类和在这个点进过的房间各是哪种（事件里打的战斗也算一个房间），按房间类对上。
    最后一份整局状态之后才进的房间历史里还没有，取投票选这个点时地图上标的种类，"?" 点按实际进的房间类。都查不到的写房间类本身。"""

    history: list[Any]
    point_types: dict[tuple[int, int, int], str]

    @classmethod
    def of(cls, events: list[dict[str, Any]]) -> RoomTypes:
        history: list[Any] = []
        point_types: dict[tuple[int, int, int], str] = {}
        for event in events:
            saved = (event.get("run_save") or {}).get("map_point_history")
            if isinstance(saved, list):
                history = saved
            if event["kind"] == "decision" and event.get("map_options") and "location" in event:
                for option in event["map_options"]:
                    point_types[(event["location"]["act"], option["coord"]["col"], option["coord"]["row"])] = option["point_type"]
        return cls(history, point_types)

    def of_location(self, location: dict[str, Any]) -> str | None:
        """这个位置上的房间是哪种。房间是 None 的位置是进了地图点、还没进房间（进地图点时的存档在进房间之前），
        算作接下来要进的这个点的第一个房间；认不出是哪种的返回房间类本身（还没进房间时是 None）。"""
        act, floor, room = location["act"], location["act_floor"], location.get("room")
        # 两幕之间的地图（MapRoom）在第 0 层，不是走过的点。
        if 0 <= act < len(self.history) and 1 <= floor <= len(self.history[act]):
            point = self.history[act][floor - 1]
            if point.get("map_point_type") == ANCIENT_POINT and room in (None, ROOM_CLASSES[ANCIENT]):
                return ANCIENT
            for entered in point.get("rooms") or []:
                if room is None or ROOM_CLASSES.get(entered.get("room_type")) == room:
                    return entered["room_type"]
        coord = location.get("map_coord")
        point_type = self.point_types.get((act, coord["col"], coord["row"])) if coord else None
        guess = UNKNOWN_POINT_ROOMS.get(room or "") if point_type == "Unknown" else POINT_TYPE_ROOMS.get(point_type or "")
        return guess if guess is not None and (room is None or ROOM_CLASSES[guess] == room) else room


@dataclass
class Side:
    """一边的事件流：本地玩家的编号；每个事件之前最后执行完的动作；每个事件所在的位置（它自己或此前最近一个带位置的事件）
    和战斗状态（它自己或此前最近一个带联机快照的比对点）；每个事件时这个房间里有没有升级选过牌；认房间种类用的本局历史。"""

    local_player: int | None
    last_executed: dict[int, int | None]
    context: dict[int, dict[str, Any] | None]
    state: dict[int, dict[str, Any] | None]
    room_types: RoomTypes
    previewable: dict[int, frozenset[str]]

    @classmethod
    def of(cls, events: list[dict[str, Any]]) -> Side:
        last: int | None = None
        latest: dict[str, Any] | None = None
        latest_state: dict[str, Any] | None = None
        room: tuple[Any, ...] | None = None
        previewable: frozenset[str] = frozenset()
        hand_after_upgrade = False
        before: dict[int, int | None] = {}
        context: dict[int, dict[str, Any] | None] = {}
        state: dict[int, dict[str, Any] | None] = {}
        preview: dict[int, frozenset[str]] = {}
        for event in events:
            before[event["seq"]] = last
            if "location" in event:
                latest = event
                here = (event["location"]["act"], event["location"]["act_floor"], event["location"].get("room"))
                if here != room:
                    room, previewable, hand_after_upgrade = here, frozenset(), False
            if "net_state" in event:
                latest_state = event
                if hand_after_upgrade:
                    previewable, hand_after_upgrade = previewable | hand_cards(event), False
            # 升级选牌时能预览的是当时的手牌：取选牌前最后一个状态和选完后第一个状态里的手牌。
            if event["kind"] == "choice_request" and UPGRADE_SELECTION in event["method"]:
                previewable, hand_after_upgrade = previewable | hand_cards(latest_state), True
            context[event["seq"]] = latest
            state[event["seq"]] = latest_state
            preview[event["seq"]] = previewable
            if event["kind"] == "action_executed":
                last = event["action"]["id"]
        return cls(local_player_id(events), before, context, state, RoomTypes.of(events), preview)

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
        return (self.room_types.of_location(where["location"]) if where else None) or "（不在房间里）"

    def locate(self, event: dict[str, Any]) -> dict[str, Any]:
        where = self.where(event)
        return {"point": point_name(event), "action_id": self.action_id(event), "phase": phase_of(where, self.state.get(event["seq"])) if where else None}


def compare(record: list[dict[str, Any]], host: list[dict[str, Any]], window: Window | None = None) -> Result:
    """逐点比对一份对拍记录和宿主照它重走时的比对输入。不给范围时比到记录的有效范围的尽头。"""
    window = window if window is not None else window_of(record)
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
    queue = ActionQueue()
    for event in in_window:
        queue.see(event)
    result = Result(passed=False, window=window, host_end=host_end, settling=bool(queue.pending))
    record_offers = offers_of(in_window)
    # 宿主在照记录作答时才写下摆出的牌；作答之前停下的（玩家选定在比的范围之外），那次摆出的牌不算宿主缺的。
    results = [e["seq"] for e in in_window if e["kind"] == "choice_result"]
    unanswered = {o["seq"] for o in record_offers if not any(seq > o["seq"] for seq in results)}
    answered = {e["seq"] for e in in_window if e["kind"] == "choice_request" and any(seq > e["seq"] for seq in results)}
    # 两边都有的动作事件算进截点；比对点在逐个对位时再算进去。
    record_actions, host_actions = of_kinds(in_window, ACTION_KINDS), of_kinds(host, ACTION_KINDS)
    recorded = {(e["kind"], e["action"]["id"]) for e in record_actions}
    result.cut_host_seq = max((e["seq"] for e in host_actions if (e["kind"], e["action"]["id"]) in recorded), default=-1)
    # 比对点先比：后面几项用截点判断宿主多出来的事件是不是在有效范围之后。
    found = [compare_ordered(of_kinds(outermost_requests(in_window), ORDERED_KINDS), of_kinds(outermost_requests(host), ORDERED_KINDS), sides, result, answered)]
    found += compare_actions(record_actions, host_actions, sides, result)
    found.append(compare_offers(record_offers, of_kinds(host, {CHOICE_OFFER}), sides, result, unanswered))
    # 宿主停下时记录在有效范围里还有没重走的输入（这一局在宿主上先结束了），后面的都没比，算不一致。
    if host_end.get("reason") != "failure" and host_end.get("next_record_seq") is not None:
        found.append(
            Mismatch(
                what=f"宿主在记录的输入用完之前就停下了（{host_end.get('reason')}）：记录里这个输入和之后的都没有重走",
                record_seq=host_end["next_record_seq"],
                point=host_end.get("next_record_kind"),
            )
        )
    found.append(outcome_mismatch(record, window, host_end, sides[0]))
    aligned = {rec for rec, _ in result.aligned}
    result.rooms, result.max_act = rooms_compared([e for e in in_window if e["seq"] in aligned], sides[0])
    mismatches = [m for m in found if m is not None]
    if mismatches:
        result.mismatch = min(mismatches, key=cmp_to_key(lambda a, b: earlier(a, b, result)))
    elif host_end.get("reason") == "failure":
        result.mismatch = Mismatch(what=f"宿主没能照记录走下去：{host_end.get('message')}", record_seq=host_end.get("next_record_seq"))
    result.passed = result.mismatch is None
    return result


def outcome_mismatch(record: list[dict[str, Any]], window: Window, host_end: dict[str, Any], record_side: Side) -> Mismatch | None:
    """记录的有效范围里这一局结束了（run_ended）：宿主停下的原因要是同一个结局，不然在结局那一点报差。
    记录没有结局（退到主菜单等）时不比；宿主出错停下的另报出错。"""
    ended = next((e for e in record if e["kind"] == "run_ended" and e.get("run") == 0 and e["seq"] < window.until_seq), None)
    if ended is None or host_end.get("reason") == "failure":
        return None
    expected = RUN_OUTCOMES[bool(ended.get("victory"))]
    if host_end.get("reason") == expected:
        return None
    return Mismatch(what=f"结局不同：记录这一局是 {expected}，宿主停下的原因是 {host_end.get('reason')}", record_seq=ended["seq"], **record_side.locate(ended))


def rooms_compared(events: list[dict[str, Any]], side: Side) -> tuple[dict[str, int], int | None]:
    """比到的房间按种类数，以及比到的最远的幕。对上的比对点各在哪个房间里（不带位置的算此前最近一个位置所在的房间），
    同一层里同一类房间算一个。进地图点时的那次存档本身还没进房间，不算。"""
    entered: dict[tuple[int, int, str], str] = {}
    acts: list[int] = []
    for event in events:
        where = side.where(event)
        if where is None:
            continue
        location = where["location"]
        acts.append(location["act"])
        kind = side.room_types.of_location(location)
        if kind is None or ("location" in event and not location.get("room")):
            continue
        entered[(location["act"], location["act_floor"], location.get("room") or ROOM_CLASSES.get(kind, kind))] = kind
    rooms: dict[str, int] = {}
    for kind in entered.values():
        rooms[kind] = rooms.get(kind, 0) + 1
    return rooms, max(acts, default=None)


def outermost_requests(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """去掉外层选牌入口转给里层入口时里层的那个请求（紧跟在外层的请求后面，见 CHOICE_DELEGATIONS）：同一次选牌只比最外层的请求。

    里层的挂钩在实机和宿主上不一定都触发：同一份游戏代码，实机上删牌转给从牌组里选时里层没触发，宿主上触发了。
    """
    return [
        e
        for i, e in enumerate(events)
        if not (
            e["kind"] == "choice_request"
            and i > 0
            and events[i - 1]["kind"] == "choice_request"
            and CHOICE_DELEGATIONS.get(events[i - 1]["method"]) == e["method"]
        )
    ]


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


def compare_ordered(
    record: list[dict[str, Any]], host: list[dict[str, Any]], sides: tuple[Side, Side], result: Result, answered: set[int]
) -> Mismatch | None:
    """比对点按先后逐个对齐：缺失、重复、错位都在第一处报出来，不拿后面相同的状态补过。
    每对比对点之前最后执行完的动作也要相同，动作执行的先后不能跨过比对点错开。
    answered 是记录里后面有选牌结果（已作答）的选牌请求：宿主作答时必定走过它，宿主没有就是少了。"""
    record_side, host_side = sides
    for index, rec in enumerate(record):
        if index >= len(host):
            remaining = record[index:]
            missing = next((e for e in remaining if e["kind"] not in OFFER_KINDS or e["seq"] in answered), None)
            if missing is None:
                result.uncovered += [f"第 {e['seq']} 号 {e['kind']}" for e in remaining]
                return None
            return Mismatch(what="宿主少了这个比对点（宿主在它之前就停下了）", record_seq=missing["seq"], **record_side.locate(missing))
        hst = host[index]
        if alignment_key(rec) != alignment_key(hst):
            return misaligned(record, host, index, sides)
        result.cut_host_seq = max(result.cut_host_seq, hst["seq"])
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
        rec_body, host_body = normalize(rec, record_side.local_player), normalize(hst, host_side.local_player)
        difference = first_difference(without_preview_clones(rec_body, host_body, record_side.previewable.get(rec["seq"], frozenset())), host_body)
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
    # 记录里没有的宿主动作事件是多出来的。记录这边先报出了问题也照样找：多出来的那个可能更早。
    recorded = {(rec["kind"], rec["action"]["id"]) for rec in record}
    for hst in host:
        if (hst["kind"], hst["action"]["id"]) in recorded:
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
    选牌奖励界面第一次打开时会用同一组牌再刷新一次（RefreshOptions），不算又摆了一次。
    整包选牌的界面（收到的是 bundles）不算：几包牌是选牌请求（choice_request）的参数，在那个比对点上比。"""
    offers: list[dict[str, Any]] = []
    for event in of_kinds(events, {"choice_options"}):
        args = event.get("args") or {}
        if "bundles" in args:
            continue
        cards = event["eligible"] if "eligible" in event else args.get("cards", args.get("options"))
        if event.get("method") == "RefreshOptions" and offers and offers[-1]["cards"] == cards and offers[-1].get("extra_options") == args.get("extraOptions"):
            continue
        offer = {"seq": event["seq"], "kind": "choice_offer", "cards": cards}
        # 选牌奖励界面另有替代选项（跳过等）。
        if "extraOptions" in args:
            offer["extra_options"] = args["extraOptions"]
        offers.append(offer)
    return offers


def occasion_label(event: dict[str, Any]) -> str:
    kind = event["kind"]
    if kind == "capture":
        return f"比对点 {event['point']['source']}"
    if kind == "decision":
        return f"决策 {event['action']['type']}"
    if kind == "choice_request":
        return f"选牌 {event['method']}"
    if kind == "reward_select":
        return f"领奖励 {event['reward'].get('$type')}"
    if kind == "rest_option":
        return f"休息点 {event['options'][event['index']].get('$type')}"
    if kind == "treasure_pick":
        return "宝箱 跳过" if event.get("index") is None else "宝箱 选遗物"
    if kind == "merchant_purchase":
        return f"商店 {event['entry'].get('$type')}"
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
        body["run_save"] = _run_save_compared(body["run_save"])
    if "map_options" in body:
        body["map_options"] = [{k: v for k, v in option.items() if k not in MAP_OPTION_EXCLUDED} for option in body["map_options"]]
    if event["kind"] == "event_option" and "event" in body:
        body["event"] = _without_text_variables(body["event"])
    if event["kind"] == "capture" and (event["point"]["source"], event["point"].get("context")) == TURN_HANDOFF_POINT:
        queues = (body.get("extra") or {}).get("action_queues")
        if isinstance(queues, dict) and isinstance(queues.get("_actionQueues"), list):
            stripped = [{k: v for k, v in queue.items() if k not in TURN_HANDOFF_QUEUE_EXCLUDED} for queue in queues["_actionQueues"]]
            body["extra"] = {**body["extra"], "action_queues": {**queues, "_actionQueues": stripped}}
    return _scrub(body, local)


def _outside_piles(card: Any) -> bool:
    """卡的引用没有本场联机牌号，也不在任何牌堆里。"""
    return isinstance(card, dict) and "$card" in card and card.get("combat_card_id") is None and "pile" not in card


def hand_cards(event: dict[str, Any] | None) -> frozenset[str]:
    """这个状态里各玩家手牌是哪些卡（模型编号）。"""
    players = ((event or {}).get("net_state") or {}).get("Players") or []
    return frozenset(card["card"]["Id"] for player in players for pile in player.get("piles") or [] if pile.get("pileType") == "Hand" for card in pile.get("cards") or [])


def without_preview_clones(record: Any, host: Any, previewable: frozenset[str]) -> Any:
    """记录一侧去掉升级预览的克隆（见 COMBAT_CARD_LIST）：整场战斗登记的全部卡按先后对上宿主一侧，
    对不上的卡里，不在牌堆、没有牌号、又是 previewable（本场战斗升级选牌前后手牌里的那种卡）的不比。
    在堆的卡和不在堆的卡引用不会相等，所以先后对位就是"宿主的清单是不是记录的清单去掉这些克隆"。本场战斗没升级选过牌时原样比。"""
    combat = (record.get("extra") or {}).get("combat") if previewable and isinstance(record, dict) else None
    host_combat = (host.get("extra") or {}).get("combat") if isinstance(host, dict) else None
    if not (isinstance(combat, dict) and isinstance(combat.get(COMBAT_CARD_LIST), list) and isinstance(host_combat, dict) and isinstance(host_combat.get(COMBAT_CARD_LIST), list)):
        return record
    expected = iter(host_combat[COMBAT_CARD_LIST])
    wanted = next(expected, None)
    kept = []
    for card in combat[COMBAT_CARD_LIST]:
        if card == wanted:
            wanted = next(expected, None)
        elif _outside_piles(card) and card["$card"] in previewable:
            continue
        kept.append(card)
    return {**record, "extra": {**record["extra"], "combat": {**combat, COMBAT_CARD_LIST: kept}}}


def _run_save_compared(run_save: dict[str, Any]) -> dict[str, Any]:
    """整局状态里要比的部分：去掉墙钟时间、涂鸦和历史里事件选择抄下的标题变量。"""
    compared = {key: value for key, value in run_save.items() if key not in RUN_SAVE_EXCLUDED}
    history = compared.get("map_point_history")
    if isinstance(history, list):
        compared["map_point_history"] = [[_without_choice_variables(point) for point in act] for act in history]
    return compared


def _without_choice_variables(point: Any) -> Any:
    if not isinstance(point, dict) or not isinstance(point.get("player_stats"), list):
        return point
    stats = [
        {**entry, "event_choices": [{k: v for k, v in choice.items() if k not in EVENT_CHOICE_EXCLUDED} for choice in entry["event_choices"]]}
        if isinstance(entry, dict) and isinstance(entry.get("event_choices"), list)
        else entry
        for entry in point["player_stats"]
    ]
    return {**point, "player_stats": stats}


def _without_text_variables(value: Any) -> Any:
    """事件里每一段文字（LocString）去掉格式化变量。"""
    if isinstance(value, dict):
        is_text = value.get("$type") == "LocString"
        return {k: _without_text_variables(v) for k, v in value.items() if not (is_text and k in EVENT_TEXT_EXCLUDED)}
    if isinstance(value, list):
        return [_without_text_variables(item) for item in value]
    return value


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
    if (
        MODEL_VARS in record
        and MODEL_VARS in host
        and (record[MODEL_VARS] is None or host[MODEL_VARS] is None)
        and str(record.get("Id") or "").startswith(MODEL_VARS_LAZY_OWNERS)
    ):
        unset.add(MODEL_VARS)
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


def replay(host: Path, record_dir: Path, until_seq: int, capture_out: Path) -> list[dict[str, Any]]:
    """让宿主照记录重走，读回宿主一侧的比对输入。宿主拒绝重走（退出码 11）报 RecordError，出错退出报 HostError。"""
    command = [str(host), "lockstep", "--record", str(record_dir), "--until-seq", str(until_seq), "--capture-out", str(capture_out)]
    try:
        finished = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise HostError(f"宿主起不来：{error}") from error
    if finished.returncode == 11:
        raise RecordError(finished.stderr.strip())
    if finished.returncode not in (0, 10):
        raise HostError(f"宿主出错退出（{finished.returncode}）：{finished.stderr.strip()}")
    try:
        return read_events(capture_out)
    except (OSError, RecordError) as error:
        raise HostError(f"宿主没写出能读的比对输入：{error}") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="对拍比对：宿主照对拍记录重走，逐点比两边的规则状态。")
    parser.add_argument("--record", type=Path, required=True, help="记录 mod 的输出目录（里面有 events.jsonl.gz 和 profile_at_launch/）")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--host", type=Path, help="宿主的可执行文件：现场重走")
    source.add_argument("--host-capture", type=Path, help="已有的宿主一侧比对输入：不重走，直接比")
    parser.add_argument("--keep-capture", type=Path, help="现场重走时把宿主一侧的比对输入另存到这里")
    parser.add_argument("--trial", action="store_true", help="试录：只比到第一场战斗结束")
    args = parser.parse_args(argv)

    try:
        record = read_events(args.record / EVENTS_FILE)
        check_recorder_hooks(record)
        window = first_combat_window(record) if args.trial else window_of(record)
        if args.host_capture is not None:
            host = read_events(args.host_capture)
        else:
            with tempfile.TemporaryDirectory(prefix="neowmind-lockstep-") as scratch:
                host = replay(args.host, args.record, window.until_seq, args.keep_capture or Path(scratch) / "host.jsonl")
        result = compare(record, host, window)
    except OSError as error:
        print(f"拒绝比：读不了记录或比对输入：{error}", file=sys.stderr)
        return 2
    except RecordError as error:
        print(f"拒绝比：{error}", file=sys.stderr)
        return 2
    except HostError as error:
        print(error, file=sys.stderr)
        return 3
    print(result.describe())
    return 0 if result.passed else 1


def _short(value: Any, limit: int = 400) -> str:
    text = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    return text if len(text) <= limit else text[:limit] + "…"


if __name__ == "__main__":
    sys.exit(main())
