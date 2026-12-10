"""对存下的全部对拍记录重比：每份记录交给宿主照着重走、逐点比，全部通过才写通过记录。

试录只比到第一场战斗结束，正式记录比到各自有效范围的尽头。通过记录（JSON）绑定构建宿主的那份源码的 commit
（宿主程序集旁边、构建时写下的 build-source.txt）、宿主程序集和游戏主程序集的 SHA-256、每份记录开局时档案各文件的 SHA-256，
列出比了哪些记录、各比到哪里，写明正式记录的覆盖面是否达到硬下限。标准输出是覆盖报告（Markdown）：
每种房间、每种决策实际比到几次，没走过的列为未验证。做法见 docs/host-design.md 的"实机对拍"一节。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from neowmind import lockstep

TRIAL, FORMAL = "trial", "formal"
ROLE_NAMES = {TRIAL: "试录", FORMAL: "正式记录"}

# 硬下限，只算正式记录：局数、多数是哪个进阶、至少有一局是哪个进阶、要碰到的房间种类；另要至少一局进入第二幕（幕从 0 数，即第 1 幕）。
FORMAL_RUNS = (3, 5)
MAJORITY_ASCENSION, REQUIRED_ASCENSION = 0, 10
FLOOR_ROOM_TYPES = ("monster", "elite", "rest_site", "shop", "treasure", "event", "boss")
REPORTED_ROOM_TYPES = (*FLOOR_ROOM_TYPES, lockstep.ANCIENT)

# "正式对拍局要碰到的情形"（docs/host-design.md）：通过记录里的标识（coverage.situations 的键，unverified.situations、
# unverified.unjudged 里的项）对应覆盖报告和结果报告里显示的名字，顺序同文档。
SITUATION_LABELS = {
    "cards_exhausted": "打出会消耗的牌",
    "play_or_end_after_exhaust_in_same_turn": "同一回合消耗之后再出牌或结束回合",
    "multi_turn_combats": "多回合的战斗",
    "cards_played_while_previous_action_animates": "前一个动作还在播动画时连着出牌",
    "end_turn_with_actions_pending": "动作队列里还有没执行完的动作时按结束回合",
    "different_targets_in_one_combat": "同一场战斗换着打不同的敌人",
    "potion_targeting_enemy": "药水指向敌人",
    "potion_on_self": "对自己用的药水",
    "potion_discarded": "丢掉药水",
    "draw_pile_empty": "抽牌堆抽空",
    "discard_pile_shuffled_back": "弃牌堆洗回去",
    "choose_from_hand": "从手牌选牌",
    "choose_from_deck_upgrade": "从牌组选：升级",
    "choose_from_deck_removal": "从牌组选：删牌",
    "choose_from_deck_transformation": "从牌组选：变化",
    "card_taken_from_combat_reward": "战斗奖励里选牌",
    "card_reward_skipped": "跳过选牌奖励",
    "neow_option_kinds": "Neow 的不同选项（选过几种）",
    "multi_step_event_options": "事件里有多步选项的",
    "rest_site_rest": "休息点休息",
    "rest_site_smith": "休息点升级",
    "treasure_relic_taken": "宝箱选遗物",
    "treasure_skipped": "宝箱跳过",
    "shop_card_bought": "商店买牌",
    "shop_relic_bought": "商店买遗物",
    "shop_potion_bought": "商店买药水",
    "shop_card_removal": "商店删牌",
    "next_act": "进下一幕",
    "gold_reward_taken": "领金币奖励",
    "relic_reward_taken": "领遗物奖励",
    "potion_reward_taken": "领药水奖励",
    "rewards_skipped": "跳过一组奖励",
    "run_finished": "打到一局结束",
    "monster_move_chosen_by_rng": "怪物的下一招靠随机决定",
    "card_selection_cancelled": "选牌时取消",
}

# 上面的情形里比对程序从事件流判断不了有没有走过的，一律列为未验证。
UNJUDGED_SITUATIONS = ("monster_move_chosen_by_rng", "card_selection_cancelled")

# 商店里删牌的那一格：打开删牌界面后可以取消，选了牌才算删了。
SHOP_CARD_REMOVAL = "MerchantCardRemovalEntry"

# 退出码：0 全部通过且覆盖面达到硬下限；1 有记录不一致；2 拒绝比；3 宿主出错；4 全部通过但覆盖面没到硬下限（照写通过记录）。
EXIT_FLOOR_NOT_MET = 4


class SourceError(Exception):
    """通过记录绑不上源码。"""


@dataclass
class Compared:
    """一份记录比下来的样子。"""

    role: str
    record_dir: Path
    events_sha256: str
    events: list[dict[str, Any]]
    host: list[dict[str, Any]] | None = None
    result: lockstep.Result | None = None
    failure: str | None = None
    exit_code: int = 0

    @property
    def label(self) -> str:
        return f"{self.record_dir.parent.name}/{self.record_dir.name}"

    def started(self) -> dict[str, Any]:
        return next(e for e in self.events if e["kind"] == "run_started" and e.get("run") == 0)

    def in_range(self) -> list[dict[str, Any]]:
        """比到的那段：第 0 局里序号小于比到的位置的事件。"""
        assert self.result is not None
        cut = self.result.cut_seq()
        return [e for e in self.events if e.get("run") == 0 and e["seq"] < cut]

    def refused(self) -> set[int]:
        """记录里宿主照着点了、游戏没给的领奖励（宿主一侧记作 refused 的输入），记录里的序号。"""
        return {e["record_seq"] for e in self.host or [] if e["kind"] == "input" and e.get("how") == "refused"}


def load(role: str, record_dir: Path) -> tuple[Compared, str]:
    """读一份记录，只读这一次：拿去比的事件和通过记录里的摘要（events.jsonl.gz 的文件字节）出自同一份内容。
    另给出解压后写完整的那些行的摘要，认同一份记录用（同一条事件流换个 gzip 封装也是同一份）。读不了时报 OSError 或 RecordError。"""
    raw = (record_dir / lockstep.EVENTS_FILE).read_bytes()
    lines = lockstep.event_lines(raw, compressed=True)
    return Compared(role, record_dir, hashlib.sha256(raw).hexdigest(), lockstep.parse_events(lines)), hashlib.sha256(lines).hexdigest()


def compare_one(compared: Compared, host: Path, capture: Path) -> None:
    """让宿主照这份记录重走、逐点比，结论记在 compared 上。"""
    try:
        window = lockstep.first_combat_window(compared.events) if compared.role == TRIAL else lockstep.window_of(compared.events)
        compared.host = lockstep.replay(host, compared.record_dir, window.until_seq, capture)
        compared.result = lockstep.compare(compared.events, compared.host, window)
    except lockstep.RecordError as error:
        compared.failure, compared.exit_code = f"拒绝比：{error}", 2
    except lockstep.HostError as error:
        compared.failure, compared.exit_code = str(error), 3
    else:
        compared.exit_code = 0 if compared.result.passed else 1


def build_source(host: Path) -> tuple[str, bool]:
    """构建这个宿主的那份源码：宿主程序集旁边 build-source.txt 里的 commit，以及构建时工作区有没有改动（见 NeowMind.Host.csproj）。"""
    path = host.resolve().parent / "build-source.txt"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    fields = dict(line.split(" ", 1) for line in lines if " " in line)
    commit, dirty = fields.get("commit"), fields.get("dirty")
    if commit is None or commit == "unknown" or dirty not in ("true", "false"):
        raise SourceError(f"{path} 里没有构建时的 commit：宿主要在一份 git 检出里构建，通过记录才绑得上源码。")
    return commit, dirty == "true"


def checkout_source(directory: Path) -> tuple[str, bool]:
    """比对程序所在检出的 commit，以及工作区有没有改动（含未跟踪文件，和构建宿主时的判断一样）。"""
    head = subprocess.run(["git", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "-C", str(directory), "status", "--porcelain", "--untracked-files=normal"], capture_output=True, text=True, check=False)
    if head.returncode != 0 or status.returncode != 0:
        raise SourceError(f"比对程序不在一份 git 检出里（{directory}），通过记录绑不上它的源码。")
    return head.stdout.strip(), bool(status.stdout.strip())


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_counts(total: dict[str, int], counts: dict[str, int]) -> dict[str, int]:
    for key, n in counts.items():
        total[key] = total.get(key, 0) + n
    return total


def shuffle_counter(capture: dict[str, Any]) -> int | None:
    """洗牌用的随机流（整局随机流里的 Shuffle）用到第几个数。洗牌会前进它，把牌放到抽牌堆顶之类不会。"""
    rngs = ((capture.get("net_state") or {}).get("Rng") or {}).get("Rngs") or []
    return next((rng.get("counter") for name, rng in rngs if name == "Shuffle"), None)


def chose_cards(result: dict[str, Any]) -> bool:
    """选牌结果里有选中的牌：按选项序号（负数是没选）、按牌组里的牌、按本场战斗的牌，三种形式里有一个有效的选择。"""
    return any(index >= 0 for index in result.get("indexes") or []) or bool(result.get("deckCards")) or bool(result.get("combatCards"))


def situations(events: list[dict[str, Any]], refused: set[int]) -> dict[str, int]:
    """数"正式对拍局要碰到的情形"里能从事件流判断的部分（细分的计数，汇总成表见 situation_rows）。
    refused 是游戏没给的领奖励点击（记录里的序号），不算领到。"""
    counts: dict[str, int] = {}

    def add(name: str) -> None:
        counts[name] = counts.get(name, 0) + 1

    pending: set[int] = set()  # 玩家排进队列、还没执行完的战斗动作
    previous: tuple[tuple[int, int], int, dict[str, int], int | None] | None = None  # 上一个战斗中的比对点：哪场战斗（幕、层）、回合、各牌堆张数、洗牌随机流
    history_seen: dict[tuple[int, int], int] = {}  # 每场战斗的战斗历史已经看过几条
    exhausting: dict[tuple[int, int], set[Any]] = {}  # 每场战斗里打完、结果牌堆是消耗堆、还没进消耗堆的牌（联机牌号）
    exhaust_turns: set[tuple[tuple[int, int], int]] = set()
    longest: dict[tuple[int, int], int] = {}  # 每场战斗打到第几回合
    targets: dict[tuple[int, int], set[int]] = {}  # 每场战斗执行完、没被取消的出牌指向过的敌人
    aimed: dict[int, tuple[tuple[int, int], int]] = {}  # 排进队列、指向敌人的出牌（动作编号，恢复换号后用新编号）：哪场战斗、指向谁
    queue = lockstep.ActionQueue()  # 认恢复执行的动作原来是哪个
    removal: dict[str, Any] | None = None  # 商店里点了删牌、还没等到选牌结果的那次购买
    event_steps: tuple[str | None, int] | None = None  # 当前事件和在里面选了几次
    card_reward: tuple[int, list[dict[str, Any]]] | None = None  # 最近一次选牌奖励：摆出几张牌、额外选项
    for event in lockstep.outermost_requests(events):
        kind = event["kind"]
        renumbered = queue.see(event)
        if renumbered is not None and renumbered[0] in aimed:
            aimed[renumbered[1]] = aimed.pop(renumbered[0])
        if kind == "action_enqueued":
            action = event["action"]
            net = action.get("net_action") or {}
            if action["type"] == "UsePotionAction":
                add("用药水对自己" if net.get("targetPlayerId") is not None else "用药水指向敌人" if net.get("targetId") is not None else "用药水不指定目标")
            elif action["type"] == "DiscardPotionGameAction":
                add("丢药水")
            if event.get("in_combat"):
                busy = any(other != action["id"] for other in pending)
                if busy and action["type"] == "PlayCardAction":
                    add("前一个动作没完时连着出牌")
                if busy and action["type"] == "EndPlayerTurnAction":
                    add("队列没空时按结束回合")
                if action.get("player_driven"):
                    pending.add(action["id"])
                if action["type"] == "PlayCardAction" and net.get("targetId") is not None and previous is not None:
                    aimed[action["id"]] = (previous[0], net["targetId"])
        elif kind == "action_executed":
            pending.discard(event["action"]["id"])
            aim = aimed.pop(event["action"]["id"], None)
            if aim is not None and event["action"].get("state") != "Canceled":
                targets.setdefault(aim[0], set()).add(aim[1])
        elif kind == "capture" and (event.get("location") or {}).get("room") == "CombatRoom":
            players = (event.get("net_state") or {}).get("Players") or []
            if players:
                location = event["location"]
                battle = (location["act"], location["act_floor"])
                turn = players[0].get("turnNumber") or 0
                piles = {pile["pileType"]: len(pile["cards"]) for pile in players[0].get("piles") or []}
                shuffles = shuffle_counter(event)
                longest[battle] = max(longest.get(battle, 0), turn)
                # 战斗历史一场战斗里只往后加。打出的牌在"打完"那条之后才按出牌时定好的结果牌堆移走，
                # 结果牌堆是消耗堆的那张随后被消耗才算（CardModel.OnPlayWrapper）。
                entries = ((event.get("extra") or {}).get("history") or {}).get("_entries") or []
                pending_exhaust = exhausting.setdefault(battle, set())
                for entry in entries[history_seen.get(battle, 0) :]:
                    card = ((entry.get("CardPlay") or {}).get("Card") or entry.get("Card") or {}).get("combat_card_id")
                    if entry.get("$type") == "CardPlayFinishedEntry" and entry["CardPlay"].get("ResultPile") == "Exhaust":
                        pending_exhaust.add(card)
                    elif entry.get("$type") == "CardExhaustedEntry":
                        exhaust_turns.add((battle, entry.get("RoundNumber")))
                        if card in pending_exhaust:
                            pending_exhaust.discard(card)
                            add("打出的牌被消耗")
                history_seen[battle] = len(entries)
                if previous is not None and previous[0] == battle:
                    before = previous[2]
                    if piles.get("Draw", 0) == 0 and before.get("Draw", 0) > 0:
                        add("抽牌堆抽空")
                    # 弃牌堆整个洗回抽牌堆：洗牌随机流前进了，弃牌堆从有牌变空。
                    if before.get("Discard", 0) > 0 and piles.get("Discard", 0) == 0 and None not in (shuffles, previous[3]) and shuffles > previous[3]:
                        add("弃牌堆洗回抽牌堆")
                previous = (battle, turn, piles, shuffles)
        elif kind == "decision":
            removal = None
            type_ = event["action"]["type"]
            if event.get("in_combat") and previous is not None and (previous[0], previous[1]) in exhaust_turns and type_ in ("PlayCardAction", "EndPlayerTurnAction"):
                add("同一回合消耗之后再出牌或结束回合")
            if type_ == "VoteForMapCoordAction":
                event_steps = None
        elif kind == "event_option":
            event_id = event["event"].get("Id")
            steps = event_steps[1] + 1 if event_steps is not None and event_steps[0] == event_id else 1
            if steps == 2:
                add("事件里多步选项")
            event_steps = (event_id, steps)
            if event_id == "EVENT.NEOW":
                options = event["event"].get("_currentOptions") or []
                add(f"Neow 选项 {options[event['index']].get('TextKey') if event['index'] < len(options) else event['index']}")
        elif kind == "choice_request":
            add(lockstep.occasion_label(event))
        elif kind == "choice_result" and removal is not None:
            # 删牌按随后的选牌结果算：选了牌是删了，取消（没选）不算。
            if chose_cards(event["result"]):
                add(lockstep.occasion_label(removal))
            removal = None
        elif kind == "choice_options" and event.get("screen") == "NCardRewardSelectionScreen":
            card_reward = (len(event["args"].get("options") or []), event["args"].get("extraOptions") or [])
        elif kind == "choice_result" and card_reward is not None:
            shown, extra = card_reward
            indexes = event["result"].get("indexes") or []
            # 序号小于摆出的牌数是选了那张牌，其余是额外选项（跳过、献祭等），见 NCardRewardSelectionScreen.OptionSelected。
            if indexes and indexes[0] < shown:
                add("选牌奖励选了牌")
            elif indexes and indexes[0] < shown + len(extra):
                add(f"选牌奖励额外选项 {extra[indexes[0] - shown].get('OptionId')}")
            card_reward = None
        elif kind == "reward_select" and event["seq"] in refused:
            continue
        elif kind == "merchant_purchase" and event["entry"].get("$type") == SHOP_CARD_REMOVAL:
            removal = event
        elif kind in ("rest_option", "treasure_pick", "merchant_purchase", "reward_select"):
            add(lockstep.occasion_label(event))
        elif kind in ("reward_skip", "act_ready", "run_ended"):
            add(kind)
    for turns in longest.values():
        if turns >= 2:
            add("多回合的战斗")
    for seen in targets.values():
        if len(seen) >= 2:
            add("同一场战斗打过不同的敌人")
    return counts


def situation_rows(totals: dict[str, int]) -> list[tuple[str, int]]:
    """"正式对拍局要碰到的情形"里能判断的各项（标识见 SITUATION_LABELS）走到了几次，顺序同 docs/host-design.md。"""

    def chosen(predicate: Callable[[str], bool]) -> int:
        return sum(n for key, n in totals.items() if key.startswith("选牌 ") and predicate(key.removeprefix("选牌 ")))

    return [
        ("cards_exhausted", totals.get("打出的牌被消耗", 0)),
        ("play_or_end_after_exhaust_in_same_turn", totals.get("同一回合消耗之后再出牌或结束回合", 0)),
        ("multi_turn_combats", totals.get("多回合的战斗", 0)),
        ("cards_played_while_previous_action_animates", totals.get("前一个动作没完时连着出牌", 0)),
        ("end_turn_with_actions_pending", totals.get("队列没空时按结束回合", 0)),
        ("different_targets_in_one_combat", totals.get("同一场战斗打过不同的敌人", 0)),
        ("potion_targeting_enemy", totals.get("用药水指向敌人", 0)),
        ("potion_on_self", totals.get("用药水对自己", 0)),
        ("potion_discarded", totals.get("丢药水", 0)),
        ("draw_pile_empty", totals.get("抽牌堆抽空", 0)),
        ("discard_pile_shuffled_back", totals.get("弃牌堆洗回抽牌堆", 0)),
        ("choose_from_hand", chosen(lambda method: method.startswith("FromHand"))),
        ("choose_from_deck_upgrade", chosen(lambda method: method == "FromDeckForUpgrade")),
        ("choose_from_deck_removal", chosen(lambda method: method == "FromDeckForRemoval")),
        ("choose_from_deck_transformation", chosen(lambda method: method == "FromDeckForTransformation")),
        ("card_taken_from_combat_reward", totals.get("选牌奖励选了牌", 0)),
        ("card_reward_skipped", totals.get("选牌奖励额外选项 Skip", 0)),
        ("neow_option_kinds", sum(1 for key in totals if key.startswith("Neow 选项 "))),
        ("multi_step_event_options", totals.get("事件里多步选项", 0)),
        ("rest_site_rest", totals.get("休息点 HealRestSiteOption", 0)),
        ("rest_site_smith", totals.get("休息点 SmithRestSiteOption", 0)),
        ("treasure_relic_taken", totals.get("宝箱 选遗物", 0)),
        ("treasure_skipped", totals.get("宝箱 跳过", 0)),
        ("shop_card_bought", totals.get("商店 MerchantCardEntry", 0)),
        ("shop_relic_bought", totals.get("商店 MerchantRelicEntry", 0)),
        ("shop_potion_bought", totals.get("商店 MerchantPotionEntry", 0)),
        ("shop_card_removal", totals.get(f"商店 {SHOP_CARD_REMOVAL}", 0)),
        ("next_act", totals.get("act_ready", 0)),
        ("gold_reward_taken", totals.get("领奖励 GoldReward", 0)),
        ("relic_reward_taken", totals.get("领奖励 RelicReward", 0)),
        ("potion_reward_taken", totals.get("领奖励 PotionReward", 0)),
        ("rewards_skipped", totals.get("reward_skip", 0)),
        ("run_finished", totals.get("run_ended", 0)),
    ]


def hard_floor(formal: list[Compared]) -> list[dict[str, Any]]:
    """硬下限的各条，只算正式记录：条件、实际、达到没有。"""
    ascensions = [c.started().get("ascension") for c in formal]
    rooms = rooms_total(formal)
    farthest = max((c.result.max_act for c in formal if c.result is not None and c.result.max_act is not None), default=None)
    low, high = FORMAL_RUNS
    conditions = [
        (f"正式记录 {low}–{high} 局", f"{len(formal)} 局", low <= len(formal) <= high),
        (f"多数是进阶 {MAJORITY_ASCENSION}", f"进阶 {MAJORITY_ASCENSION} 共 {ascensions.count(MAJORITY_ASCENSION)} 局", ascensions.count(MAJORITY_ASCENSION) * 2 > len(formal)),
        (f"至少 1 局进阶 {REQUIRED_ASCENSION}", f"进阶 {REQUIRED_ASCENSION} 共 {ascensions.count(REQUIRED_ASCENSION)} 局", ascensions.count(REQUIRED_ASCENSION) >= 1),
        ("至少一局进入第二幕", "没比到任何幕" if farthest is None else f"最远比到第 {farthest} 幕（从 0 数）", farthest is not None and farthest >= 1),
    ] + [(f"碰到 {room}", f"{rooms.get(room, 0)} 个", rooms.get(room, 0) >= 1) for room in FLOOR_ROOM_TYPES]
    return [{"condition": name, "actual": actual, "met": met} for name, actual, met in conditions]


def rooms_total(outcomes: Iterable[Compared]) -> dict[str, int]:
    total: dict[str, int] = {}
    for c in outcomes:
        if c.result is not None:
            add_counts(total, c.result.rooms)
    return total


def coverage_of(outcomes: list[Compared]) -> dict[str, Any]:
    """全部记录合起来比到的：房间（按种类）、各房间里的决策、要碰到的情形，以及没走过、列为未验证的。"""
    decisions: dict[str, dict[str, int]] = {}
    compared_kinds: set[str] = set()
    totals: dict[str, int] = {}
    for c in outcomes:
        assert c.result is not None
        for room, labels in c.result.coverage.items():
            add_counts(decisions.setdefault(room, {}), labels)
        compared_kinds |= set(c.result.compared)
        add_counts(totals, situations(c.in_range(), c.refused()))
    rooms = rooms_total(outcomes)
    rows = situation_rows(totals)
    return {
        "rooms": rooms,
        "decisions": decisions,
        "situations": dict(rows),
        "unverified": {
            "rooms": [room for room in REPORTED_ROOM_TYPES if rooms.get(room, 0) == 0],
            "occasions": [kind for kind in lockstep.OCCASION_KINDS if kind not in compared_kinds],
            "situations": [situation for situation, n in rows if n <= 0],
            "unjudged": list(UNJUDGED_SITUATIONS),
        },
    }


def record_entry(c: Compared) -> dict[str, Any]:
    assert c.result is not None
    started = c.started()
    return {
        "role": c.role,
        "record": str(c.record_dir.resolve()),
        "events_sha256": c.events_sha256,
        "seed": started.get("seed"),
        "ascension": started.get("ascension"),
        "character": started.get("character"),
        "range_until_seq": c.result.window.until_seq,
        "range": c.result.window.reason,
        "compared_until_seq": c.result.cut_seq(),
        "host_end": c.result.host_end.get("reason"),
        "profile_sha256": lockstep.profile_sha256(c.events),
        "compared_points": dict(sorted(c.result.compared.items())),
        "compared_actions": c.result.actions,
        "rooms": dict(sorted(c.result.rooms.items())),
        "max_act": c.result.max_act,
    }


def table(header: list[str], rows: Iterable[Iterable[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def report(passed: dict[str, Any], outcomes: list[Compared]) -> str:
    """覆盖报告（Markdown）。"""
    coverage = passed["coverage"]
    labels = [c.label for c in outcomes]
    parts = [
        "# 对拍重比的覆盖报告",
        f"宿主源码 commit {passed['source_commit']}{'（构建时工作区有改动）' if passed['source_dirty'] else ''}；"
        f"游戏 {passed['game_version']}，主程序集 SHA-256 {passed['main_assembly_sha256']}。"
        f"全部 {len(outcomes)} 份记录逐点比对通过；硬下限{'达到' if passed['hard_floor']['met'] else '没达到'}。",
        "## 每份记录",
        table(
            ["记录", "种类", "种子", "进阶", "比到", "房间数", "最远的幕（从 0 数）", "对齐的比对点", "按编号比的动作事件"],
            [
                [c.label, ROLE_NAMES[c.role], e["seed"], e["ascension"], e["range"], sum(e["rooms"].values()), e["max_act"], sum(e["compared_points"].values()), e["compared_actions"]]
                for c, e in zip(outcomes, passed["records"])
            ],
        ),
        "## 房间（比到的，按种类数）",
        table(
            ["房间", *labels, "正式记录合计", "全部合计"],
            [
                [room, *(c.result.rooms.get(room, 0) for c in outcomes if c.result is not None), passed["formal_rooms"].get(room, 0), coverage["rooms"].get(room, 0)]
                for room in (*REPORTED_ROOM_TYPES, *sorted(set(coverage["rooms"]) - set(REPORTED_ROOM_TYPES)))
            ],
        ),
        "## 决策（比到的，按房间，全部记录合计）",
        table(["房间", "决策", "次数"], [[room, label, n] for room, row in sorted(coverage["decisions"].items()) for label, n in sorted(row.items())]),
        "## 硬下限（只算正式记录）",
        table(["条件", "实际", "结论"], [[c["condition"], c["actual"], "达到" if c["met"] else "**没达到**"] for c in passed["hard_floor"]["conditions"]]),
        "## 要碰到的情形（全部记录合计）",
        table(["情形", "次数"], [[SITUATION_LABELS[situation], n] for situation, n in coverage["situations"].items()]),
        "## 未验证",
    ]
    unverified = coverage["unverified"]
    parts.append(
        "\n".join(
            [
                f"- 没比到的房间：{'、'.join(unverified['rooms']) or '无'}",
                f"- 没比到的场合：{'、'.join(unverified['occasions']) or '无'}",
                f"- 没走到的情形：{'、'.join(SITUATION_LABELS[s] for s in unverified['situations']) or '无'}",
                f"- 比对程序判断不了有没有走到、按未验证算的情形：{'、'.join(SITUATION_LABELS[s] for s in unverified['unjudged'])}",
            ]
        )
    )
    return "\n\n".join(parts) + "\n"


def capture_name(index: int, role: str) -> str:
    """第 index 份记录（从 0 数）的宿主一侧比对输入的文件名。"""
    return f"{index:02d}-{role}.host.jsonl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="对存下的全部对拍记录重比；全部通过时写通过记录，标准输出是覆盖报告。")
    parser.add_argument("--host", type=Path, required=True, help="宿主的可执行文件；它旁边要有构建时写下的 build-source.txt")
    parser.add_argument("--formal", type=Path, nargs="+", required=True, help="正式对拍记录（记录 mod 的输出目录），各比到有效范围的尽头")
    parser.add_argument("--trial", type=Path, nargs="+", required=True, help="保留下来的试录（记录 mod 的输出目录），只比到第一场战斗结束")
    parser.add_argument("--out", type=Path, required=True, help="通过记录（JSON），要是还不存在的路径；全部通过时才新建")
    parser.add_argument("--keep-captures", type=Path, help="把每份记录的宿主一侧比对输入存到这个目录")
    args = parser.parse_args(argv)
    # 通过记录只写到还不存在的路径：那里已有东西（含上次的通过记录）或看不了就拒绝比，什么都不删、不覆盖。
    # 所以 --out 处有通过记录，就是写它的那次重比全部通过了；没通过、被拒绝或命令写错的重比都不会在那里留下通过记录。
    try:
        args.out.lstat()
    except FileNotFoundError:
        pass
    except OSError as error:
        print(f"拒绝比：看不了 {args.out}：{error}", file=sys.stderr)
        return 2
    else:
        print(f"拒绝比：{args.out} 处已有东西；通过记录只新建，上次的通过记录要先挪走，或者换一个 --out。", file=sys.stderr)
        return 2
    inputs = [(TRIAL, path) for path in args.trial] + [(FORMAL, path) for path in args.formal]

    host_assembly = args.host.resolve().with_name(f"{args.host.resolve().stem}.dll")
    try:
        source_commit, source_dirty = build_source(args.host)
        comparer_commit, comparer_dirty = checkout_source(Path(__file__).resolve().parent)
        if not host_assembly.is_file():
            raise SourceError(f"宿主的可执行文件旁边没有它的程序集 {host_assembly.name}。")
    except SourceError as error:
        print(f"拒绝比：{error}", file=sys.stderr)
        return 2
    if comparer_commit != source_commit:
        print(f"拒绝比：宿主是在 commit {source_commit} 上构建的，比对程序在 commit {comparer_commit} 上；要在同一个 commit 上重比。", file=sys.stderr)
        return 2

    outcomes: list[Compared] = []
    seen: dict[str, Path] = {}
    for role, record_dir in inputs:
        try:
            compared, stream = load(role, record_dir)
        except (OSError, lockstep.RecordError) as error:
            print(f"拒绝比：读不了记录 {record_dir}：{error}", file=sys.stderr)
            return 2
        # 记录 mod 的挂钩没装上：读出记录后第一个查，在其他拒绝的原因和宿主重走之前。
        try:
            lockstep.check_recorder_hooks(compared.events)
        except lockstep.RecordError as error:
            print(f"拒绝比：{record_dir}：{error}", file=sys.stderr)
            return 2
        if stream in seen:
            print(f"拒绝比：{record_dir} 和 {seen[stream]} 是同一份记录（解压后的事件流相同），一份记录只能算一次。", file=sys.stderr)
            return 2
        seen[stream] = record_dir
        outcomes.append(compared)
    with tempfile.TemporaryDirectory(prefix="neowmind-lockstep-all-") as scratch:
        captures = args.keep_captures or Path(scratch)
        captures.mkdir(parents=True, exist_ok=True)
        for index, compared in enumerate(outcomes):
            compare_one(compared, args.host, captures / capture_name(index, compared.role))
            verdict = compared.failure if compared.result is None else compared.result.describe()
            print(f"== {ROLE_NAMES[compared.role]} {compared.record_dir}\n{verdict}", file=sys.stderr)
    failed = [c for c in outcomes if c.exit_code != 0]
    if failed:
        print(f"未通过：{'、'.join(c.label for c in failed)}；不写通过记录。", file=sys.stderr)
        return failed[0].exit_code

    formal = [c for c in outcomes if c.role == FORMAL]
    conditions = hard_floor(formal)
    game = next(e for e in outcomes[0].events if e["kind"] == "launch")["game"]
    passed = {
        "check": "lockstep",
        "passed": True,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit,
        "source_dirty": source_dirty,
        "comparer_commit": comparer_commit,
        "comparer_dirty": comparer_dirty,
        "host_assembly_sha256": sha256_of(host_assembly),
        "main_assembly_sha256": game["main_assembly_sha256"],
        "game_version": game["version"],
        "records": [record_entry(c) for c in outcomes],
        "hard_floor": {"met": all(c["met"] for c in conditions), "conditions": conditions},
        "formal_rooms": rooms_total(formal),
        "coverage": coverage_of(outcomes),
    }
    # 只新建：重比期间 --out 处有了东西（例如同一个落盘文件的一份比对输入）就不写；写到一半出错时删掉自己刚建的文件。
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        written = args.out.open("x", encoding="utf-8")
    except OSError as error:
        print(f"拒绝比：通过记录写不进 {args.out}（只新建，不覆盖已有的东西）：{error}", file=sys.stderr)
        return 2
    try:
        with written:
            written.write(json.dumps(passed, ensure_ascii=False, indent=2) + "\n")
    except OSError as error:
        print(f"拒绝比：通过记录写不进 {args.out}：{error}", file=sys.stderr)
        try:
            args.out.unlink(missing_ok=True)
        except OSError as cleanup:
            print(f"刚建的 {args.out} 也删不掉，里面不是完整的通过记录：{cleanup}", file=sys.stderr)
        return 2
    print(report(passed, outcomes), end="")
    met = passed["hard_floor"]["met"]
    print(f"全部通过；硬下限{'达到' if met else '没达到'}；通过记录写在 {args.out}。", file=sys.stderr)
    return 0 if met else EXIT_FLOOR_NOT_MET


if __name__ == "__main__":
    sys.exit(main())
