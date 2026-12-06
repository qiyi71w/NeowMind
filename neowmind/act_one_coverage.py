"""统计第一幕的走向：每种房间、每种决策场合各走到了几次。

读宿主 ``serve --trace-dir`` / ``replay --trace-out`` / ``check-scenario --trace-dir`` 写的走向文件。一个文件一局，四种行：

- ``room <房间种类> <地图点种类> depth <房间栈深度> act <幕> floor <层>``：进了一个房间（事件里打的战斗栈深度是 2）；
- ``step <步序> <当前房间种类> <场合> auto|choice <所选动作的标签>``：一步；
- ``potion_reward_blocked``：下一步的奖励里有药水，药水栏却是满的；
- ``end <结局> act <幕> floor <层>``：一局结束。

开局的 Neow 房间在第一行 ``room`` 之前，不算地图上的房间，它里面的选择也不算事件里的嵌套选择。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

# 七种房间（地图上走进去的，房间栈深度 1）。
ROOMS = ("Monster", "Elite", "RestSite", "Shop", "Treasure", "Event", "Boss")

# 必须各走到至少一次的决策场合。
OCCASIONS = (
    "combat_reward",
    "card_reward",
    "bundle_pick",
    "card_pick",
    "use_potion",
    "discard_potion",
    "potion_replace",
    "route_choice",
    "event_nested",
    "shop_buy",
    "shop_remove",
    "treasure_take",
    "treasure_skip",
    "boss_won",
)

# 休息点原版会给的各个选项（联机才有的 MEND 除外）。
REST_OPTIONS = ("HEAL", "SMITH", "LIFT", "COOK", "DIG", "KINDLE", "CLONE", "HATCH")

_COMBAT_ROOMS = {"Monster", "Elite", "Boss"}
_NESTED_OCCASIONS = {"CardSelection", "Bundle", "CardReward", "Rewards"}


def count_trace(lines: Iterable[str]) -> Counter[str]:
    """一局走向里各项的次数。"""
    counts: Counter[str] = Counter()
    on_map = False
    event_options = 0
    blocked = False
    freed_slot = False
    removing = False
    for raw in lines:
        parts = raw.split()
        if not parts:
            continue
        kind = parts[0]
        if kind == "room":
            on_map = True
            if parts[4] == "1":
                counts[f"room:{parts[1]}"] += 1
                event_options = 0
            blocked = freed_slot = removing = False
            continue
        if kind == "potion_reward_blocked":
            blocked = True
            continue
        if kind == "end":
            if parts[1] == "CoverageEnd":
                counts["boss_won"] += 1
            continue
        if kind != "step":
            continue
        room, occasion, mode, label = parts[2], parts[3], parts[4], " ".join(parts[5:])
        counts[f"occasion:{occasion}"] += 1
        action = parts[5] if len(parts) > 5 else ""
        if occasion == "Rewards" and room in _COMBAT_ROOMS:
            counts["combat_reward"] += 1
        if occasion == "CardReward":
            counts["card_reward"] += 1
        if occasion == "Bundle":
            counts["bundle_pick"] += 1
        if occasion == "CardSelection" and action == "pick":
            counts["card_pick"] += 1
        # 商店删牌要手动确认：确认了才删成，取消或跳过就没删。
        if removing and occasion == "CardSelection" and action in ("confirm", "cancel", "skip"):
            if action == "confirm":
                counts["shop_remove"] += 1
            removing = False
        if action == "use_potion":
            counts["use_potion"] += 1
        if action == "discard_potion":
            counts["discard_potion"] += 1
        if blocked and action in ("use_potion", "discard_potion"):
            freed_slot = True
        if freed_slot and label.startswith("take_reward model:POTION."):
            counts["potion_replace"] += 1
            blocked = freed_slot = False
        # 地图和事件这两个场合也给药水的候选动作，药水那几步不算选路，也不算事件里的选项。
        if occasion == "Map" and mode == "choice" and action == "travel":
            counts["route_choice"] += 1
        if on_map and room == "Event":
            event_option = occasion == "EventOption" and action == "option"
            if occasion in _NESTED_OCCASIONS or (event_option and event_options > 0):
                counts["event_nested"] += 1
            if event_option:
                event_options += 1
        if action in ("buy_card", "buy_relic", "buy_potion"):
            counts["shop_buy"] += 1
            counts[f"shop:{action}"] += 1
        if action == "remove_card":
            removing = True
        if action == "rest_option":
            counts[f"rest:{parts[6]}"] += 1
        if action == "take_relic":
            counts["treasure_take"] += 1
        if action == "skip_relic":
            counts["treasure_skip"] += 1
    return counts


def count_traces(paths: Iterable[Path]) -> Counter[str]:
    """多局走向的合计。"""
    total: Counter[str] = Counter()
    for path in paths:
        total.update(count_trace(path.read_text(encoding="utf-8").splitlines()))
    return total


def missing(counts: Counter[str]) -> list[str]:
    """清单里一次也没走到的项。"""
    required = [f"room:{room}" for room in ROOMS] + list(OCCASIONS) + [f"rest:{option}" for option in REST_OPTIONS]
    return [item for item in required if counts[item] == 0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="统计宿主走向文件里每种房间和决策场合走到的次数")
    parser.add_argument("trace_dirs", nargs="+", type=Path, help="放走向文件（*.trace）的目录，或者单个走向文件")
    arguments = parser.parse_args(argv)
    paths: list[Path] = []
    for entry in arguments.trace_dirs:
        paths.extend(sorted(entry.glob("*.trace")) if entry.is_dir() else [entry])
    counts = count_traces(paths)
    print(json.dumps({"runs": len(paths), "counts": dict(sorted(counts.items())), "missing": missing(counts)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
