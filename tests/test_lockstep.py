"""对拍比对程序：用手工拼的小事件流测对齐、缺项、不比的字段和有效范围。"""

import copy
import gzip
import re
import zlib
from pathlib import Path
from typing import Any

import pytest

from neowmind import lockstep

GAME = {"version": "v0.111.1", "main_assembly_sha256": "ab" * 32}
PROFILE = [{"path": "default/1/settings.save", "sha256": "cd" * 32, "bytes": 1}]
CARDS = [{"$type": "Bash", "Id": "CARD.BASH"}, {"$type": "Anger", "Id": "CARD.ANGER"}]
# 记录 mod 启动时各挂钩装没装上：error 是 null 表示装上了。
PATCHES = [{"target": "MegaCrit.Sts2.Core.Commands.CardSelectCmd.FromHand", "error": None}, {"target": "MegaCrit.Sts2.Core.Runs.RunManager.OnEnded", "error": None}]


def capture(seq: int, source: str, context: str | None, *, action_id: int | None = None, checksum_id: int | None = None) -> dict[str, Any]:
    point: dict[str, Any] = {"source": source, "context": context, "action_id": action_id}
    if checksum_id is not None:
        point["checksum_id"] = checksum_id
    return {
        "seq": seq,
        "kind": "capture",
        "run": 0,
        "ms": seq * 10,
        "point": point,
        "in_combat": True,
        "location": {"act": 0, "act_floor": 2, "map_coord": None, "room": "CombatRoom"},
        "net_state": {"Players": [{"playerId": 1, "turnNumber": 1, "phase": "Play"}]},
        "extra": {
            "players": [{"net_id": 1}],
            "combat": {"$type": "CombatState"},
            "creatures": [],
            "powers": [],
            "history": {"$type": "CombatHistory", "_entries": [{"$type": "CardExhaustedEntry", "Card": {"$card": "CARD.X"}}]},
            "monsters": [{"_rng": {"_counter": 0}, "_cachedAnimationName": None, "_executionTask": {"$skip": "Task`1"}}],
            # 待执行动作的快照：在一个动作上的时点，那个动作还在队列里（执行到最后一刻已是 Finished）。
            "action_queues": {"_actionQueues": [{"actions": [{"Id": action_id, "State": "Finished"}]}] if action_id is not None else []},
        },
    }


def action(seq: int, kind: str, action_id: int, type_: str = "PlayCardAction") -> dict[str, Any]:
    return {"seq": seq, "kind": kind, "run": 0, "ms": 0, "in_combat": True, "action": {"type": type_, "id": action_id, "owner": 1, "state": "Finished"}}


def make_record(victory: bool | None = None) -> list[dict[str, Any]]:
    """事件序号与下标相同。给了 victory 时这一局在领完奖励之后结束（run_ended），再退到主菜单。"""
    record = [
        {"seq": 0, "kind": "launch", "run": -1, "ms": 0, "game": GAME, "profile_copy": PROFILE, "patches": copy.deepcopy(PATCHES)},
        {"seq": 1, "kind": "run_started", "run": 0, "ms": 0, "from_save": False, "loaded_mods": ["NeowMindRecorder"], "players": [{"net_id": 1}]},
        action(2, "action_enqueued", 2),
        capture(3, "checksum", "finished action execution PlayCardAction card: CARD.X (123) index: 0", action_id=2, checksum_id=0),
        action(4, "action_executed", 2),
        action(5, "action_enqueued", 3, "EndPlayerTurnAction"),
        capture(6, "action_boundary", "EndPlayerTurnAction", action_id=3),
        action(7, "action_executed", 3, "EndPlayerTurnAction"),
        capture(8, "checksum", "After player turn phase one end", checksum_id=1),
        {"seq": 9, "kind": "choice_options", "run": 0, "ms": 0, "screen": "NChooseACardSelectionScreen", "method": "ShowScreen", "args": {"cards": copy.deepcopy(CARDS)}},
        {"seq": 10, "kind": "choice_result", "run": 0, "ms": 0, "player": 1, "choice_id": 0, "result": {"type": "Index", "indexes": [0]}},
        {"seq": 11, "kind": "rewards_offered", "run": 0, "ms": 0, "set": {}},
        {"seq": 12, "kind": "reward_select", "run": 0, "ms": 0, "reward": {"$type": "GoldReward"}},
        {"seq": 13, "kind": "main_menu", "run": 0, "ms": 0},
    ]
    if victory is not None:
        record[13:] = [{"seq": 13, "kind": "run_ended", "run": 0, "ms": 0, "victory": victory}, {"seq": 14, "kind": "main_menu", "run": 0, "ms": 0}]
    return record


def make_host(record: list[dict[str, Any]], *, reason: str = "record_end", next_record_seq: int | None = None) -> list[dict[str, Any]]:
    """宿主照记录重走时会写出的比对输入：同样的比对点，信封不同；默认用完记录里的输入后停下。为方便写测试，抄过来的事件沿用记录里的序号。"""
    until = lockstep.window_of(record).until_seq
    host: list[dict[str, Any]] = [
        {"seq": -2, "kind": "host_lockstep", "game": GAME, "profile_sha256": {"settings.save": "cd" * 32}, "until_seq": until},
        {"seq": -1, "kind": "host_run_started", "local_net_id": 1},
    ]
    for event in record:
        if event["kind"] in ("capture", "decision", "action_enqueued", "action_executed", "rewards_offered", "reward_select", "choice_request"):
            copied = copy.deepcopy(event)
            copied.pop("run")
            copied.pop("ms")
            if copied["kind"] == "capture":
                copied["point"]["context"] = copied["point"]["context"].replace("(123)", "(987)")
            host.append(copied)
        elif event["kind"] == "choice_options" and "bundles" not in event["args"]:
            # 整包选牌时宿主不写摆出的牌：几包牌在选牌请求的参数里。
            args = event["args"]
            offer = {"seq": event["seq"], "kind": "choice_offer", "cards": copy.deepcopy(args.get("cards", args.get("options")))}
            if "extraOptions" in args:
                offer["extra_options"] = copy.deepcopy(args["extraOptions"])
            host.append(offer)
    host.append({"seq": 1000, "kind": "host_end", "reason": reason, "message": None, "next_record_seq": next_record_seq})
    return host


def at(events: list[dict[str, Any]], seq: int) -> dict[str, Any]:
    return next(e for e in events if e["seq"] == seq)


def test_identical_points_pass_and_report_coverage() -> None:
    record = make_record()
    result = lockstep.compare(record, make_host(record))
    assert result.passed, result.describe()
    assert result.compared == {"capture": 3, "choice_offer": 1, "rewards_offered": 1, "reward_select": 1}
    assert result.actions == 4
    assert result.uncovered == []
    assert result.coverage == {"CombatRoom": {"比对点 checksum": 2, "比对点 action_boundary": 1, "rewards_offered": 1, "领奖励 GoldReward": 1}}
    assert "仍未验证的场合：decision" in result.describe()


def test_registered_timestamps_and_lazy_caches_do_not_count() -> None:
    record = make_record()
    host = make_host(record)
    for event in record:
        event["ms"] += 1000
    at(record, 3)["run_save"] = {"save_time": 1, "start_time": 2, "run_time": 3, "seed": "S"}
    at(host, 3)["run_save"] = {"save_time": 9, "start_time": 8, "run_time": 7, "seed": "S"}
    at(record, 3)["extra"]["monsters"][0]["_cachedAnimationName"] = "attack"
    at(record, 3)["extra"]["monsters"][0]["_executionTask"] = {"$skip": "AsyncStateMachineBox`1"}
    assert lockstep.compare(record, host).passed


def test_a_cache_computed_on_both_sides_is_still_compared() -> None:
    record = make_record()
    host = make_host(record)
    at(record, 3)["extra"]["monsters"][0]["_cachedAnimationName"] = "attack"
    at(host, 3)["extra"]["monsters"][0]["_cachedAnimationName"] = "idle"
    result = lockstep.compare(record, host)
    assert not result.passed
    assert result.mismatch.path == "/extra/monsters/0/_cachedAnimationName"


def test_dropped_history_entry_fails_at_first_point_naming_history_and_action() -> None:
    record = make_record()
    host = make_host(record)
    for event in host:
        if event["kind"] == "capture":
            event["extra"]["history"]["_entries"] = []
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.record_seq, mismatch.action_id, mismatch.path, mismatch.what) == (3, 2, "/extra/history/_entries/0", "缺项")


def test_missing_history_field_is_reported_missing_not_compared_as_empty() -> None:
    record = make_record()
    for event in record:
        if event["kind"] == "capture":
            event["extra"]["history"]["_entries"] = []
    host = make_host(record)
    assert lockstep.compare(record, host).passed
    del at(host, 3)["extra"]["history"]
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.path, mismatch.what, mismatch.host) == ("/extra/history", "缺项：必需字段宿主没有", "（缺）")


def test_required_field_missing_on_both_sides_is_not_equality() -> None:
    record = make_record()
    host = make_host(record)
    del at(record, 6)["extra"]["history"]
    del at(host, 6)["extra"]["history"]
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.record_seq, mismatch.path, mismatch.what) == (6, "/extra/history", "缺项：必需字段两边都没有")


def test_missing_player_stats_is_not_compared_as_empty() -> None:
    record = make_record()
    host = make_host(record)
    at(record, 3)["run_save"] = {"map_point_history": [[{"player_stats": []}]]}
    at(host, 3)["run_save"] = {"map_point_history": [[{}]]}
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.path, mismatch.what) == ("/run_save/map_point_history/0/0/player_stats", "缺项")


def test_monster_rng_change_is_reported_at_that_point() -> None:
    record = make_record()
    host = make_host(record)
    at(host, 8)["extra"]["monsters"][0]["_rng"]["_counter"] = 1
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.record_seq, mismatch.path) == (8, "/extra/monsters/0/_rng/_counter")


def test_earliest_difference_wins_across_actions_and_points() -> None:
    record = make_record()
    host = make_host(record)
    at(host, 7)["action"]["state"] = "Canceled"
    at(host, 8)["extra"]["monsters"][0]["_rng"]["_counter"] = 1
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.record_seq, mismatch.action_id, mismatch.path) == (7, 3, "/action/state")
    assert mismatch.phase == "第 0 幕第 2 层 CombatRoom，第 1 回合 Play"


def test_missing_boundary_fails_where_it_is_missing_not_patched_by_later_state() -> None:
    record = make_record()
    host = make_host(record)
    record.remove(at(record, 6))
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert mismatch.what == "记录少了这个比对点（宿主有）"
    assert (mismatch.host_seq, mismatch.action_id) == (6, 3)


def test_host_stopping_before_a_capture_point_is_a_failure() -> None:
    record = make_record()
    host = make_host(record)
    host.remove(at(host, 8))
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert mismatch.what.startswith("宿主少了这个比对点")
    assert mismatch.record_seq == 8


@pytest.mark.parametrize("side", ["record", "host"])
def test_duplicated_action_event_fails(side: str) -> None:
    record = make_record()
    host = make_host(record)
    events = record if side == "record" else host
    events.insert(events.index(at(events, 4)) + 1, {**copy.deepcopy(at(events, 4)), "seq": 4.5})
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert "出现了两次" in mismatch.what


def test_execution_moved_across_a_point_fails_there() -> None:
    record = make_record()
    host = make_host(record)
    executed = at(host, 7)
    host.remove(executed)
    host.insert(host.index(at(host, 8)) + 1, {**executed, "seq": 8.5})
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert mismatch.what.startswith("动作执行的先后与比对点错开")
    assert mismatch.record_seq == 8


@pytest.mark.parametrize(
    ("victory", "reason", "passes"),
    [
        (True, "victory", True),
        (False, "death", True),
        (True, "death", False),
        (False, "victory", False),
        (True, "step_limit", False),
        (False, "step_limit", False),
        (False, "record_end", False),
    ],
)
def test_the_run_outcome_is_compared_with_why_the_host_stopped(victory: bool, reason: str, passes: bool) -> None:
    # 记录这一局赢了或输了，宿主要以同一个结局停下；触到单局步数上限与哪种结局都对不上（记录方没有步数上限）。
    record = make_record(victory=victory)
    result = lockstep.compare(record, make_host(record, reason=reason))
    assert result.passed is passes, result.describe()
    if not passes:
        assert (result.mismatch.record_seq, result.mismatch.point) == (13, "run_ended")
        assert reason in result.mismatch.what


def test_an_earlier_difference_is_reported_before_the_outcome() -> None:
    record = make_record(victory=True)
    host = make_host(record, reason="death")
    at(host, 8)["extra"]["monsters"][0]["_rng"]["_counter"] = 1
    assert lockstep.compare(record, host).mismatch.record_seq == 8


def test_unchosen_offered_card_is_compared() -> None:
    record = make_record()
    host = make_host(record)
    at(host, 9)["cards"][1]["Id"] = "CARD.CLASH"
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.record_seq, mismatch.path) == (9, "/cards/1/Id")


def test_offer_of_a_choice_the_host_never_answered_is_not_missing() -> None:
    # 记录在选牌界面上退到了主菜单：宿主用完输入、停在这次选牌上，还没作答，也就没写摆出的牌。
    record = [e for e in make_record() if e["seq"] <= 9] + [{"seq": 9.5, "kind": "main_menu", "run": 0, "ms": 0}]
    host = make_host(record)
    host.remove(at(host, 9))
    result = lockstep.compare(record, host)
    assert result.passed, result.describe()
    assert "第 9 号 choice_offer" in result.uncovered


def test_host_ending_its_run_before_the_record_runs_out_fails() -> None:
    # 宿主在第 12 号输入（领奖励）之前就结束了这一局：记录后面没重走的部分不能当成比过了。
    record = make_record()
    host = make_host(record, reason="death", next_record_seq=12)
    host.remove(at(host, 12))
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert mismatch.record_seq == 12
    assert mismatch.what.startswith("宿主在记录的输入用完之前就停下了（death）")


def card_reward_record() -> list[dict[str, Any]]:
    record = make_record()
    at(record, 9).update(screen="NCardRewardSelectionScreen", args={"options": copy.deepcopy(CARDS), "extraOptions": [{"OptionId": "Skip"}, {"OptionId": "Sacrifice"}]})
    return record


@pytest.mark.parametrize(("extra", "passes"), [([{"OptionId": "Skip"}, {"OptionId": "Sacrifice"}], True), ([{"OptionId": "Sacrifice"}, {"OptionId": "Skip"}], False), ([{"OptionId": "Skip"}], False)])
def test_card_reward_alternatives_are_compared(extra: list[dict[str, Any]], passes: bool) -> None:
    record = card_reward_record()
    host = make_host(record)
    at(host, 9)["extra_options"] = extra
    result = lockstep.compare(record, host)
    assert result.passed is passes, result.describe()
    if not passes:
        assert result.mismatch.record_seq == 9 and result.mismatch.path.startswith("/extra_options/")


@pytest.mark.parametrize(("owner", "passes"), [("POTION.SWIFT_POTION", True), ("RELIC.BURNING_BLOOD", True), ("CARD.RAMPAGE", False)])
def test_model_vars_built_on_one_side_only_are_skipped_for_potions_and_relics_only(owner: str, passes: bool) -> None:
    # 实机画说明时建了数值变量集、宿主还没建：药水和遗物上不比；卡的数值规则会改，照比。
    record = make_record()
    host = make_host(record)
    at(record, 3)["extra"]["players"][0]["models"] = [{"Id": owner, "_dynamicVars": {"_vars": [["Damage", {"_baseValue": 13}]]}}]
    at(host, 3)["extra"]["players"][0]["models"] = [{"Id": owner, "_dynamicVars": None}]
    result = lockstep.compare(record, host)
    assert result.passed is passes, result.describe()


CLONE = {"$card": "CARD.BASH", "combat_card_id": None}
IN_PILE = {"$card": "CARD.BASH", "combat_card_id": 0, "pile": "Hand", "index": 0}
OTHER_IN_PILE = {"$card": "CARD.ANGER", "combat_card_id": 1, "pile": "Hand", "index": 1}
NOT_IN_HAND = {"$card": "CARD.ANGER", "combat_card_id": None}


@pytest.mark.parametrize(
    ("upgraded", "record_extra", "host_extra", "differs_at"),
    [
        (True, [CLONE], [], None),  # 升级选牌之后记录多出来的预览克隆不比
        (False, [CLONE], [], 1),  # 没升级选过牌时多出来的照比
        (True, [], [CLONE], 1),  # 宿主有、记录没有的（规则生成的候选牌）照比
        (True, [CLONE, CLONE], [CLONE], None),  # 宿主的那张在记录里按先后找得到
        (True, [CLONE, OTHER_IN_PILE, CLONE], [OTHER_IN_PILE, CLONE], None),  # 预览克隆、之后进牌堆的卡、同名的候选牌：按先后对位
        (True, [CLONE, OTHER_IN_PILE], [OTHER_IN_PILE, CLONE], 2),  # 同名的候选牌记录里没有
        (True, [NOT_IN_HAND], [], 1),  # 升级选牌时手里没有这种卡：不是预览克隆，照比
    ],
)
def test_preview_clones_in_the_combat_card_list(upgraded: bool, record_extra: list[Any], host_extra: list[Any], differs_at: int | None) -> None:
    record = make_record()
    if upgraded:
        # 升级选牌前最后一个状态里手牌是一张痛击。
        at(record, 3)["net_state"]["Players"][0]["piles"] = [{"pileType": "Hand", "cards": [{"card": {"Id": "CARD.BASH"}}]}]
        record.insert(record.index(at(record, 5)), {"seq": 4.5, "kind": "choice_request", "run": 0, "ms": 0, "method": "FromHandForUpgrade", "args": {}})
    host = make_host(record)
    at(record, 8)["extra"]["combat"]["_allCards"] = [IN_PILE, *record_extra]
    at(host, 8)["extra"]["combat"]["_allCards"] = [IN_PILE, *host_extra]
    result = lockstep.compare(record, host)
    assert result.passed is (differs_at is None), result.describe()
    if differs_at is not None:
        assert (result.mismatch.record_seq, result.mismatch.path) == (8, f"/extra/combat/_allCards/{differs_at}")


def test_host_without_its_card_offer_fails() -> None:
    record = make_record()
    host = make_host(record)
    host.remove(at(host, 9))
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.what, mismatch.record_seq) == ("宿主少了这次选牌时摆出的牌", 9)


BUNDLES = [[CARDS[0]], [CARDS[1]]]


def bundle_record() -> list[dict[str, Any]]:
    """第 9 号是整包选牌：选牌请求带着几包牌，界面摆出同样的几包，玩家选了第一包。"""
    record = make_record()
    record[9:10] = [
        {"seq": 9, "kind": "choice_request", "run": 0, "ms": 0, "method": "FromChooseABundleScreen", "args": {"bundles": copy.deepcopy(BUNDLES)}},
        {"seq": 9.5, "kind": "choice_options", "run": 0, "ms": 0, "screen": "NChooseABundleSelectionScreen", "method": "ShowScreen", "args": {"bundles": copy.deepcopy(BUNDLES)}},
    ]
    return record


def test_an_answered_bundle_pick_with_the_same_bundles_passes() -> None:
    record = bundle_record()
    result = lockstep.compare(record, make_host(record))
    assert result.passed, result.describe()
    assert "choice_offer" not in result.compared


def test_a_different_card_in_an_unchosen_bundle_is_reported_at_the_request() -> None:
    record = bundle_record()
    host = make_host(record)
    at(host, 9)["args"]["bundles"][1][0]["Id"] = "CARD.CLASH"
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.record_seq, mismatch.point, mismatch.path) == (9, "choice_request FromChooseABundleScreen", "/args/bundles/1/0/Id")


def answered_bundle_then_menu() -> list[dict[str, Any]]:
    """整包选牌作答之后退到主菜单。"""
    return [e for e in bundle_record() if e["seq"] <= 10] + [{"seq": 11, "kind": "main_menu", "run": 0, "ms": 0}]


@pytest.mark.parametrize("host_has_request", [True, False])
def test_an_answered_bundle_request_the_host_lacks_is_missing(host_has_request: bool) -> None:
    # 记录作答了这次整包选牌，宿主照它作答时必定走过请求：宿主没有，就在请求处报差，包的内容不能一次没比就通过。
    record = answered_bundle_then_menu()
    host = make_host(record)
    if not host_has_request:
        host.remove(at(host, 9))
    result = lockstep.compare(record, host)
    assert result.passed is host_has_request, result.describe()
    if not host_has_request:
        assert (result.mismatch.record_seq, result.mismatch.what) == (9, "宿主少了这个比对点（宿主在它之前就停下了）")


def test_later_host_duplicate_does_not_hide_an_earlier_action_difference() -> None:
    record = make_record()
    host = make_host(record)
    at(host, 4)["action"]["state"] = "Canceled"
    host.insert(host.index(at(host, 7)) + 1, {**copy.deepcopy(at(host, 7)), "seq": 7.5})
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.record_seq, mismatch.path) == (4, "/action/state")


def test_an_earlier_extra_host_action_is_reported_before_a_later_field_difference() -> None:
    # 宿主先多排了一个动作，后面又有一处字段不同：先报多出来的那个；去掉它以后才报字段不同。
    record = make_record()
    host = make_host(record)
    at(host, 7)["action"]["state"] = "Canceled"
    extra = {**action(2.5, "action_enqueued", 99), "seq": 2.5}
    extra.pop("run")
    extra.pop("ms")
    host.insert(host.index(at(host, 3)), extra)
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.what, mismatch.host_seq) == ("宿主多了这个动作事件", 2.5)
    host.remove(extra)
    mismatch = lockstep.compare(record, host).mismatch
    assert (mismatch.record_seq, mismatch.path) == (7, "/action/state")


def trial_record() -> list[dict[str, Any]]:
    """第 8 号是第一场战斗收尾时的存档：试录只比到这里。"""
    record = make_record()
    at(record, 8)["point"] = {"source": "save_run", "context": "save", "action_id": None, "pre_finished_room": "CombatRoom"}
    at(record, 8)["run_save"] = {"schema_version": 1}
    return record


def host_only_action(seq: float, action_id: int) -> dict[str, Any]:
    extra = {**action(0, "action_enqueued", action_id), "seq": seq}
    extra.pop("run")
    extra.pop("ms")
    return extra


@pytest.mark.parametrize("trial", [True, False])
def test_a_host_only_action_before_a_paired_point_with_a_difference_is_reported_first(trial: bool) -> None:
    # 第 6 号比对点两边对上了位置、字段不同；宿主在它之前多排了一个动作。截点不早于第 6 号，多出来的那个先报。
    record = trial_record()
    window = lockstep.first_combat_window(record) if trial else lockstep.window_of(record)
    host = make_host(record)
    at(host, -2)["until_seq"] = window.until_seq
    host.insert(host.index(at(host, 5)), host_only_action(4.5, 99))
    at(host, 6)["extra"]["monsters"][0]["_rng"]["_counter"] = 1
    mismatch = lockstep.compare(record, host, window).mismatch
    assert mismatch is not None
    assert (mismatch.what, mismatch.host_seq) == ("宿主多了这个动作事件", 4.5)


def test_a_trial_is_not_compared_past_its_cut() -> None:
    record = trial_record()
    window = lockstep.first_combat_window(record)
    host = make_host(record)
    at(host, -2)["until_seq"] = window.until_seq
    result = lockstep.compare(record, host, window)
    assert result.passed, result.describe()
    assert result.beyond == ["宿主第 11 号 rewards_offered", "宿主第 12 号 reward_select", "宿主第 9 号 choice_offer"]


def test_action_after_a_decision_keeps_the_turn_and_phase() -> None:
    record = make_record()
    decision = {
        "seq": 4.5,
        "kind": "decision",
        "run": 0,
        "ms": 0,
        "action": {"type": "EndPlayerTurnAction", "id": 3},
        "location": {"act": 0, "act_floor": 2, "map_coord": None, "room": "CombatRoom"},
    }
    record.insert(record.index(at(record, 5)), decision)
    host = make_host(record)
    at(host, 5)["action"]["owner"] = 2
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.record_seq, mismatch.phase) == (5, "第 0 幕第 2 层 CombatRoom，第 1 回合 Play")


@pytest.mark.parametrize(("base", "passes"), [(0, True), (1, False)])
def test_x_cost_card_with_a_freshly_built_cost_matches_one_not_built_yet(base: int, passes: bool) -> None:
    record = make_record()
    at(record, 9)["args"]["cards"] = [{"$type": "Cascade", "Id": "CARD.CASCADE", "CanonicalEnergyCost": -1, "_energyCost": None}]
    host = make_host(record)
    at(host, 9)["cards"][0]["_energyCost"] = {"_base": base, "Canonical": 0, "CostsX": True, "_localModifiers": [], "_capturedXValue": 0, "WasJustUpgraded": False}
    result = lockstep.compare(record, host)
    assert result.passed is passes
    if not passes:
        assert result.mismatch.path == "/cards/0/_energyCost"


@pytest.mark.parametrize(("extra", "passes"), [([{"OptionId": "Skip"}, {"OptionId": "Sacrifice"}], True), ([{"OptionId": "Skip"}], False)])
def test_refresh_at_first_open_is_not_a_second_offer_unless_the_alternatives_changed(extra: list[dict[str, Any]], passes: bool) -> None:
    record = card_reward_record()
    refresh = {**copy.deepcopy(at(record, 9)), "seq": 9.5, "method": "RefreshOptions"}
    refresh["args"]["extraOptions"] = extra
    record.insert(10, refresh)
    result = lockstep.compare(record, make_host(card_reward_record()))
    assert result.passed is passes, result.describe()
    if not passes:
        assert result.mismatch.record_seq == 9.5


@pytest.mark.parametrize(("inner", "passes"), [("FromDeckGeneric", True), ("FromHand", False)])
def test_only_the_outermost_request_of_a_delegating_entry_is_compared(inner: str, passes: bool) -> None:
    # 删牌转给从牌组里选：里层的请求只在宿主一侧出现也不算多；转给别的入口不在游戏的转调里，照样是多了一个比对点。
    record = make_record()
    record.insert(9, {"seq": 8.5, "kind": "choice_request", "run": 0, "ms": 0, "method": "FromDeckForRemoval", "args": {}})
    host = make_host(record)
    host.insert(host.index(at(host, 8.5)) + 1, {"seq": 8.6, "kind": "choice_request", "method": inner, "args": {}})
    result = lockstep.compare(record, host)
    assert result.passed is passes, result.describe()


def cut_during_action() -> list[dict[str, Any]]:
    """记录在"结束玩家回合"结算到一半时退到主菜单。"""
    record = [e for e in make_record() if e["seq"] <= 6]
    record.append({"seq": 7, "kind": "main_menu", "run": 0, "ms": 0})
    return record


def test_host_settling_past_a_menu_exit_is_not_compared() -> None:
    record = cut_during_action()
    host = make_host(make_record(), reason="record_end", next_record_seq=None)
    at(host, -2)["until_seq"] = 7
    result = lockstep.compare(record, host)
    assert result.passed, result.describe()
    assert result.beyond == [
        "宿主第 8 号 capture/checksum After player turn phase one end",
        "宿主第 11 号 rewards_offered",
        "宿主第 12 号 reward_select",
        "宿主第 7 号 action_executed EndPlayerTurnAction",
        "宿主第 9 号 choice_offer",
    ]


def test_points_missing_before_the_exit_still_fail() -> None:
    record = cut_during_action()
    host = make_host(make_record(), reason="record_end", next_record_seq=None)
    at(host, -2)["until_seq"] = 7
    host.remove(at(host, 6))
    assert not lockstep.compare(record, host).passed


def test_a_point_missing_after_a_settled_action_fails() -> None:
    # 记录里"结束玩家回合"已经执行完，之后才退到主菜单：缺的那个边界比对点不是宿主结算过头，是记录该有的。
    record = make_record()[:8] + [{"seq": 8, "kind": "main_menu", "run": 0, "ms": 0}]
    host = make_host(record)
    record.remove(at(record, 6))
    result = lockstep.compare(record, host)
    assert not result.passed
    assert result.beyond == []


def test_a_point_missing_after_an_answered_choice_fails() -> None:
    # 记录作答了选牌之后退到主菜单，动作都结算完了：宿主作答之后走到的那组奖励不是有效范围之后的。
    record = make_record()[:11] + [{"seq": 11, "kind": "main_menu", "run": 0, "ms": 0}]
    host = make_host(make_record())
    host.remove(at(host, 12))
    at(host, -2)["until_seq"] = 11
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.what, mismatch.host_seq) == ("宿主多了这个比对点（记录在这之前已经到了宿主停下的地方）", 11)


def test_a_point_missing_after_a_resumed_action_settled_fails() -> None:
    # 第 2 号出牌选牌时暂停，恢复后换成编号 50 执行完：记录停下时队列里没有待执行的动作，缺的边界比对点不是宿主结算过头。
    record = make_record()[:8] + [{"seq": 8, "kind": "main_menu", "run": 0, "ms": 0}]
    record.insert(record.index(at(record, 4)), {**action(3.5, "action_resumed", 50), "seq": 3.5})
    at(record, 4)["action"]["id"] = 50
    host = make_host(record)
    host.insert(host.index(at(host, 4)), {k: v for k, v in copy.deepcopy(at(record, 3.5)).items() if k not in ("run", "ms")})
    record.remove(at(record, 6))
    result = lockstep.compare(record, host)
    assert not result.settling
    assert result.mismatch is not None and result.mismatch.host_seq == 6
    assert result.beyond == []


def test_an_action_cancelled_out_of_the_queue_is_not_left_pending() -> None:
    # 动作 3 排进队列后被游戏移出队列（战斗结束时取消，不写执行完），之后的比对点的快照里没有它：记录不算停在结算途中。
    record = make_record()[:6] + [capture(6, "checksum", "After player turn phase one end", checksum_id=1), {"seq": 7, "kind": "main_menu", "run": 0, "ms": 0}]
    assert not lockstep.compare(record, make_host(record)).settling


@pytest.mark.parametrize("point_present", [False, True])
def test_a_later_pending_action_does_not_hide_a_point_before_a_shared_action_event(point_present: bool) -> None:
    # 动作 3 已执行完（第 7 号，两边都有），之后又排进动作 4、没执行就退到主菜单：截点不早于第 7 号，之前缺的比对点照样报。
    record = make_record()[:8] + [host_only_action(7.5, 4) | {"run": 0, "ms": 0}, {"seq": 8, "kind": "main_menu", "run": 0, "ms": 0}]
    host = make_host(record)
    if not point_present:
        record.remove(at(record, 6))
    result = lockstep.compare(record, host)
    assert result.passed is point_present, result.describe()
    if not point_present:
        assert result.mismatch.host_seq == 6


def test_a_host_only_action_before_a_mid_action_exit_is_reported_first() -> None:
    # 记录在结算途中退出，宿主续走不比；但截点之前宿主多排的动作先于后面那处字段不同报出。
    record = cut_during_action()
    host = make_host(make_record())
    at(host, -2)["until_seq"] = 7
    host.insert(host.index(at(host, 5)) + 1, host_only_action(5.5, 99))
    at(host, 6)["extra"]["monsters"][0]["_rng"]["_counter"] = 1
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.what, mismatch.host_seq) == ("宿主多了这个动作事件", 5.5)


def test_window_ends_at_debug_command_main_menu_or_truncation() -> None:
    record = make_record()
    assert lockstep.window_of(record).until_seq == 13
    with_debug = record[:5] + [{"seq": 4.5, "kind": "debug_command", "run": 0, "ms": 0, "text": "gold 999"}] + record[5:]
    assert lockstep.window_of(with_debug).until_seq == 4.5
    truncated = lockstep.window_of(record[:9])
    assert (truncated.until_seq, truncated.reason) == (9, "记录在第 8 号事件之后就断了，没有退出事件")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r[1].update(loaded_mods=["NeowMindRecorder", "Other"]), "整局不算"),
        (lambda r: r[1].update(from_save=True), "从存档继续"),
    ],
)
def test_run_is_refused(change: Any, message: str) -> None:
    record = make_record()
    change(record)
    with pytest.raises(lockstep.RecordError, match=message):
        lockstep.window_of(record)


@pytest.mark.parametrize("key", ["version", "main_assembly_sha256"])
def test_different_game_is_refused(key: str) -> None:
    record = make_record()
    host = make_host(record)
    host[0]["game"] = {**GAME, key: "other"}
    with pytest.raises(lockstep.RecordError, match="拒绝比"):
        lockstep.compare(record, host)


def test_a_recorder_hook_that_failed_to_install_is_refused_before_anything_else(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 挂钩没装上的记录会缺事件：读出记录后第一个查，先于这局从存档继续之类的其他原因，也不起宿主（给的宿主不存在）。
    record = make_record()
    record[0]["patches"] += [{"target": "Merchant.OnTryPurchaseWrapper", "error": "找不到方法"}, {"target": "Rest.Choose", "error": "补丁没装上"}]
    record[1]["from_save"] = True
    directory = tmp_path / "record"
    directory.mkdir()
    lockstep.write_record_events(directory / lockstep.EVENTS_FILE, record)
    assert lockstep.main(["--record", str(directory), "--host", str(tmp_path / "no-host")]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "拒绝比：记录 mod 有 2 个挂钩没装上（第一个是 Merchant.OnTryPurchaseWrapper：找不到方法）" in err


def test_platform_account_id_is_compared_as_local_player() -> None:
    record = make_record()
    host = make_host(record)
    account = 76561198000000000
    record[1]["players"][0]["net_id"] = account
    for event in record:
        if event["kind"] == "capture":
            event["net_state"]["Players"][0]["playerId"] = account
            event["extra"]["players"][0]["net_id"] = account
        if "action" in event:
            event["action"]["owner"] = account
    assert lockstep.compare(record, host).passed


def test_record_stream_is_read_up_to_the_last_flush(tmp_path: Path) -> None:
    compressor = zlib.compressobj(wbits=16 + zlib.MAX_WBITS)
    data = compressor.compress(b'{"seq": 0, "kind": "launch"}\n') + compressor.flush(zlib.Z_SYNC_FLUSH)
    data += compressor.compress(b'{"seq": 1, "ki') + compressor.flush(zlib.Z_SYNC_FLUSH)
    path = tmp_path / "events.jsonl.gz"
    path.write_bytes(data)
    assert lockstep.read_events(path) == [{"seq": 0, "kind": "launch"}]


@pytest.mark.parametrize("data", [b"not gzip", gzip.compress(b'{"seq": 0, "kind": "launch"}\n{"seq": 1,\n'), gzip.compress(b"\xff\n")], ids=["not-gzip", "line-not-json", "not-utf8"])
def test_a_stream_that_is_not_gzip_of_json_lines_is_a_record_error(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "events.jsonl.gz"
    path.write_bytes(data)
    with pytest.raises(lockstep.RecordError, match=re.escape(str(path))):
        lockstep.read_events(path)
