"""对拍比对程序：用手工拼的小事件流测对齐、缺项、不比的字段和有效范围。"""

import copy
import zlib
from pathlib import Path
from typing import Any

import pytest

from neowmind import lockstep

GAME = {"version": "v0.111.1", "main_assembly_sha256": "ab" * 32}
PROFILE = [{"path": "default/1/settings.save", "sha256": "cd" * 32, "bytes": 1}]
CARDS = [{"$type": "Bash", "Id": "CARD.BASH"}, {"$type": "Anger", "Id": "CARD.ANGER"}]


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
            "action_queues": {"_actionQueues": []},
        },
    }


def action(seq: int, kind: str, action_id: int, type_: str = "PlayCardAction") -> dict[str, Any]:
    return {"seq": seq, "kind": kind, "run": 0, "ms": 0, "in_combat": True, "action": {"type": type_, "id": action_id, "owner": 1, "state": "Finished"}}


def make_record() -> list[dict[str, Any]]:
    """事件序号与下标相同。"""
    return [
        {"seq": 0, "kind": "launch", "run": -1, "ms": 0, "game": GAME, "profile_copy": PROFILE},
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


def make_host(record: list[dict[str, Any]], *, reason: str = "death", next_record_seq: int | None = 12) -> list[dict[str, Any]]:
    """宿主照记录重走时会写出的比对输入：同样的比对点，信封不同。为方便写测试，抄过来的事件沿用记录里的序号。"""
    until = lockstep.window_of(record).until_seq
    host: list[dict[str, Any]] = [
        {"seq": -2, "kind": "host_lockstep", "game": GAME, "profile_sha256": {"settings.save": "cd" * 32}, "until_seq": until},
        {"seq": -1, "kind": "host_run_started", "local_net_id": 1},
    ]
    for event in record:
        if event["kind"] in ("capture", "decision", "action_enqueued", "action_executed"):
            copied = copy.deepcopy(event)
            copied.pop("run")
            copied.pop("ms")
            if copied["kind"] == "capture":
                copied["point"]["context"] = copied["point"]["context"].replace("(123)", "(987)")
            host.append(copied)
        elif event["kind"] == "choice_options":
            host.append({"seq": event["seq"], "kind": "choice_offer", "cards": copy.deepcopy(event["args"]["cards"])})
    host.append({"seq": 1000, "kind": "host_end", "reason": reason, "message": None, "next_record_seq": next_record_seq})
    return host


def at(events: list[dict[str, Any]], seq: int) -> dict[str, Any]:
    return next(e for e in events if e["seq"] == seq)


def test_identical_points_pass_and_report_coverage() -> None:
    record = make_record()
    result = lockstep.compare(record, make_host(record))
    assert result.passed, result.describe()
    assert result.compared == {"capture": 3, "choice_offer": 1}
    assert result.actions == 4
    assert result.uncovered == ["第 11 号 rewards_offered"]
    assert result.coverage == {"CombatRoom": {"比对点 checksum": 2, "比对点 action_boundary": 1}}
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


def test_unchosen_offered_card_is_compared() -> None:
    record = make_record()
    host = make_host(record)
    at(host, 9)["cards"][1]["Id"] = "CARD.CLASH"
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.record_seq, mismatch.path) == (9, "/cards/1/Id")


def test_offer_of_a_choice_the_host_never_answered_is_not_missing() -> None:
    record = make_record()
    host = make_host(record, next_record_seq=10)
    host.remove(at(host, 9))
    result = lockstep.compare(record, host)
    assert result.passed, result.describe()
    assert "第 9 号 choice_offer" in result.uncovered


def test_host_without_its_card_offer_fails() -> None:
    record = make_record()
    host = make_host(record)
    host.remove(at(host, 9))
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.what, mismatch.record_seq) == ("宿主少了这次选牌时摆出的牌", 9)


def test_later_host_duplicate_does_not_hide_an_earlier_action_difference() -> None:
    record = make_record()
    host = make_host(record)
    at(host, 4)["action"]["state"] = "Canceled"
    host.insert(host.index(at(host, 7)) + 1, {**copy.deepcopy(at(host, 7)), "seq": 7.5})
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.record_seq, mismatch.path) == (4, "/action/state")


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


def test_refresh_at_first_open_is_not_a_second_offer() -> None:
    record = make_record()
    record.insert(10, {**copy.deepcopy(at(record, 9)), "seq": 9.5, "method": "RefreshOptions"})
    assert lockstep.compare(record, make_host(make_record())).passed


@pytest.mark.parametrize(("inner", "passes"), [("FromDeckGeneric", True), ("FromHand", False)])
def test_only_the_outermost_request_of_a_delegating_entry_is_compared(inner: str, passes: bool) -> None:
    # 删牌转给从牌组里选：里层的请求只在宿主一侧出现也不算多；转给别的入口不在游戏的转调里，照样是多了一个比对点。
    record = make_record()
    record.insert(9, {"seq": 8.5, "kind": "choice_request", "run": 0, "ms": 0, "method": "FromDeckForRemoval", "args": {}})
    host = make_host(record)
    after = host.index(at(host, 8)) + 1
    host[after:after] = [
        {"seq": 8.5, "kind": "choice_request", "method": "FromDeckForRemoval", "args": {}},
        {"seq": 8.6, "kind": "choice_request", "method": inner, "args": {}},
    ]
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
        "宿主第 7 号 action_executed EndPlayerTurnAction",
        "宿主第 9 号 choice_offer",
    ]


def test_points_missing_before_the_exit_still_fail() -> None:
    record = cut_during_action()
    host = make_host(make_record(), reason="record_end", next_record_seq=None)
    at(host, -2)["until_seq"] = 7
    host.remove(at(host, 6))
    assert not lockstep.compare(record, host).passed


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
