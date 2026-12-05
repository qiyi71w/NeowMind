"""对拍比对程序：用手工拼的小事件流测对齐、缺项、不比的字段和有效范围。"""

import copy
import zlib
from pathlib import Path
from typing import Any

import pytest

from neowmind import lockstep

GAME = {"version": "v0.111.1", "main_assembly_sha256": "ab" * 32}
PROFILE = [{"path": "default/1/settings.save", "sha256": "cd" * 32, "bytes": 1}]


def capture(seq: int, source: str, context: str | None, *, action_id: int | None = None, checksum_id: int | None = None, history: list[Any] | None = None) -> dict[str, Any]:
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
        "net_state": {"Players": [{"playerId": 1, "turnNumber": 1, "phase": "Play"}], "lastExecutedActionId": action_id},
        "extra": {
            "players": [{"net_id": 1}],
            "history": {"$type": "CombatHistory", "_entries": history if history is not None else [{"$type": "CardExhaustedEntry", "Card": {"$card": "CARD.X"}}]},
            "monsters": [{"_rng": {"_counter": 0}, "_cachedAnimationName": None, "_executionTask": {"$skip": "Task`1"}}],
        },
    }


def action(seq: int, kind: str, action_id: int, type_: str = "PlayCardAction") -> dict[str, Any]:
    return {"seq": seq, "kind": kind, "run": 0, "ms": 0, "in_combat": True, "action": {"type": type_, "id": action_id, "owner": 1, "state": "Finished"}}


def make_record() -> list[dict[str, Any]]:
    return [
        {"seq": 0, "kind": "launch", "run": -1, "ms": 0, "game": GAME, "profile_copy": PROFILE},
        {"seq": 1, "kind": "run_started", "run": 0, "ms": 0, "from_save": False, "loaded_mods": ["NeowMindRecorder"], "players": [{"net_id": 1}]},
        action(2, "action_enqueued", 2),
        action(3, "action_executed", 2),
        capture(4, "checksum", "finished action execution PlayCardAction card: CARD.X (123) index: 0", action_id=2, checksum_id=0),
        capture(5, "action_boundary", "EndPlayerTurnAction", action_id=3),
        capture(6, "checksum", "After player turn phase one end", checksum_id=1),
        {"seq": 7, "kind": "rewards_offered", "run": 0, "ms": 0, "set": {}},
        {"seq": 8, "kind": "reward_select", "run": 0, "ms": 0, "reward": {"$type": "GoldReward"}},
        {"seq": 9, "kind": "main_menu", "run": 0, "ms": 0},
    ]


def make_host(record: list[dict[str, Any]], *, next_record_seq: int | None = 8) -> list[dict[str, Any]]:
    """宿主照记录重走时会写出的比对输入：同样的比对点，信封不同，停在下一个决策点上。"""
    host: list[dict[str, Any]] = [
        {"seq": 0, "kind": "host_lockstep", "game": GAME, "profile_sha256": {"settings.save": "cd" * 32}, "until_seq": 9},
        {"seq": 1, "kind": "host_run_started", "local_net_id": 1},
    ]
    for event in record:
        if event["kind"] in ("capture", "action_enqueued", "action_executed"):
            copied = copy.deepcopy(event)
            copied.pop("run")
            copied.pop("ms")
            copied["seq"] = len(host)
            if copied["kind"] == "capture":
                copied["point"]["context"] = copied["point"]["context"].replace("(123)", "(987)")
            host.append(copied)
    host.append({"seq": len(host), "kind": "host_end", "reason": "coverage_end", "message": None, "next_record_seq": next_record_seq})
    return host


def test_identical_points_pass_and_offer_of_the_next_decision_is_left_uncovered() -> None:
    record = make_record()
    result = lockstep.compare(record, make_host(record))
    assert result.passed, result.describe()
    assert result.compared == {"capture": 3}
    assert result.actions == 2
    assert result.uncovered == ["第 7 号 rewards_offered"]


def test_registered_timestamps_and_lazy_caches_do_not_count() -> None:
    record = make_record()
    host = make_host(record)
    for event in record:
        event["ms"] += 1000
    record[4]["run_save"] = {"save_time": 1, "start_time": 2, "run_time": 3, "seed": "S"}
    host[4]["run_save"] = {"save_time": 9, "start_time": 8, "run_time": 7, "seed": "S"}
    record[4]["extra"]["monsters"][0]["_cachedAnimationName"] = "attack"
    record[4]["extra"]["monsters"][0]["_executionTask"] = {"$skip": "AsyncStateMachineBox`1"}
    assert lockstep.compare(record, host).passed


def test_a_cache_computed_on_both_sides_is_still_compared() -> None:
    record = make_record()
    host = make_host(record)
    record[4]["extra"]["monsters"][0]["_cachedAnimationName"] = "attack"
    host[4]["extra"]["monsters"][0]["_cachedAnimationName"] = "idle"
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
    assert (mismatch.record_seq, mismatch.action_id, mismatch.path) == (4, 2, "/extra/history/_entries/0")
    assert mismatch.what == "缺项"


def test_missing_history_field_is_reported_missing_not_compared_as_empty() -> None:
    record = make_record()
    for event in record:
        if event["kind"] == "capture":
            event["extra"]["history"]["_entries"] = []
    host = make_host(record)
    del host[4]["extra"]["history"]
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.path, mismatch.what, mismatch.host) == ("/extra/history", "缺项", "（缺）")


def test_monster_rng_change_is_reported_at_that_point() -> None:
    record = make_record()
    host = make_host(record)
    host[6]["extra"]["monsters"][0]["_rng"]["_counter"] = 1
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert (mismatch.record_seq, mismatch.path) == (6, "/extra/monsters/0/_rng/_counter")


def test_missing_boundary_fails_where_it_is_missing_not_patched_by_later_state() -> None:
    record = make_record()
    host = make_host(record)
    del record[5]
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert mismatch.what == "记录少了这个比对点（宿主有）"
    assert (mismatch.record_seq, mismatch.action_id) == (6, 3)


def test_host_stopping_before_a_capture_point_is_a_failure() -> None:
    record = make_record()
    host = [event for event in make_host(record) if event.get("point", {}).get("checksum_id") != 1]
    mismatch = lockstep.compare(record, host).mismatch
    assert mismatch is not None
    assert mismatch.what.startswith("宿主少了这个比对点")
    assert mismatch.record_seq == 6


def test_window_ends_at_debug_command_and_main_menu() -> None:
    record = make_record()
    assert lockstep.window_of(record).until_seq == 9
    record.insert(5, {"seq": 5, "kind": "debug_command", "run": 0, "ms": 0, "text": "gold 999"})
    assert lockstep.window_of(record).until_seq == 5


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
    record[1]["players"][0]["net_id"] = 76561198000000000
    for event in record:
        if event["kind"] == "capture":
            event["net_state"]["Players"][0]["playerId"] = 76561198000000000
            event["extra"]["players"][0]["net_id"] = 76561198000000000
        if "action" in event:
            event["action"]["owner"] = 76561198000000000
    assert lockstep.compare(record, host).passed


def test_record_stream_is_read_up_to_the_last_flush(tmp_path: Path) -> None:
    compressor = zlib.compressobj(wbits=16 + zlib.MAX_WBITS)
    data = compressor.compress(b'{"seq": 0, "kind": "launch"}\n') + compressor.flush(zlib.Z_SYNC_FLUSH)
    data += compressor.compress(b'{"seq": 1, "ki') + compressor.flush(zlib.Z_SYNC_FLUSH)
    path = tmp_path / "events.jsonl.gz"
    path.write_bytes(data)
    assert lockstep.read_events(path) == [{"seq": 0, "kind": "launch"}]
