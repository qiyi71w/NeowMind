"""重比全部对拍记录的命令：用一个照记录写比对输入的假宿主，从命令行跑到通过记录和退出码。"""

import errno
import gzip
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from neowmind import lockstep, lockstep_all

GAME = {"version": "v0.111.1", "main_assembly_sha256": "ab" * 32}
PROFILE = [{"path": "default/1/settings.save", "sha256": "cd" * 32, "bytes": 1}]
EVERY_ROOM = [("monster", "CombatRoom"), ("elite", "CombatRoom"), ("rest_site", "RestSiteRoom"), ("shop", "MerchantRoom"), ("treasure", "TreasureRoom"), ("event", "EventRoom"), ("boss", "CombatRoom")]

# 假宿主：照 --record 目录里的 host.json 写比对输入，开头的 until_seq 用调用时给的。
FAKE_HOST = """#!{python}
import json, sys
args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
with open(args["--record"] + "/host.json", encoding="utf-8") as source:
    events = json.load(source)
events[0]["until_seq"] = int(args["--until-seq"])
with open(args["--capture-out"], "w", encoding="utf-8") as out:
    for event in events:
        out.write(json.dumps(event) + "\\n")
"""


def make_events(rooms: list[tuple[int, str, str]], ascension: int = 0, seed: str = "SEED") -> list[dict[str, Any]]:
    """一局：依次进的房间（幕、种类、房间类），每个房间一个存档比对点（房间结束前的存档），最后退到主菜单。
    各幕的层从 1 数；整局状态的本局历史按这些房间写，先古之民的点（种类写 ancient）里进的是事件房间。"""
    history: list[list[dict[str, Any]]] = []
    located = []
    for act, kind, room in rooms:
        while len(history) <= act:
            history.append([])
        history[act].append({"map_point_type": kind, "rooms": [{"room_type": "event" if kind == "ancient" else kind}]})
        located.append({"act": act, "act_floor": len(history[act]), "map_coord": None, "room": room})
    events: list[dict[str, Any]] = [
        {"seq": 0, "kind": "launch", "run": -1, "ms": 0, "game": GAME, "profile_copy": PROFILE, "patches": [{"target": "MegaCrit.Sts2.Core.Runs.RunManager.OnEnded", "error": None}]},
        {"seq": 1, "kind": "run_started", "run": 0, "ms": 0, "from_save": False, "loaded_mods": ["NeowMindRecorder"], "players": [{"net_id": 1}], "seed": seed, "ascension": ascension},
    ]
    for location in located:
        events.append(
            {
                "seq": len(events),
                "kind": "capture",
                "run": 0,
                "ms": 0,
                "point": {"source": "save_run", "context": None, "action_id": None, "pre_finished_room": location["room"]},
                "in_combat": False,
                "location": location,
                "net_state": {"Players": []},
                "extra": {"players": [{"net_id": 1}]},
                "run_save": {"map_point_history": history},
            }
        )
    events.append({"seq": len(events), "kind": "main_menu", "run": 0, "ms": 0})
    return events


def host_of(events: list[dict[str, Any]], notes: list[dict[str, Any]] | None = None, reason: str = "record_end") -> list[dict[str, Any]]:
    """宿主照这份记录重走时写的比对输入：同样的比对点和摆出的牌，另加宿主自己记下的输入（notes）；默认停在记录用完输入的地方。"""
    host: list[dict[str, Any]] = [
        {"seq": -2, "kind": "host_lockstep", "game": GAME, "profile_sha256": {"settings.save": "cd" * 32}, "until_seq": None},
        {"seq": -1, "kind": "host_run_started", "local_net_id": 1},
    ]
    for event in events:
        if event["kind"] in lockstep.ORDERED_KINDS:
            host.append({k: v for k, v in event.items() if k not in ("run", "ms")})
        elif event["kind"] == "choice_options" and "bundles" not in event["args"]:
            # 整包选牌时宿主不写摆出的牌：几包牌在选牌请求的参数里。
            args = event["args"]
            offer = {"seq": event["seq"], "kind": "choice_offer", "cards": args.get("cards", args.get("options"))}
            if "extraOptions" in args:
                offer["extra_options"] = args["extraOptions"]
            host.append(offer)
    host += notes or []
    host.append({"seq": 10_000, "kind": "host_end", "reason": reason, "message": None, "next_record_seq": None})
    return host


def store(directory: Path, events: list[dict[str, Any]], host: list[dict[str, Any]] | None = None) -> Path:
    directory.mkdir(parents=True)
    lockstep.write_record_events(directory / lockstep.EVENTS_FILE, events)
    (directory / "host.json").write_text(json.dumps(host if host is not None else host_of(events)), encoding="utf-8")
    return directory


def fake_host(tmp_path: Path, commit: str | None = None) -> Path:
    """宿主的可执行文件、它的程序集和构建时写下的源码 commit（默认是比对程序所在检出的 HEAD）。"""
    if commit is None:
        commit = subprocess.run(["git", "-C", str(Path(lockstep_all.__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    directory = tmp_path / "host"
    directory.mkdir()
    host = directory / "neowmind-host"
    host.write_text(FAKE_HOST.format(python=sys.executable), encoding="utf-8")
    host.chmod(0o755)
    (directory / "neowmind-host.dll").write_bytes(b"host assembly")
    (directory / "build-source.txt").write_text(f"commit {commit}\ndirty false\n", encoding="utf-8")
    return host


def a_trial(tmp_path: Path) -> Path:
    """保留下来的试录：第一场战斗打完就退了。"""
    directory = tmp_path / "trial-00" / "record"
    return directory if directory.exists() else store(directory, make_events([(0, "monster", "CombatRoom")], seed="TRIAL"))


def run(tmp_path: Path, host: Path, formal: list[Path], trial: list[Path] | None = None) -> tuple[int, Path]:
    out = tmp_path / "pass.json"
    argv = ["--host", str(host), "--formal", *map(str, formal), "--trial", *map(str, trial or [a_trial(tmp_path)])]
    return lockstep_all.main([*argv, "--out", str(out), "--keep-captures", str(tmp_path / "captures")]), out


def test_pass_record_binds_sources_and_lists_each_record_with_its_range(tmp_path: Path) -> None:
    trial_events = make_events([(0, "ancient", "EventRoom"), (0, "monster", "CombatRoom"), (0, "event", "EventRoom")])
    trial = store(tmp_path / "trial-01" / "record", trial_events)
    formal = store(tmp_path / "formal-01" / "record", make_events([(0, "ancient", "EventRoom"), (0, "monster", "CombatRoom")]))
    host = fake_host(tmp_path)

    code, out = run(tmp_path, host, [formal], [trial])

    # 只有一局正式记录：比对全部通过，硬下限没达到。
    assert code == lockstep_all.EXIT_FLOOR_NOT_MET
    passed = json.loads(out.read_text(encoding="utf-8"))
    head = (host.parent / "build-source.txt").read_text(encoding="utf-8").split()[1]
    assert (passed["source_commit"], passed["source_dirty"], passed["comparer_commit"]) == (head, False, head)
    assert passed["main_assembly_sha256"] == GAME["main_assembly_sha256"]
    first, second = passed["records"]
    # 试录比到第一场战斗收尾时的存档（第 3 号事件）为止，后面那个事件房间不比。
    assert (first["role"], first["compared_until_seq"], first["rooms"]) == ("trial", 4, {"ancient": 1, "monster": 1})
    assert (second["role"], second["compared_until_seq"], second["profile_sha256"]) == ("formal", 4, {"settings.save": "cd" * 32})
    assert first["record"] == str(trial.resolve())
    assert passed["hard_floor"]["met"] is False
    assert "elite" in passed["coverage"]["unverified"]["rooms"]


@pytest.mark.parametrize(("ascensions", "code"), [((0, 0, 10), 0), ((0, 0, 0), lockstep_all.EXIT_FLOOR_NOT_MET)])
def test_hard_floor_counts_formal_records_only(tmp_path: Path, ascensions: tuple[int, ...], code: int) -> None:
    # 第一局走遍七种房间并进入第二幕；另两局只打一场普通战斗。
    every_room = [(0, kind, room) for kind, room in EVERY_ROOM] + [(1, "ancient", "EventRoom")]
    plans = [every_room, [(0, "monster", "CombatRoom")], [(0, "monster", "CombatRoom")]]
    formal = [store(tmp_path / f"formal-{i}" / "record", make_events(plan, ascension, seed=f"SEED{i}")) for i, (plan, ascension) in enumerate(zip(plans, ascensions))]

    result, out = run(tmp_path, fake_host(tmp_path), formal)

    assert result == code
    floor = json.loads(out.read_text(encoding="utf-8"))["hard_floor"]
    unmet = [c["condition"] for c in floor["conditions"] if not c["met"]]
    assert unmet == ([] if code == 0 else ["至少 1 局进阶 10"])
    assert floor["met"] is (code == 0)


def test_a_failed_recomparison_leaves_no_pass_record(tmp_path: Path) -> None:
    good = store(tmp_path / "formal-01" / "record", make_events([(0, "monster", "CombatRoom")]))
    events = make_events([(0, "monster", "CombatRoom")], ascension=10)
    host_events = host_of(events)
    host_events[2]["run_save"] = {"map_point_history": []}
    bad = store(tmp_path / "formal-02" / "record", events, host_events)

    code, out = run(tmp_path, fake_host(tmp_path), [good, bad])

    assert code == 1
    assert not out.exists()


def test_the_same_record_given_twice_is_refused(tmp_path: Path) -> None:
    formal = store(tmp_path / "formal-01" / "record", make_events([(0, "monster", "CombatRoom")]))
    stream = (formal / lockstep.EVENTS_FILE).read_bytes()
    # 逐字节的副本，和同一条事件流重新压缩（gzip 头不同）的副本。
    copies = []
    for name, data in (("backup", stream), ("recompressed", gzip.compress(gzip.decompress(stream), compresslevel=1, mtime=1))):
        directory = tmp_path / name / "record"
        directory.mkdir(parents=True)
        (directory / lockstep.EVENTS_FILE).write_bytes(data)
        (directory / "host.json").write_bytes((formal / "host.json").read_bytes())
        copies.append(directory)
    assert (copies[1] / lockstep.EVENTS_FILE).read_bytes() != stream
    host = fake_host(tmp_path)

    for formal_runs, trial in (([formal, formal], None), ([formal, copies[0]], None), ([formal, copies[1]], None), ([formal], [copies[1]])):
        code, out = run(tmp_path, host, formal_runs, trial)
        assert code == 2
        assert not out.exists()


def test_out_must_be_a_new_path(tmp_path: Path) -> None:
    formal = store(tmp_path / "formal-01" / "record", make_events([(0, "monster", "CombatRoom")]))
    host = fake_host(tmp_path)
    code, out = run(tmp_path, host, [formal])
    assert code == lockstep_all.EXIT_FLOOR_NOT_MET
    first = out.read_bytes()
    given = ["--host", str(host), "--formal", str(formal)]

    # 原样重跑、命令写错、只看帮助：上次的通过记录都原样留着，重跑被拒绝。
    assert run(tmp_path, host, [formal])[0] == 2
    for argv, expected in (([*given, "--out", str(out)], 2), ([*given, "--trial", "--out", str(out)], 2), (["--help", "--out", str(out)], 0)):
        with pytest.raises(SystemExit) as stopped:
            lockstep_all.main(argv)
        assert stopped.value.code == expected
    assert out.read_bytes() == first
    # --out 给了空值（脚本里变量没设）就是当前目录：宿主还没起就拒绝比。
    captures = tmp_path / "empty-out-captures"
    assert lockstep_all.main([*given, "--trial", str(a_trial(tmp_path)), "--out", "", "--keep-captures", str(captures)]) == 2
    assert not captures.exists()


def what_is_at(path: Path) -> tuple[int, Any] | None:
    """路径上是什么：种类，以及文件的字节或链接指向哪里；什么都没有时是 None。"""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    content = path.read_bytes() if stat.S_ISREG(mode) else os.readlink(path) if stat.S_ISLNK(mode) else None
    return stat.S_IFMT(mode), content


@pytest.mark.parametrize("kind", ["record", "fifo", "dangling-link", "unreadable"])
def test_whatever_is_at_out_is_left_alone(tmp_path: Path, kind: str) -> None:
    # --out 处已有东西或看不了：命令写对、写错都拒绝比，那里的东西原样留着，也不建链接指向的文件。
    formal = store(tmp_path / "formal-01" / "record", make_events([(0, "monster", "CombatRoom")]))
    host = fake_host(tmp_path)
    locked = tmp_path / "locked"
    if kind == "record":
        out = formal / lockstep.EVENTS_FILE  # 误指到一份对拍记录的事件流
    elif kind == "fifo":
        out = tmp_path / "pipe"
        os.mkfifo(out)
    elif kind == "dangling-link":
        out = tmp_path / "link"
        out.symlink_to(tmp_path / "nowhere.json")
    else:
        if os.geteuid() == 0:
            pytest.skip("root 看得了没有权限的目录")
        locked.mkdir()
        out = locked / "pass.json"
    before = what_is_at(out)
    if kind == "unreadable":
        locked.chmod(0)
    try:
        assert lockstep_all.main(["--host", str(host), "--formal", str(formal), "--trial", str(a_trial(tmp_path)), "--out", str(out)]) == 2
        with pytest.raises(SystemExit) as refused:
            lockstep_all.main(["--host", str(host), "--formal", str(formal), "--out", str(out)])
        assert refused.value.code == 2
    finally:
        if locked.exists():
            locked.chmod(0o755)

    assert what_is_at(out) == before
    assert not (tmp_path / "nowhere.json").exists()


def test_a_capture_written_at_out_is_not_overwritten(tmp_path: Path) -> None:
    # --out 和 --keep-captures 要存的一份比对输入是同一个文件：重比中写出了比对输入，通过记录不覆盖它。
    formal = store(tmp_path / "formal-01" / "record", make_events([(0, "monster", "CombatRoom")]))
    captures = tmp_path / "captures"
    out = captures / lockstep_all.capture_name(0, lockstep_all.TRIAL)

    code = lockstep_all.main(["--host", str(fake_host(tmp_path)), "--formal", str(formal), "--trial", str(a_trial(tmp_path)), "--out", str(out), "--keep-captures", str(captures)])

    assert code == 2
    assert json.loads(out.read_text(encoding="utf-8").splitlines()[0])["kind"] == "host_lockstep"


def test_the_pass_record_is_created_never_overwritten(tmp_path: Path) -> None:
    # captures 还不存在：开始时 captures/../notes.json 处看不到东西；重比中建了 captures，写通过记录时那里是使用者的 notes.json。
    formal = store(tmp_path / "formal-01" / "record", make_events([(0, "monster", "CombatRoom")]))
    notes = tmp_path / "notes.json"
    notes.write_bytes(b"my notes")
    captures = tmp_path / "captures"

    code = lockstep_all.main(["--host", str(fake_host(tmp_path)), "--formal", str(formal), "--trial", str(a_trial(tmp_path)), "--out", str(captures / ".." / "notes.json"), "--keep-captures", str(captures)])

    assert code == 2
    assert notes.read_bytes() == b"my notes"


def fail_writing_the_pass_record(monkeypatch: pytest.MonkeyPatch) -> None:
    """磁盘满：新建通过记录（独占创建）照常成功，往里写时出错。"""
    opening = Path.open

    class DiskFull:
        def __init__(self, file: Any) -> None:
            self.file = file

        def __enter__(self) -> "DiskFull":
            return self

        def __exit__(self, *exc: object) -> None:
            self.file.close()

        def write(self, text: str) -> int:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    def open_on_full_disk(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        file = opening(path, mode, *args, **kwargs)
        return DiskFull(file) if mode == "x" else file

    monkeypatch.setattr(Path, "open", open_on_full_disk)


def test_a_write_that_fails_leaves_nothing_at_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 写时出错：那里不留半截，空间够了以后同一个 --out 照样能写。
    formal = store(tmp_path / "formal-01" / "record", make_events([(0, "monster", "CombatRoom")]))
    host = fake_host(tmp_path)
    fail_writing_the_pass_record(monkeypatch)
    code, out = run(tmp_path, host, [formal])
    assert (code, out.exists()) == (2, False)

    monkeypatch.undo()
    assert run(tmp_path, host, [formal])[0] == lockstep_all.EXIT_FLOOR_NOT_MET


def test_a_write_that_fails_on_a_volume_gone_read_only_is_still_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 写时出错后卷变成只读，刚建的文件也删不掉：照样按拒绝比退出，不当成有记录不一致。
    formal = store(tmp_path / "formal-01" / "record", make_events([(0, "monster", "CombatRoom")]))
    fail_writing_the_pass_record(monkeypatch)

    def read_only(path: Path, missing_ok: bool = False) -> None:
        raise OSError(errno.EROFS, os.strerror(errno.EROFS))

    monkeypatch.setattr(Path, "unlink", read_only)

    assert run(tmp_path, fake_host(tmp_path), [formal])[0] == 2


@pytest.mark.parametrize("stream", [None, b"not gzip", gzip.compress(b'{"seq": 0, "kind": "launch"}\n{"seq": 1,\n')], ids=["missing", "not-gzip", "line-not-json"])
def test_an_unreadable_record_is_refused_by_both_entries(tmp_path: Path, stream: bytes | None) -> None:
    record = tmp_path / "formal-01" / "record"
    if stream is not None:
        record.mkdir(parents=True)
        (record / lockstep.EVENTS_FILE).write_bytes(stream)
    host = fake_host(tmp_path)

    code, out = run(tmp_path, host, [record])

    assert (code, out.exists()) == (2, False)
    assert lockstep.main(["--record", str(record), "--host", str(host)]) == 2


def test_a_host_that_cannot_start_is_a_host_error(tmp_path: Path) -> None:
    formal = store(tmp_path / "formal-01" / "record", make_events([(0, "monster", "CombatRoom")]))
    host = fake_host(tmp_path)
    host.chmod(0o644)
    assert run(tmp_path, host, [formal])[0] == 3


def test_a_room_with_only_decisions_compared_still_counts(tmp_path: Path) -> None:
    # 进了休息点、选完就退了：休息点里没有带房间的比对点，只有进地图点时的存档和休息点的选项。
    events = make_events([(0, "monster", "CombatRoom"), (0, "rest_site", "RestSiteRoom")])
    entering = events[3]
    entering["location"]["room"] = None
    entering["point"]["pre_finished_room"] = None
    events.insert(4, {"seq": 3.5, "kind": "rest_option", "run": 0, "ms": 0, "options": [{"$type": "SmithRestSiteOption"}], "index": 0})
    formal = store(tmp_path / "formal-01" / "record", events)

    code, out = run(tmp_path, fake_host(tmp_path), [formal])

    assert code == lockstep_all.EXIT_FLOOR_NOT_MET
    assert json.loads(out.read_text(encoding="utf-8"))["records"][1]["rooms"] == {"monster": 1, "rest_site": 1}


def test_situations_count_rewards_taken_and_cards_picked(tmp_path: Path) -> None:
    # 满栏时点了两次药水奖励，游戏只给了一次；选牌奖励里选的是献祭，不是牌。
    events = make_events([(0, "monster", "CombatRoom")])[:-1]
    n = len(events)
    cards = [{"$type": "Bash", "Id": "CARD.BASH"}, {"$type": "Anger", "Id": "CARD.ANGER"}]
    events += [
        {"seq": n, "kind": "reward_select", "run": 0, "ms": 0, "reward": {"$type": "PotionReward"}},
        {"seq": n + 1, "kind": "reward_select", "run": 0, "ms": 0, "reward": {"$type": "PotionReward"}},
        {"seq": n + 2, "kind": "reward_select", "run": 0, "ms": 0, "reward": {"$type": "CardReward"}},
        {"seq": n + 3, "kind": "choice_options", "run": 0, "ms": 0, "screen": "NCardRewardSelectionScreen", "args": {"options": cards, "extraOptions": [{"OptionId": "Skip"}, {"OptionId": "Sacrifice"}]}},
        {"seq": n + 4, "kind": "choice_result", "run": 0, "ms": 0, "result": {"indexes": [3]}},
        {"seq": n + 5, "kind": "main_menu", "run": 0, "ms": 0},
    ]
    formal = store(tmp_path / "formal-01" / "record", events, host_of(events, [{"seq": 5000, "kind": "input", "record_seq": n, "how": "refused"}]))

    code, out = run(tmp_path, fake_host(tmp_path), [formal])

    assert code == lockstep_all.EXIT_FLOOR_NOT_MET
    situations = json.loads(out.read_text(encoding="utf-8"))["coverage"]["situations"]
    assert (situations["potion_reward_taken"], situations["card_taken_from_combat_reward"], situations["card_reward_skipped"]) == (1, 0, 0)


def test_only_a_card_sent_to_exhaust_by_its_own_play_counts_as_played_and_exhausted(tmp_path: Path) -> None:
    # 游戏先记"打完"，再按出牌时定好的结果牌堆把牌移进消耗堆；出牌途中被别的牌的效果消耗掉的不算。
    def play(type_: str, card: int, pile: str) -> dict[str, Any]:
        return {"$type": type_, "RoundNumber": 1, "CardPlay": {"Card": {"combat_card_id": card}, "ResultPile": pile}}

    exhausted = [{"$type": "CardExhaustedEntry", "RoundNumber": 1, "Card": {"combat_card_id": card}} for card in (3, 5)]
    events = make_events([(0, "monster", "CombatRoom")])
    events[2]["net_state"] = {"Players": [{"turnNumber": 1, "piles": []}]}
    events[2]["extra"]["history"] = {
        "_entries": [
            play("CardPlayStartedEntry", 3, "Exhaust"),
            play("CardPlayFinishedEntry", 3, "Exhaust"),
            exhausted[0],
            play("CardPlayStartedEntry", 4, "Discard"),
            exhausted[1],
            play("CardPlayFinishedEntry", 4, "Discard"),
        ]
    }
    formal = store(tmp_path / "formal-01" / "record", events)

    code, out = run(tmp_path, fake_host(tmp_path), [formal])

    assert code == lockstep_all.EXIT_FLOOR_NOT_MET
    assert json.loads(out.read_text(encoding="utf-8"))["coverage"]["situations"]["cards_exhausted"] == 1


def test_a_run_ended_the_same_way_on_both_sides_counts_as_finished_once(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    events = make_events([(0, "monster", "CombatRoom")])
    events.insert(-1, {"seq": len(events) - 1, "kind": "run_ended", "run": 0, "ms": 0, "victory": True})
    events[-1]["seq"] = len(events) - 1
    formal = store(tmp_path / "formal-01" / "record", events, host_of(events, reason="victory"))

    code, out = run(tmp_path, fake_host(tmp_path), [formal])

    assert code == lockstep_all.EXIT_FLOOR_NOT_MET
    coverage = json.loads(out.read_text(encoding="utf-8"))["coverage"]
    assert coverage["situations"]["run_finished"] == 1
    assert "run_finished" not in coverage["unverified"]["situations"]
    # 通过记录里是标识，覆盖报告显示中文名。
    report = capsys.readouterr().out
    assert "| 打到一局结束 | 1 |" in report
    assert "- 比对程序判断不了有没有走到、按未验证算的情形：怪物的下一招靠随机决定、选牌时取消" in report


@pytest.mark.parametrize(
    ("result", "removed"),
    [
        ({"type": "Index", "indexes": []}, 0),
        ({"type": "Index", "indexes": [-1]}, 0),
        ({"type": "Index", "indexes": [2]}, 1),
        ({"type": "DeckCard", "deckCards": [{"DeckIndex": 2}]}, 1),
        ({"type": "CombatCard", "combatCards": [{"CombatCardIndex": 7}]}, 1),
    ],
    ids=["cancelled", "nothing-chosen", "by-index", "deck-card", "combat-card"],
)
def test_a_shop_removal_counts_only_once_a_card_is_removed(tmp_path: Path, result: dict[str, Any], removed: int) -> None:
    # 打开删牌界面后可以取消；点了这一格照样是一次商店里的决策。
    events = make_events([(0, "shop", "MerchantRoom")])[:-1]
    n = len(events)
    events += [
        {"seq": n, "kind": "merchant_purchase", "run": 0, "ms": 0, "entry": {"$type": "MerchantCardRemovalEntry"}, "cancelable": True},
        {"seq": n + 1, "kind": "merchant_card_removal", "run": 0, "ms": 0, "gold_cost": 75, "cancelable": True},
        {"seq": n + 2, "kind": "choice_request", "run": 0, "ms": 0, "method": "FromDeckForRemoval", "args": {}},
        {"seq": n + 3, "kind": "choice_result", "run": 0, "ms": 0, "result": result},
        {"seq": n + 4, "kind": "main_menu", "run": 0, "ms": 0},
    ]
    formal = store(tmp_path / "formal-01" / "record", events)

    code, out = run(tmp_path, fake_host(tmp_path), [formal])

    assert code == lockstep_all.EXIT_FLOOR_NOT_MET
    coverage = json.loads(out.read_text(encoding="utf-8"))["coverage"]
    assert coverage["situations"]["shop_card_removal"] == removed
    assert coverage["decisions"]["shop"]["商店 MerchantCardRemovalEntry"] == 1


def combat_capture(seq: int) -> dict[str, Any]:
    return {"seq": seq, "kind": "capture", "run": 0, "location": {"act": 0, "act_floor": 2, "room": "CombatRoom"}, "net_state": {"Players": [{"turnNumber": 1, "piles": []}]}, "extra": {}, "point": {"source": "checksum"}}


def card_play(seq: int, kind: str, action_id: int, target: int, state: str = "Finished") -> dict[str, Any]:
    action = {"type": "PlayCardAction", "id": action_id, "player_driven": True, "state": state, "net_action": {"targetId": target}}
    return {"seq": seq, "kind": kind, "run": 0, "in_combat": True, "action": action}


@pytest.mark.parametrize(("second", "different_targets"), [("Finished", 1), ("Canceled", 0)])
def test_only_card_plays_that_finished_count_as_targets_fought(second: str, different_targets: int) -> None:
    # 第二张牌在第一张没执行完时排进队列（连点），之后执行完或被取消。
    events = [
        combat_capture(0),
        card_play(1, "action_enqueued", 1, 101),
        card_play(2, "action_enqueued", 2, 102),
        card_play(3, "action_executed", 1, 101),
        card_play(4, "action_executed", 2, 102, state=second),
    ]
    rows = dict(lockstep_all.situation_rows(lockstep_all.situations(events, set())))
    assert rows["different_targets_in_one_combat"] == different_targets
    assert rows["cards_played_while_previous_action_animates"] == 1


@pytest.mark.parametrize(("play_done_first", "pending_end_turns"), [(False, 1), (True, 0)])
def test_ending_the_turn_counts_as_pending_by_the_queue_when_it_was_pressed(play_done_first: bool, pending_end_turns: int) -> None:
    # 按结束回合时前一张牌还没执行完就算一次；之后那张牌被取消，不追溯。
    end_turn = {"seq": 3, "kind": "action_enqueued", "run": 0, "in_combat": True, "action": {"type": "EndPlayerTurnAction", "id": 2, "player_driven": True, "state": "WaitingForExecution"}}
    play_finished = card_play(2, "action_executed", 1, 101, state="Finished" if play_done_first else "Canceled")
    events = [combat_capture(0), card_play(1, "action_enqueued", 1, 101)]
    events += [play_finished, end_turn] if play_done_first else [end_turn, {**play_finished, "seq": 4}]
    rows = dict(lockstep_all.situation_rows(lockstep_all.situations(events, set())))
    assert rows["end_turn_with_actions_pending"] == pending_end_turns


def test_an_answered_bundle_pick_passes_the_whole_recomparison(tmp_path: Path) -> None:
    # 整包选牌：几包牌在选牌请求的参数里比，宿主不写摆出的牌。
    events = make_events([(0, "monster", "CombatRoom")])[:-1]
    n = len(events)
    bundles = [[{"$type": "Bash", "Id": "CARD.BASH"}], [{"$type": "Anger", "Id": "CARD.ANGER"}]]
    events += [
        {"seq": n, "kind": "choice_request", "run": 0, "ms": 0, "method": "FromChooseABundleScreen", "args": {"bundles": bundles}},
        {"seq": n + 1, "kind": "choice_options", "run": 0, "ms": 0, "screen": "NChooseABundleSelectionScreen", "method": "ShowScreen", "args": {"bundles": bundles}},
        {"seq": n + 2, "kind": "choice_result", "run": 0, "ms": 0, "result": {"type": "Index", "indexes": [0]}},
        {"seq": n + 3, "kind": "main_menu", "run": 0, "ms": 0},
    ]
    host = host_of(events)
    assert not any(e["kind"] == "choice_offer" for e in host)
    formal = store(tmp_path / "formal-01" / "record", events, host)

    code, out = run(tmp_path, fake_host(tmp_path), [formal])

    assert code == lockstep_all.EXIT_FLOOR_NOT_MET
    assert json.loads(out.read_text(encoding="utf-8"))["records"][1]["compared_points"]["choice_request"] == 1


@pytest.mark.parametrize(("final", "different_targets"), [("Finished", 1), ("Canceled", 0)])
def test_a_card_play_resumed_under_a_new_id_counts_by_how_it_finally_ended(final: str, different_targets: int) -> None:
    # 第二张牌选牌时暂停，恢复后换成编号 7（action_resumed 只带新编号），按新编号执行完或被取消。
    events = [
        combat_capture(0),
        card_play(1, "action_enqueued", 1, 101),
        card_play(2, "action_executed", 1, 101),
        card_play(3, "action_enqueued", 2, 102),
        card_play(4, "action_resumed", 7, 102),
        card_play(5, "action_executed", 7, 102, state=final),
    ]
    rows = dict(lockstep_all.situation_rows(lockstep_all.situations(events, set())))
    assert rows["different_targets_in_one_combat"] == different_targets


def test_every_situation_has_a_snake_case_key_and_a_label() -> None:
    # 对照表覆盖能判断的每一行和判断不了的每一项，不多不少；标识是英文 snake_case。
    keys = [key for key, _ in lockstep_all.situation_rows({})] + list(lockstep_all.UNJUDGED_SITUATIONS)
    assert keys == list(lockstep_all.SITUATION_LABELS)
    assert all(re.fullmatch(r"[a-z]+(_[a-z]+)*", key) for key in keys)


def test_a_record_whose_recorder_hook_failed_is_refused_before_any_replay(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 挂钩没装上的记录先于其他拒绝的原因（这局从存档继续）报出，宿主一次也不起，不写通过记录。
    good = store(tmp_path / "formal-01" / "record", make_events([(0, "monster", "CombatRoom")]))
    events = make_events([(0, "monster", "CombatRoom")], seed="BROKEN")
    events[0]["patches"] += [{"target": "Merchant.OnTryPurchaseWrapper", "error": "找不到方法"}]
    events[1]["from_save"] = True
    broken = store(tmp_path / "formal-02" / "record", events)

    code, out = run(tmp_path, fake_host(tmp_path), [good, broken])

    assert (code, out.exists()) == (2, False)
    assert not (tmp_path / "captures").exists()
    assert f"拒绝比：{broken}：记录 mod 有 1 个挂钩没装上（第一个是 Merchant.OnTryPurchaseWrapper：找不到方法）" in capsys.readouterr().err


def test_host_built_from_another_commit_is_refused_before_replaying(tmp_path: Path) -> None:
    formal = store(tmp_path / "formal-01" / "record", make_events([(0, "monster", "CombatRoom")]))

    code, out = run(tmp_path, fake_host(tmp_path, commit="0" * 40), [formal])

    assert code == 2
    assert not out.exists()
    assert not (tmp_path / "captures").exists()


def test_trial_without_a_finished_combat_is_refused(tmp_path: Path) -> None:
    trial = store(tmp_path / "trial-01" / "record", make_events([(0, "ancient", "EventRoom")]))
    formal = store(tmp_path / "formal-01" / "record", make_events([(0, "monster", "CombatRoom")]))

    code, out = run(tmp_path, fake_host(tmp_path), [formal], [trial])

    assert code == 2
    assert not out.exists()
