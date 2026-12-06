"""重比全部对拍记录的命令：用一个照记录写比对输入的假宿主，从命令行跑到通过记录和退出码。"""

import json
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


def make_events(rooms: list[tuple[int, str, str]], ascension: int = 0) -> list[dict[str, Any]]:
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
        {"seq": 0, "kind": "launch", "run": -1, "ms": 0, "game": GAME, "profile_copy": PROFILE},
        {"seq": 1, "kind": "run_started", "run": 0, "ms": 0, "from_save": False, "loaded_mods": ["NeowMindRecorder"], "players": [{"net_id": 1}], "seed": "SEED", "ascension": ascension},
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


def host_of(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """宿主照这份记录重走时写的比对输入：同样的比对点；停在记录用完输入的地方。"""
    host: list[dict[str, Any]] = [
        {"seq": -2, "kind": "host_lockstep", "game": GAME, "profile_sha256": {"settings.save": "cd" * 32}, "until_seq": None},
        {"seq": -1, "kind": "host_run_started", "local_net_id": 1},
    ]
    host += [{k: v for k, v in e.items() if k not in ("run", "ms")} for e in events if e["kind"] == "capture"]
    host.append({"seq": 10_000, "kind": "host_end", "reason": "record_end", "message": None, "next_record_seq": None})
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


def run(tmp_path: Path, host: Path, formal: list[Path], trial: list[Path] | None = None) -> tuple[int, Path]:
    out = tmp_path / "pass.json"
    argv = ["--host", str(host), "--formal", *map(str, formal), "--out", str(out), "--keep-captures", str(tmp_path / "captures")]
    if trial:
        argv += ["--trial", *map(str, trial)]
    return lockstep_all.main(argv), out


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
    formal = [store(tmp_path / f"formal-{i}" / "record", make_events(plan, ascension)) for i, (plan, ascension) in enumerate(zip(plans, ascensions))]

    result, out = run(tmp_path, fake_host(tmp_path), formal)

    assert result == code
    floor = json.loads(out.read_text(encoding="utf-8"))["hard_floor"]
    unmet = [c["condition"] for c in floor["conditions"] if not c["met"]]
    assert unmet == ([] if code == 0 else ["至少 1 局进阶 10"])
    assert floor["met"] is (code == 0)


def test_a_mismatching_record_leaves_no_pass_record(tmp_path: Path) -> None:
    events = make_events([(0, "monster", "CombatRoom")])
    host_events = host_of(events)
    host_events[2]["run_save"] = {"map_point_history": []}
    formal = store(tmp_path / "formal-01" / "record", events, host_events)

    code, out = run(tmp_path, fake_host(tmp_path), [formal])

    assert code == 1
    assert not out.exists()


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
