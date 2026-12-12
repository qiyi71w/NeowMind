"""留存和归档里不起训练程序就能查的几件事：曲线数字怎么从每局摘要算、往 Google Drive 放哪几份检查点、整份替换的文件
写到一半出错时留下什么、外置硬盘和对拍记录那两份只加不删、宿主构建里有游戏文件时不存。

起训练程序、真的归档到另一块盘和备份目录的在 test_train.py。往 Windows 路径（经 robocopy）写的那一条只在本机验收里走。
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from neowmind import files
from neowmind import evaluation
from neowmind.evaluation import RUN_EXPLORATION, RUN_FINAL
from neowmind.retention import (
    ARCHIVE_MARGIN_BYTES,
    PULLED_PACKS,
    STAGING_VARIABLE,
    RetentionError,
    Storage,
    annotate,
    archive_run,
    backup_checkpoints,
    backup_lockstep,
    copy_files,
    copy_to_external,
    curve_rows,
    end_pool_reads,
    estimate_run,
    keep_host_build,
    move_results,
    read_state,
    space_shortfalls,
    write_run_description,
)
from neowmind.sampler import RESULT_AMBIGUOUS


def summary(steps: int, ascension: int, *, second_act: bool, act_one_elites: int = 0, end: str = "death", floor: int = 10) -> dict:
    return {
        "simulation_steps": steps,
        "ascension": ascension,
        "end_reason": end,
        "total_floor": floor,
        "entered_second_act": second_act,
        "entered_third_act": False,
        "reached_final_boss": False,
        "elites_fought": [act_one_elites, 0, 0],
    }


def write_segment(out: Path, segment: int, result: str | None, summaries: list[dict]) -> None:
    directory = out / f"segment-{segment:04d}"
    directory.mkdir(parents=True)
    (directory / "segment.json").write_text(json.dumps({"result": result, "segment": segment}))
    (directory / "summaries.jsonl").write_text("".join(json.dumps(line) + "\n" for line in summaries))


def test_curves_give_act_one_elites_of_runs_that_finished_act_one_and_drop_runs_voided_by_an_interruption(tmp_path):
    out = tmp_path / "out"
    # 第 1 段意外中断，回到 100 步的检查点：它在 100 步之后结束的那一局作废。
    write_segment(
        out,
        1,
        None,
        [
            summary(50, 10, second_act=True, act_one_elites=2),
            summary(90, 0, second_act=True, act_one_elites=0, end="victory", floor=50),
            summary(150, 10, second_act=True, act_one_elites=5),
        ],
    )
    (out / "interruptions.jsonl").write_text(json.dumps({"segment": 1, "resumed_simulation_steps": 100}) + "\n")
    write_segment(out, 2, "target_reached", [summary(120, 10, second_act=False), summary(130, 10, second_act=True, act_one_elites=1)])

    rows = curve_rows(out, window=100)

    first, second, whole = rows
    assert (first["simulation_steps_from"], first["simulation_steps_to"], first["all"]["runs"]) == (0, 100, 2)
    assert (second["all"]["runs"], second["ascension_10"]["act_one_finished_runs"]) == (2, 1)
    assert whole["scope"] == "run"
    totals = whole["all"]
    # 走完第一幕的 3 局打过 2、0、1 场第一幕的精英；作废的那一局（5 场）不算。
    assert (totals["runs"], totals["act_one_finished_runs"]) == (4, 3)
    assert totals["act_one_elites_fought_mean"] == pytest.approx(1.0)
    assert totals["act_one_no_elite_share"] == pytest.approx(1 / 3)
    assert (totals["win_rate"], whole["ascension_0"]["win_rate"], whole["ascension_10"]["win_rate"]) == (0.25, 1.0, 0.0)


def test_curves_leave_out_a_segment_that_ended_abnormally_until_its_interruption_is_recorded(tmp_path):
    out = tmp_path / "out"
    # 宿主断连、最后一步判不清：这一段会回到 100 步的检查点，但那要等下次启动记下中断才知道。
    write_segment(out, 1, RESULT_AMBIGUOUS, [summary(50, 10, second_act=False), summary(150, 10, second_act=False)])

    assert curve_rows(out, window=100) == []

    (out / "interruptions.jsonl").write_text(json.dumps({"segment": 1, "resumed_simulation_steps": 100}) + "\n")
    *_, whole = curve_rows(out, window=100)
    assert whole["all"]["runs"] == 1


def finished_run(out: Path, stream: str = "s") -> None:
    """一遍正常收场的训练：第 1 段有记录、有每局摘要。"""
    directory = out / "segment-0001"
    directory.mkdir(parents=True)
    (directory / "segment.json").write_text(json.dumps({"result": "target_reached", "segment": 1, "stream": stream, "started_at": 1.0}))
    (directory / "summaries.jsonl").write_text(json.dumps(summary(50, 10, second_act=False)) + "\n")


def packed_names(directory: Path) -> set[str]:
    names: set[str] = set()
    for path in directory.glob("records*.tar.zst"):
        with tarfile.open(path) as pack:
            names.update(pack.getnames())
    return names


def test_a_second_batch_of_evaluation_games_of_the_same_size_is_archived_before_it_is_cleared(tmp_path):
    out, archive = tmp_path / "out", tmp_path / "archive"
    finished_run(out)
    records = out / "evaluations" / "point-1"
    (records / "records").mkdir(parents=True)
    for name, content in (("a.json", b"aaaa"), ("b.json", b"bbbb")):
        (records / "records" / name).write_bytes(content)
    archive_run(out, Storage(archive=archive))
    assert not (records / "records").exists()
    # 评测按组补评：同一个评测点又写下一组，个数和字节数碰巧都和上一组一样。
    (records / "records").mkdir()
    for name, content in (("c.json", b"cccc"), ("d.json", b"dddd")):
        (records / "records" / name).write_bytes(content)

    archive_run(out, Storage(archive=archive))

    assert {"records/c.json", "records/d.json"} <= packed_names(archive / "runs" / "s" / "evaluations" / "point-1")
    # 归档索引记着评测的每个包里有哪些文件、什么时候打的：Colab 控制端换会话时按它逐组核对。
    packed = json.loads((out / "archive.json").read_text())["packed"]["evaluations/point-1/records"]
    members = packed["members"]
    assert {tar: sorted(member["files"]) for tar, member in members.items()} == {
        "evaluations/point-1/records.tar.zst": ["a.json", "b.json"],
        "evaluations/point-1/records.2.tar.zst": ["c.json", "d.json"],
    }
    assert members["evaluations/point-1/records.tar.zst"]["packed_at"] <= members["evaluations/point-1/records.2.tar.zst"]["packed_at"]


def test_records_whose_pack_is_gone_from_the_archive_are_packed_again_before_they_are_cleared(tmp_path):
    out, archive = tmp_path / "out", tmp_path / "archive"
    finished_run(out)
    # 第 2 段被杀：它的对局记录打进了包，但它还没收完账，训练目录里先不清。
    killed = out / "segment-0002"
    (killed / "records").mkdir(parents=True)
    (killed / "segment.json").write_text(json.dumps({"result": None, "segment": 2, "stream": "s", "started_at": 2.0}))
    (killed / "records" / "run-1.json").write_bytes(b"record")
    archive_run(out, Storage(archive=archive))
    pack = archive / "runs" / "s" / "segment-0002" / "records.tar.zst"
    assert pack.is_file() and (killed / "records" / "run-1.json").is_file()
    pack.unlink()
    entry = {"segment": 2, "resumed_simulation_steps": 0, "lost_seconds": 1.0, "lost_simulation_steps": 0}
    (out / "interruptions.jsonl").write_text(json.dumps(entry) + "\n")

    report = archive_run(out, Storage(archive=archive))

    # 包里的文件都还在训练目录里：另打一个包，照常归档，索引里不再列着不在盘上的那个包名。
    destination = archive / "runs" / "s"
    assert report["archived"] and "records/run-1.json" in packed_names(destination / "segment-0002")
    state = read_state(destination)
    assert state["last_archive"]["archived"]
    assert all((destination / tar).is_file() for entry in state["packed"].values() for tar in entry["tars"])


def evaluation_archived_once(out: Path, archive: Path) -> Path:
    """一遍训练归档过一次：评测点的一组对局记录打进了包，从训练目录清掉。返回存档里这一遍的目录。"""
    finished_run(out)
    records = out / "evaluations" / "point-1" / "records"
    records.mkdir(parents=True)
    (records / "a.json").write_bytes(b"aaaa")
    assert archive_run(out, Storage(archive=archive))["archived"]
    assert not records.exists()
    return archive / "runs" / "s"


def test_a_pack_gone_from_the_archive_whose_games_are_only_in_it_is_reported_and_nothing_is_archived(tmp_path):
    out, archive = tmp_path / "out", tmp_path / "archive"
    destination = evaluation_archived_once(out, archive)
    (destination / "evaluations" / "point-1" / "records.tar.zst").unlink()
    # 同一个评测点又写下一组：旧包里那一局已经清掉，只在那个不在了的包里。
    (out / "evaluations" / "point-1" / "records").mkdir()
    (out / "evaluations" / "point-1" / "records" / "b.json").write_bytes(b"bbbb")
    before = read_state(out)

    with pytest.raises(RetentionError, match=re.escape("evaluations/point-1/records.tar.zst")):
        archive_run(out, Storage(archive=archive))

    assert read_state(out) == before and (out / "evaluations" / "point-1" / "records" / "b.json").is_file()
    assert not (destination / "evaluations" / "point-1" / "records.2.tar.zst").exists()


@pytest.mark.parametrize("staging", [False, True])
def test_switching_to_an_empty_archive_disk_is_refused_with_the_missing_packs_unless_it_is_staging(tmp_path, staging):
    out = tmp_path / "out"
    evaluation_archived_once(out, tmp_path / "old")
    indexed = sorted(tar for entry in read_state(out)["packed"].values() for tar in entry["tars"])
    new = Storage(archive=tmp_path / "new", staging=staging)
    new.archive.mkdir()

    if staging:
        # Colab 运行时上的存档目录是暂存区：包被拉走了，不核对，照旧归档。
        assert archive_run(out, new)["archived"]
        return
    with pytest.raises(RetentionError) as refused:
        archive_run(out, new)
    assert indexed and all(tar in str(refused.value) for tar in indexed)
    assert not (tmp_path / "new" / "runs" / "s" / "archive.json").exists()


def test_the_staging_mark_is_read_from_the_environment():
    assert Storage.from_environment({STAGING_VARIABLE: "1"}).staging and not Storage.from_environment({}).staging


def run_with_records(out: Path, staging: Path, pulled: bytes) -> Path:
    """一遍训练第 1 段的对局记录还没打包；暂存区里这一遍的目录下写着已经拉走的包名 pulled（原样）。返回那个目录。"""
    finished_run(out)
    (out / "segment-0001" / "records").mkdir()
    (out / "segment-0001" / "records" / "run-1.record").write_bytes(b"record")
    destination = staging / "runs" / "s"
    destination.mkdir(parents=True)
    (destination / PULLED_PACKS).write_bytes(pulled)
    return destination


def test_pack_names_already_pulled_from_the_staging_area_are_not_used_again(tmp_path):
    out = tmp_path / "out"
    # 索引不知道这个路径打过包（训练目录是打包之前的样子放回来的），拉走过的名字中间空着第 2 号。
    pulled = ["segment-0001/records.tar.zst", "segment-0001/records.3.tar.zst", "segment-0001/ledgers.tar.zst"]
    destination = run_with_records(out, tmp_path / "staging", json.dumps(pulled).encode())

    assert archive_run(out, Storage(archive=tmp_path / "staging", staging=True))["archived"]

    assert sorted(path.name for path in (destination / "segment-0001").glob("*.tar.zst")) == ["records.4.tar.zst"]
    with tarfile.open(destination / "segment-0001" / "records.4.tar.zst") as pack:
        assert pack.getnames() == ["records/run-1.record"]
    state = read_state(out)
    assert state["packed"]["segment-0001/records"]["tars"] == ["segment-0001/records.4.tar.zst"]
    assert sorted(state["pack_names"]["segment-0001/records"]) == ["segment-0001/records.3.tar.zst", "segment-0001/records.4.tar.zst", "segment-0001/records.tar.zst"]


@pytest.mark.parametrize(
    "pulled",
    [b'["segment-0001/records.tar.zst"', b'{"packs": []}', b"[1]", b'["\xff"]', b'["segment-0001/records"]', b'[".tar.zst"]', b'["/segment-0001/records.tar.zst"]', b'["segment-0001/../records.tar.zst"]'],
    ids=["cut", "object", "not-names", "not-utf8", "not-a-pack", "no-path", "absolute", "up-level"],
)
def test_an_unreadable_list_of_pulled_pack_names_refuses_the_archive(tmp_path, pulled):
    out = tmp_path / "out"
    destination = run_with_records(out, tmp_path / "staging", pulled)

    with pytest.raises(RetentionError, match=PULLED_PACKS):
        archive_run(out, Storage(archive=tmp_path / "staging", staging=True))

    assert not list(destination.rglob("*.tar.zst")) and (out / "segment-0001" / "records" / "run-1.record").is_file()


def test_an_archive_that_is_not_a_staging_area_does_not_read_pulled_pack_names(tmp_path):
    out = tmp_path / "out"
    destination = run_with_records(out, tmp_path / "archive", b"not a list")

    assert archive_run(out, Storage(archive=tmp_path / "archive"))["archived"]

    assert read_state(out)["packed"]["segment-0001/records"]["tars"] == ["segment-0001/records.tar.zst"]
    assert (destination / "segment-0001" / "records.tar.zst").is_file()


def test_a_pack_an_older_version_recorded_as_a_copied_file_is_not_deleted_from_the_archive_after_again(tmp_path):
    out, archive = tmp_path / "out", tmp_path / "archive"
    destination = evaluation_archived_once(out, archive)
    pack = "evaluations/point-1/records.tar.zst"
    content = (destination / pack).read_bytes()
    # 训练目录从存档放回来，旧版本归档时把里面的包当单个文件记进了 copied。
    (out / pack).write_bytes(content)
    index = json.loads((out / "archive.json").read_text())
    status = (out / pack).stat()
    index["copied"][pack] = [status.st_size, status.st_mtime_ns]
    (out / "archive.json").write_text(json.dumps(index))

    # 重评把结果目录移进历史目录，再归档回同一块盘。
    history = out / "evaluations" / "point-1@20270101T000000Z"
    move_results(out, out / "evaluations" / "point-1", history)
    assert archive_run(out, Storage(archive=archive))["archived"]

    # 历史索引按原来的名字找得到这个包，内容没变；它不算拷进存档的单个文件。
    state = json.loads((destination / "archive.json").read_text())
    assert state["packed"][f"evaluations/{history.name}/records"]["tars"] == [pack]
    assert (destination / pack).read_bytes() == content and pack not in state["copied"] and pack not in state["removed"]


def test_a_new_pack_of_a_history_directory_holding_an_older_pack_file_does_not_take_that_files_name(tmp_path):
    out, disk = tmp_path / "out", tmp_path / "disk"
    destination = evaluation_archived_once(out, disk)
    old = "evaluations/point-1/records.tar.zst"
    # 训练目录从存档放回来，带着存档的包 A；重评把结果目录连同 A 移进历史目录，历史目录下又写了一份新的对局记录。
    (out / old).write_bytes((destination / old).read_bytes())
    history = out / "evaluations" / "point-1@20270101T000000Z"
    move_results(out, out / "evaluations" / "point-1", history)
    (history / "records").mkdir()
    (history / "records" / "b.json").write_bytes(b"bbbb")
    assert archive_run(out, Storage(archive=disk))["archived"]
    tars = read_state(out)["packed"][f"evaluations/{history.name}/records"]["tars"]
    assert tars == [old, f"evaluations/{history.name}/records.2.tar.zst"]

    # 换到一块没有新包的盘：训练目录里随结果移过来的 A 不能顶替新包，缺新包就拒绝，那块盘上的索引不动。
    other = tmp_path / "other"
    shutil.copytree(disk, other)
    (other / "runs" / "s" / tars[-1]).unlink()
    published = (other / "runs" / "s" / "archive.json").read_bytes()
    with pytest.raises(RetentionError, match=re.escape(tars[-1])):
        archive_run(out, Storage(archive=other))
    assert (other / "runs" / "s" / "archive.json").read_bytes() == published


def test_partial_records_of_crashed_hosts_are_packed_with_the_segment_and_the_evaluation_before_they_are_cleared(tmp_path):
    out, archive = tmp_path / "out", tmp_path / "archive"
    finished_run(out)
    segment = out / "segment-0001" / "crashes" / "host-01-0001.record"
    evaluation = out / "evaluations" / "point-1" / "crashes" / "session-0001-host-02-0001.record"
    for path in (segment, evaluation):
        path.parent.mkdir(parents=True)
        path.write_text("neowmind-run-record 1\nfailure 1 写不了走向文件\n")
    # 另一次启动写半截记录时被打断，只留下写到一半的临时文件。
    residue = segment.with_name("host-01-0002.record.tmp")
    residue.write_text("neowmind-run-record 1\nstep 0 client 3 1 ")

    archive_run(out, Storage(archive=archive))

    base = archive / "runs" / "s"
    for pack, member in ((base / "segment-0001" / "crashes.tar.zst", "crashes/host-01-0001.record"), (base / "evaluations" / "point-1" / "crashes.tar.zst", "crashes/session-0001-host-02-0001.record")):
        with tarfile.open(pack) as packed:
            assert packed.getnames() == [member]
    assert not segment.parent.exists() and not evaluation.parent.exists()


def test_a_stream_name_that_is_not_one_directory_name_is_refused_before_archiving(tmp_path):
    out, archive = tmp_path / "out", tmp_path / "archive"
    finished_run(out, stream="../escape")
    (archive / "runs").mkdir(parents=True)

    with pytest.raises(RetentionError):
        archive_run(out, Storage(archive=archive))

    assert sorted(os.listdir(archive)) == ["runs"] and not os.listdir(archive / "runs")


def test_archiving_a_run_into_itself_is_refused_and_leaves_it_alone(tmp_path):
    archive = tmp_path / "archive"
    out = archive / "runs" / "s"
    finished_run(out)
    summaries = (out / "segment-0001" / "summaries.jsonl").read_bytes()

    with pytest.raises(RetentionError):
        archive_run(out, Storage(archive=archive))

    assert (out / "segment-0001" / "summaries.jsonl").read_bytes() == summaries


def test_archived_files_and_their_directories_are_on_disk_before_the_working_copies_go(tmp_path, monkeypatch):
    # 存档的根和它的上一层都是这次新建的：它们的目录项也要落盘。
    out, archive = tmp_path / "out", tmp_path / "fresh" / "archive"
    finished_run(out)
    (out / "segment-0001" / "records").mkdir()
    (out / "segment-0001" / "records" / "run-1.json").write_bytes(b"record")
    synced: set[tuple[int, int]] = set()
    fsync = os.fsync

    def recording(descriptor: int) -> None:
        status = os.fstat(descriptor)
        synced.add((status.st_dev, status.st_ino))
        fsync(descriptor)

    monkeypatch.setattr(os, "fsync", recording)
    archive_run(out, Storage(archive=archive))

    archived = archive / "runs" / "s" / "segment-0001"
    assert not (out / "segment-0001" / "summaries.jsonl").exists()
    for path in (archived / "summaries.jsonl", archived / "records.tar.zst", archived, archive, tmp_path / "fresh", tmp_path):
        status = path.stat()
        assert (status.st_dev, status.st_ino) in synced, path


def test_a_backup_copy_follows_a_same_size_change_made_within_two_seconds(tmp_path):
    source, backup = tmp_path / "out", tmp_path / "backup"
    source.mkdir()
    (source / "run.json").write_text("aaaa")
    os.utime(source / "run.json", (1_000.0, 1_000.0))
    copy_files(source, str(backup), ["run.json"])
    (source / "run.json").write_text("bbbb")
    os.utime(source / "run.json", (1_000.5, 1_000.5))
    assert (source / "run.json").stat().st_mtime_ns % 1_000_000_000

    copy_files(source, str(backup), ["run.json"])

    assert (backup / "run.json").read_text() == "bbbb"


def test_the_run_description_leaves_out_local_paths_from_failures_and_keeps_author_text_as_written(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", "/tmp")
    out = tmp_path / "out"
    finished_run(out)
    record = json.loads((out / "segment-0001" / "segment.json").read_text())
    record["detail"] = "FileNotFoundError: /mnt/x/game/data_sts2/sts2.dll；见 D:\\data\\runs\\log.txt、\\\\wsl.localhost\\Ubuntu\\home\\someone\\log、/tmp/work/report"
    (out / "segment-0001" / "segment.json").write_text(json.dumps(record))
    note = "见 https://example.org/tmp/report"

    annotate(out, note=note)

    description = json.loads((out / "run.json").read_text())
    assert description["segments"][0]["detail"] == "FileNotFoundError: <path>；见 <path>、<path>、<tmp>/work/report"
    assert description["notes"][0]["text"] == note


def test_a_local_path_in_annotations_written_by_hand_stays_out_of_the_run_description(tmp_path):
    out = tmp_path / "out"
    finished_run(out)
    (out / "annotations.json").write_text(json.dumps({"purpose": "用 --out=/mnt/d/private-run/notes.json 复跑"}, ensure_ascii=False))

    write_run_description(out, read_state(out))

    assert json.loads((out / "run.json").read_text())["purpose"] == "用 --out=<path> 复跑"


@pytest.mark.parametrize(
    ("note", "path"),
    [
        ("见 [报告](https://example.org/report)、D:\\data\\private\\notes.txt", "D:\\data\\private\\notes.txt"),
        ("见 \\\\wsl.localhost\\Ubuntu\\home\\someone\\notes.txt", "\\\\wsl.localhost\\Ubuntu\\home\\someone\\notes.txt"),
        ("记录在/media/disk/notes里", "/media/disk/notes里"),
        ("用 --out=/mnt/d/private-run/notes.json 复跑", "/mnt/d/private-run/notes.json"),
        ("错误:/home/someone/run/log", "/home/someone/run/log"),
        ("见 file:///home/someone/report.html", "/home/someone/report.html"),
    ],
)
def test_a_note_with_a_local_path_is_refused_and_names_the_path(tmp_path, note, path):
    out = tmp_path / "out"
    finished_run(out)

    with pytest.raises(RetentionError, match=re.escape(path)):
        annotate(out, note=note)

    assert not (out / "annotations.json").exists()


def test_a_note_with_urls_and_relative_paths_is_kept_as_written(tmp_path):
    out = tmp_path / "out"
    finished_run(out)
    note = (
        "见 https://example.org/#/runs/report、[设计](https://example.org/a/b?x=/c/d)、https://example.org/items(42)/details/latest"
        " 和 docs/training-design.md、记录/试跑/报告.md；对局记录压到 1/3.5"
    )

    annotate(out, note=note)

    assert json.loads((out / "run.json").read_text())["notes"][0]["text"] == note


def test_correcting_the_reason_of_a_voided_run_keeps_the_time_it_was_first_voided(tmp_path):
    out = tmp_path / "out"
    finished_run(out)
    annotate(out, void="数据损坏")
    first = json.loads((out / "run.json").read_text())["void"]
    # 成绩报告拿作废的时刻和最终那一遍开始的时刻比先后：改原因不能把它挪后。
    (out / "annotations.json").write_text(json.dumps({"void": {"reason": "数据损坏", "at": "2026-12-01T00:00:00+00:00"}}))

    annotate(out, void="宿主的缺陷，探索阶段也走过")

    assert first["at"] and json.loads((out / "run.json").read_text())["void"] == {"reason": "宿主的缺陷，探索阶段也走过", "at": "2026-12-01T00:00:00+00:00"}


def test_the_backup_keeps_the_first_milestone_after_every_24_hours_and_the_latest_checkpoint():
    index = {}
    for hour in range(1, 51):
        name = f"checkpoint-{hour:06d}-milestone.pt"
        index[name] = {"name": name, "kind": "milestone", "sequence": hour, "training_seconds": hour * 3600.0 + 5}
    latest = "checkpoint-000051-resume.pt"
    index[latest] = {"name": latest, "kind": "resume", "sequence": 51, "training_seconds": 50.5 * 3600}

    assert backup_checkpoints(index) == ["checkpoint-000024-milestone.pt", "checkpoint-000048-milestone.pt", latest]


def test_a_file_replaced_atomically_keeps_its_old_content_when_the_writer_is_killed_half_way(tmp_path):
    path = tmp_path / "segment.json"
    files.write_json(path, {"result": None, "started_from": {"simulation_steps": 1_500}})
    before = path.read_bytes()
    partial = path.with_name(path.name + files.PARTIAL_SUFFIX)
    # 另一个进程整份替换它：新内容写了一半时停住，就在这时把那个进程杀掉。
    script = "import sys; from pathlib import Path; from neowmind.files import write_atomically; write_atomically(Path(sys.argv[1]), sys.argv[2].encode(), pause=60)"
    new = json.dumps({"result": "target_reached", "simulation_steps": 3_000})
    writer = subprocess.Popen([sys.executable, "-c", script, str(path), new], cwd=Path(__file__).resolve().parents[1])
    try:
        deadline = time.monotonic() + 30
        while not (partial.exists() and partial.stat().st_size):
            assert writer.poll() is None and time.monotonic() < deadline, "没等到写了一半"
            time.sleep(0.01)
    finally:
        writer.kill()
        writer.wait()

    assert 0 < partial.stat().st_size < len(new)
    assert path.read_bytes() == before
    assert json.loads(path.read_text())["started_from"] == {"simulation_steps": 1_500}


def test_the_external_copy_and_the_lockstep_backup_only_add_and_update(tmp_path):
    archive, lockstep, backup, external = (tmp_path / name for name in ("archive", "lockstep", "backup", "external"))
    (archive / "runs" / "a").mkdir(parents=True)
    (archive / "runs" / "a" / "run.json").write_text("first")
    (lockstep / "trial-1").mkdir(parents=True)
    (lockstep / "trial-1" / "events.jsonl.gz").write_bytes(b"record")
    storage = Storage(archive=archive, backup=str(backup), lockstep=lockstep)
    copy_to_external(storage, str(external))
    backup_lockstep(storage)
    # 原来那边删了一份、改了一份：外置硬盘和备份上删掉的那份还在，改了的跟着改。
    (lockstep / "trial-1" / "events.jsonl.gz").unlink()
    (archive / "runs" / "a" / "run.json").write_text("second, longer")

    copy_to_external(storage, str(external))
    backup_lockstep(storage)

    assert (external / "runs" / "a" / "run.json").read_text() == "second, longer"
    assert (external / "lockstep" / "trial-1" / "events.jsonl.gz").read_bytes() == b"record"
    assert (backup / "lockstep" / "trial-1" / "events.jsonl.gz").read_bytes() == b"record"


def test_a_host_build_with_game_files_beside_it_is_not_kept(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    (build / "neowmind-host").write_bytes(b"host")
    (build / "sts2.dll").write_bytes(b"game")

    with pytest.raises(RetentionError, match="游戏文件"):
        keep_host_build(tmp_path / "out", build / "neowmind-host")
    assert not (tmp_path / "out").exists()


def test_the_same_host_build_is_kept_once(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    (build / "neowmind-host").write_bytes(b"host")
    (build / "build-source.txt").write_text("commit abc\ndirty false\n")
    out = tmp_path / "out"

    first = keep_host_build(out, build / "neowmind-host")
    again = keep_host_build(out, build / "neowmind-host")
    (build / "neowmind-host").write_bytes(b"rebuilt host")
    changed = keep_host_build(out, build / "neowmind-host")

    assert first == again and (first["commit"], first["dirty"]) == ("abc", False)
    assert changed["digest"] != first["digest"]
    assert sorted(os.listdir(out / "host-builds")) == sorted({first["directory"].split("/")[1], changed["directory"].split("/")[1]})


def test_an_archive_on_the_same_disk_as_the_training_directory_must_fit_together_with_it(tmp_path, monkeypatch):
    # 训练目录和存档目录都在 tmp_path 这一块盘上（像 Colab 运行时的 /content）：各要 6 GiB，盘上剩 10 GiB 加留着的 1 GiB。
    # 各比各的都放得下，合起来放不下。
    free = 10 * 2**30 + ARCHIVE_MARGIN_BYTES
    monkeypatch.setattr("neowmind.retention.shutil.disk_usage", lambda path: SimpleNamespace(free=free))
    estimate = {"working_bytes": 6 * 2**30, "archive_bytes": 6 * 2**30}
    storage = Storage(archive=tmp_path / "archive")

    short = space_shortfalls(estimate, tmp_path / "out", storage)

    assert len(short) == 1 and "同一块盘上，合起来要 12.0 GiB" in short[0] and "只剩 10.0 GiB" in short[0]
    assert space_shortfalls({**estimate, "archive_bytes": 4 * 2**30}, tmp_path / "out", storage) == []


def test_the_estimate_counts_evaluation_decisions_at_the_configured_candidate_limit():
    # 最终那一遍 5 亿到 10 亿：10 个评测点各 1,000 局；7.5 亿和 10 亿各另读封存池 4,000 个种子（两个进阶各一遍）。
    # 最大的一次评测是读封存池的那一次：1,000 + 8,000 局。
    shape = {"rate": 30_000.0, "network_size": "192x4", "start_steps": 500_000_000, "target_steps": 1_000_000_000, "run_kind": RUN_FINAL}
    narrow = estimate_run(**shape, candidate_limit=128)
    wide = estimate_run(**shape, candidate_limit=256)
    assert estimate_run(**shape) == estimate_run(**shape, candidate_limit=176)

    # 每局按 1,000 步算，候选动作上限多 128 个，每步的分数和概率各多 128 个 float32：1,024 字节。
    assert narrow["evaluation_games"] == 10 * 1_000 + 2 * 8_000
    assert wide["archive_bytes"] - narrow["archive_bytes"] == pytest.approx(26_624_000_000, abs=1)
    assert wide["working_bytes"] - narrow["working_bytes"] == pytest.approx(9_216_000_000, abs=1)
    assert wide["backup_bytes"] == narrow["backup_bytes"]


@pytest.mark.parametrize(
    ("kind", "start", "target", "total", "largest"),
    [
        (RUN_EXPLORATION, 0, 430_000_000, 2_000, 2_000),
        (RUN_EXPLORATION, 0, 429_999_999, 0, 0),
        (RUN_FINAL, 0, 500_000_000, 4_000, 4_000),
        (RUN_FINAL, 500_000_000, 1_000_000_000, 8_000, 4_000),
        (RUN_FINAL, 750_000_000, 800_000_000, 0, 0),
    ],
)
def test_the_estimate_counts_the_extra_pools_read_at_the_evaluation_points_after_the_start(kind, start, target, total, largest):
    reads = end_pool_reads(kind, start, target)
    assert (sum(reads), max(reads, default=0)) == (total, largest)


def test_two_moves_into_history_in_the_same_second_each_get_their_own_directory(tmp_path, monkeypatch):
    # 同一秒里两次重评：第二次的历史目录另取一个名字，两份旧结果各自留着。
    second = time.gmtime(1_800_000_000)
    monkeypatch.setattr(evaluation.time, "gmtime", lambda: second)
    results = tmp_path / "evaluations" / "checkpoint-000001-evaluation"
    moved = []
    for content in ("first", "second"):
        (results / "groups").mkdir(parents=True)
        (results / "groups" / "development-a10-g0000.json").write_text(content)
        target = evaluation.history_directory(results)
        move_results(tmp_path, results, target)
        moved.append(target)

    assert len(set(moved)) == 2 and sorted(moved) == moved
    assert [(target / "groups" / "development-a10-g0000.json").read_text() for target in moved] == ["first", "second"]


def test_a_retry_after_a_failed_move_into_history_finds_the_packs_under_the_history_that_exists(tmp_path, monkeypatch):
    # 改名成历史目录出错一次：索引放回原样；重试另取的历史目录名下按索引找得到原来的包，名字和内容不变。
    results = tmp_path / "evaluations" / "checkpoint-000001-evaluation"
    (results / "groups").mkdir(parents=True)
    canonical = "evaluations/checkpoint-000001-evaluation/records"
    entry = {"files": 1, "bytes": 1, "listing": "listing", "tar": f"{canonical}.tar.zst", "tars": [f"{canonical}.tar.zst"]}
    files.write_json(tmp_path / "archive.json", {"packed": {canonical: entry}, "pack_names": {canonical: entry["tars"]}})
    rename = os.rename

    def fail_once(source, target):
        monkeypatch.setattr(os, "rename", rename)
        raise OSError("注入：改名出错")

    monkeypatch.setattr(os, "rename", fail_once)
    failed, retried = (results.with_name(f"{results.name}@20270101T00000{second}Z") for second in (0, 1))
    with pytest.raises(OSError, match="注入"):
        move_results(tmp_path, results, failed)
    move_results(tmp_path, results, retried)

    assert retried.is_dir() and not failed.exists()
    assert read_state(tmp_path)["packed"] == {f"evaluations/{retried.name}/records": entry}
