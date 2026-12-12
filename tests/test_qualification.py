"""评测资格的验收：资格生成（两次冷启动互比、重走核对、原子发布）、准入、每次评测前的复评、换钥匙。

用一份测试用的记录目录和资格检查点（tests/qualified.py）做；"改一位"是测试里注入的。进程是真的，宿主是假宿主，都在
CPU 上：只对进程和文件这一层算证据，G4 上的显卡和固定版本副本不在这里。
"""

import base64
import hashlib
import json
import os
import shutil
import stat
import signal
import subprocess
import sys
import tarfile
import threading
import time
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from published import Published, commit, publish as publish_checkout, rekey
from qualified import GROUP, HOSTS, INTERVAL, PROCESS, REPO_ROOT, Qualified, build, fake_game
from neowmind import qualify as qualify_module
from neowmind import report
from neowmind import retention
from neowmind.checkpoint import read_checkpoint, write_checkpoint
from neowmind.evaluation import ADMITTED_BY, DEVELOPMENT, RUN_FINAL, run_id, run_name
from neowmind.evaluation_pools import load_pools
from neowmind import qualification
from neowmind.qualification import IMAGE_VARIABLE, NoRecord, Round, RecordExists, admit, keep_round, key_name, publish, record_digest
from neowmind.retention import ARCHIVE_VARIABLE, Storage, archive_run, copy_to_external, read_state, write_state
from neowmind.train import current_key, read_environment

SEEDS = load_pools()[DEVELOPMENT]
FIRST = "checkpoint-000001-evaluation.pt"
SECOND = "checkpoint-000002-evaluation.pt"


def command(module: str, qualified: Qualified, *extra: str) -> list[str]:
    return [sys.executable, "-m", f"neowmind.{module}", "--host", str(qualified.host), *PROCESS, *extra]


def run(arguments: list[str], qualified: Qualified, game: Path | None = None, cwd: Path = REPO_ROOT, **behaviour: object) -> subprocess.CompletedProcess:
    return subprocess.run(arguments, cwd=cwd, env=qualified.environment(game, **behaviour), timeout=600, capture_output=True, text=True)


def train(qualified: Qualified, out: Path, target: int, *extra: str, records: Path | None = None, game: Path | None = None) -> subprocess.CompletedProcess:
    arguments = command(
        "train", qualified, *qualified.qualification(records),
        "--out", str(out), "--stream", "qualification-test", "--target-steps", str(target),
        "--no-compile", "--network", "128x4", "--batch-decisions", "256", "--common-length", "10", "--evaluation-interval-steps", str(INTERVAL), *extra,
    )  # fmt: skip
    return run(arguments, qualified, game)


def evaluate(qualified: Qualified, checkpoint: Path, *extra: str, records: Path | None = None, game: Path | None = None) -> subprocess.CompletedProcess:
    return run(command("evaluate", qualified, *qualified.qualification(records), "--checkpoint", str(checkpoint), *extra), qualified, game)


def results(out: Path, name: str) -> Path:
    return out / "evaluations" / Path(name).stem


def groups(directory: Path) -> dict[str, dict]:
    return {path.stem: json.loads(path.read_text()) for path in sorted((directory / "groups").glob("*.json"))}


def files(directory: Path) -> dict[str, bytes]:
    return {path.relative_to(directory).as_posix(): path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()}


def published(records: Path) -> Path:
    [path] = records.glob("*/*.json")
    return path


def flip_record_score(records: Path, *, digest: bool) -> None:
    """通过记录里第一组第一局第 2 个网络决策的第一个分数翻一位；digest 为真时按改后的内容重算校验摘要。"""
    path = published(records)
    record = json.loads(path.read_bytes())
    trace = record["first_group"][0]["trace"]
    data = bytearray(base64.b64decode(trace["scores"]))
    data[2 * trace["width"]] ^= 1
    trace["scores"] = base64.b64encode(bytes(data)).decode("ascii")
    if digest:
        record["digest"] = record_digest(record)
    path.write_text(json.dumps(record))


def owe_first_evaluation(out: Path) -> None:
    """第一个评测点的评测结果整个不在：这份评测检查点上全部的组都欠着。"""
    shutil.rmtree(results(out, FIRST))


@pytest.fixture(scope="module")
def admitted(qualified: Qualified, tmp_path_factory) -> tuple[Path, str]:
    """一遍试跑从零训到第一个评测点（600 步），过了准入、复评之后评完。给出输出目录和命令的标准错误。"""
    out = tmp_path_factory.mktemp("admitted") / "out"
    done = train(qualified, out, INTERVAL)
    assert done.returncode == 0, done.stderr
    return out, done.stderr


@pytest.fixture
def copied(admitted: tuple[Path, str], tmp_path: Path) -> Path:
    out = tmp_path / "out"
    shutil.copytree(admitted[0], out)
    return out


# ---- 准入的验收 ----


def test_an_empty_record_directory_lets_neither_formal_training_nor_an_evaluation_through(qualified, copied, tmp_path):
    empty = tmp_path / "records"
    empty.mkdir()

    formal = train(qualified, tmp_path / "formal", 3 * INTERVAL, "--run-kind", "exploration", "--evaluation-interval-steps", "50000000", records=empty)
    owe_first_evaluation(copied)
    evaluation = evaluate(qualified, copied / "checkpoints" / FIRST, records=empty)

    for done in (formal, evaluation):
        assert done.returncode == 1 and "没有与当前钥匙对应的通过记录" in done.stderr
    # 不写检查点、不打局，记录目录仍为空。
    assert not any((tmp_path / "formal").iterdir())
    assert not results(copied, FIRST).exists()
    assert not any(empty.iterdir())


def test_a_record_generated_into_an_empty_directory_lets_the_first_evaluation_point_through(qualified, admitted):
    out, stderr = admitted
    # 记录目录里只多了一条以当前钥匙命名的记录，没有临时文件。
    assert [path.suffix for path in qualified.records.rglob("*") if path.is_file()] == [".json"]
    path = published(qualified.records)
    record = json.loads(path.read_bytes())
    assert path.stem == record["key_name"] == key_name(record["key"]) and record["digest"] == record_digest(record)
    assert (record["key"]["group_size"], record["key"]["step_limit"], record["key"]["entity_limit"], record["key"]["candidate_limit"]) == (GROUP, 10_000, 8, 4)
    # 动作序列是对局记录里每一步选的（宿主自己走的也在），和对局记录的 SHA-256 一起记下。
    assert len(record["runs"]) == 1_000 and all(len(run["actions"]) == run["steps"] and run["record_sha256"] for run in record["runs"])
    # 两个进阶各自的局数合计，键是 snake_case。
    assert {ascension: counts["runs"] for ascension, counts in record["counts"].items()} == {"ascension_10": 500, "ascension_0": 500}
    assert [(run["ascension"], run["seed_index"]) for run in record["first_group"]] == [(10, index) for index in range(GROUP)] + [(0, index) for index in range(GROUP)]
    # 重走核对：每个进阶按种子序号等距抽 10 局。
    assert [(run["ascension"], run["seed_index"]) for run in record["replay"]["runs"]] == [(ascension, 50 * index) for ascension in (10, 0) for index in range(10)]

    # 准入找到它；没有上一个评测检查点，复评在资格检查点上重评第一组、和记录逐位相同，然后开评。
    assert "复评和通过记录里资格检查点上的第一组逐位相同" in stderr
    directory = results(out, FIRST)
    recheck = json.loads((directory / "rechecks" / "recheck-0001" / "session-0001.json").read_text())
    assert recheck["result"] == "completed" and recheck["groups"] == ["development-a10-g0000", "development-a00-g0000"]
    found = groups(directory)
    assert len(found) == 2 * 500 // GROUP and all(group[ADMITTED_BY] == path.name for group in found.values())
    assert json.loads((directory / "session-0001.json").read_text())["qualification"] == path.name


def test_a_publication_killed_before_the_rename_counts_as_no_record(qualified, copied, tmp_path):
    records = tmp_path / "records"
    arguments = command("qualify", qualified, *qualified.qualification(records), "--work", str(tmp_path / "work"), "--publish-pause-seconds", "600")
    process = subprocess.Popen(arguments, cwd=REPO_ROOT, env=qualified.environment(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 300
        # 临时文件写完（最后一个字节是换行；之后停在发布之前）才杀。
        while not any(path.read_bytes().endswith(b"\n") for path in records.glob("*/*.tmp")):
            assert process.poll() is None and time.monotonic() < deadline, "没等到临时文件写完"
            time.sleep(0.05)
    finally:
        process.kill()
        process.wait()

    assert not list(records.glob("*/*.json"))
    owe_first_evaluation(copied)
    done = evaluate(qualified, copied / "checkpoints" / FIRST, records=records)
    assert done.returncode == 1 and "没有与当前钥匙对应的通过记录" in done.stderr
    assert not results(copied, FIRST).exists()


def test_the_fixing_sampling_evaluation_runs_without_a_record_and_leaves_none(qualified, tmp_path):
    out = tmp_path / "fixing"
    shutil.copytree(qualified.checkpoint.parent.parent, out)
    empty = tmp_path / "records"
    empty.mkdir()

    done = evaluate(qualified, out / "checkpoints" / FIRST, records=empty)

    assert done.returncode == 0, done.stderr
    directory = results(out, FIRST)
    found = groups(directory)
    # 照跑，但不经准入、不复评：结果里没有通过记录，也不留给下一次复评比的分数；记录目录仍为空。
    assert len(found) == 2 * 500 // GROUP and not any(ADMITTED_BY in group for group in found.values())
    assert not (directory / "rechecks").exists() and not (directory / "first-group").exists()
    assert not any(empty.iterdir())


CHANGED = run_id(DEVELOPMENT, 0, 7)


def flip_a_score(work: Path) -> None:
    path = work / "pass-2" / "decisions" / f"{run_name(CHANGED)}.decisions"
    saved = torch.load(path)
    saved["scores"].view(torch.int32)[3, 0] ^= 1
    torch.save(saved, path)


def change_a_host_action(work: Path) -> None:
    """改宿主自己走的那一步选的下标（模拟步序 3，对局记录第 8 行的第 5 列）：网络决策、分数和结局都不动。"""
    path = work / "pass-2" / "records" / f"{run_name(CHANGED)}.record"
    lines = path.read_text().splitlines(keepends=True)
    assert lines[7].startswith("step 3 auto 1 0 ")
    lines[7] = lines[7].replace("step 3 auto 1 0 ", "step 3 auto 1 1 ", 1)
    path.write_text("".join(lines))


def drop_a_run(work: Path) -> None:
    path = work / "pass-2" / "groups" / "development-a00-g0001.json"
    found = json.loads(path.read_text())
    found["runs"].pop()
    path.write_text(json.dumps(found))


def drop_both_records(work: Path) -> None:
    """两遍里这一局都没有对局记录，网络决策和分数都在。"""
    for number in (1, 2):
        (work / f"pass-{number}" / "records" / f"{run_name(CHANGED)}.record").unlink()


def truncate_decisions(work: Path) -> None:
    path = work / "pass-2" / "decisions" / f"{run_name(CHANGED)}.decisions"
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


@pytest.mark.parametrize(
    "change, reported",
    [
        (flip_a_score, f"种子 {SEEDS[7]}（开发池第 7 个）、进阶 0、第 3 个网络决策"),
        (change_a_host_action, f"种子 {SEEDS[7]}（开发池第 7 个）、进阶 0、模拟步序 3：对局记录第 8 行不同"),
        (drop_a_run, f"第二遍的 development-a00-g0001 里逐局的结果和这一组的 {GROUP} 局对不上"),
        (drop_both_records, f"种子 {SEEDS[7]}（开发池第 7 个）、进阶 0：第 1 遍没有对局记录"),
        (truncate_decisions, "决策细节读不出"),
    ],
)
def test_a_change_between_the_two_passes_is_reported_and_nothing_is_published(qualified, tmp_path, monkeypatch, capsys, change, reported):
    cold = qualify_module.run_cold

    def second_pass_changed(argv, number, signals):
        code = cold(argv, number, signals)
        if number == 2:
            change(tmp_path / "work")
        return code

    monkeypatch.setattr(qualify_module, "run_cold", second_pass_changed)
    for name, value in qualified.environment().items():
        monkeypatch.setenv(name, value)
    records = tmp_path / "records"

    code = qualify_module.main(["--host", str(qualified.host), *PROCESS, *qualified.qualification(records), "--work", str(tmp_path / "work")])

    assert code == 5
    assert reported in capsys.readouterr().err
    assert not records.exists()


def test_a_bit_flipped_in_a_published_record_is_a_broken_record(qualified, copied, tmp_path):
    records = tmp_path / "records"
    shutil.copytree(qualified.records, records)
    flip_record_score(records, digest=False)
    before = files(records)
    owe_first_evaluation(copied)

    done = evaluate(qualified, copied / "checkpoints" / FIRST, records=records)

    assert done.returncode == 5 and "停下找作者" in done.stderr and "校验摘要" in done.stderr
    # 不覆盖、不重做、不开评。
    assert files(records) == before and not results(copied, FIRST).exists()


def test_a_bit_flipped_in_a_record_with_its_digest_recomputed_fails_the_recheck(qualified, copied, tmp_path):
    records = tmp_path / "records"
    shutil.copytree(qualified.records, records)
    flip_record_score(records, digest=True)
    owe_first_evaluation(copied)

    done = evaluate(qualified, copied / "checkpoints" / FIRST, records=records)

    assert done.returncode == 5, done.stderr
    assert f"复评和通过记录里资格检查点上的第一组不同，第一处：种子 {SEEDS[0]}（开发池第 0 个）、进阶 10、第 2 个网络决策" in done.stderr
    assert not (results(copied, FIRST) / "groups").exists()


@pytest.mark.parametrize("part", ["replay", "first_group"])
def test_a_record_missing_runs_with_its_digest_recomputed_does_not_let_formal_training_through(qualified, tmp_path, part):
    records = tmp_path / "records"
    shutil.copytree(qualified.records, records)
    path = published(records)
    record = json.loads(path.read_bytes())
    if part == "replay":
        record["replay"]["runs"] = []
    else:
        record["first_group"].pop()
    record["digest"] = record_digest(record)
    path.write_text(json.dumps(record))
    before = files(records)

    done = train(qualified, tmp_path / "formal", 3 * INTERVAL, "--run-kind", "exploration", "--evaluation-interval-steps", "50000000", records=records)

    assert done.returncode == 5 and "缺项或者格式不对" in done.stderr
    assert files(records) == before and not any((tmp_path / "formal").iterdir())


def test_a_bit_flipped_in_the_scores_kept_by_the_last_evaluation_stops_the_next_one(qualified, copied):
    path = results(copied, FIRST) / "first-group" / "development-a00-g0000.pt"
    kept = torch.load(path)
    kept[run_id(DEVELOPMENT, 0, 1)]["scores"].view(torch.int32)[4, 0] ^= 1
    torch.save(kept, path)

    done = train(qualified, copied, 2 * INTERVAL)

    assert done.returncode == 5, done.stderr
    where = f"种子 {SEEDS[1]}（开发池第 1 个）、进阶 0、第 4 个网络决策"
    assert f"复评和上一个评测检查点 {FIRST} 存下的第一组不同，第一处：{where}" in done.stderr
    assert not (results(copied, SECOND) / "groups").exists()


@pytest.mark.parametrize("damage", ["surplus_score_row", "short_actions"])
def test_damaged_scores_kept_by_the_last_evaluation_stop_the_next_one(qualified, copied, damage):
    path = results(copied, FIRST) / "first-group" / "development-a00-g0000.pt"
    kept = torch.load(path)
    run = kept[run_id(DEVELOPMENT, 0, 1)]
    if damage == "surplus_score_row":
        run["scores"] = torch.cat([run["scores"], run["scores"][-1:]])
    else:
        run["actions"] = run["actions"][:-1]
    torch.save(kept, path)

    done = train(qualified, copied, 2 * INTERVAL)

    assert done.returncode == 5 and "存下的第一组分数读不出" in done.stderr, done.stderr
    assert not (results(copied, SECOND) / "groups").exists()


def test_a_last_evaluation_that_kept_more_runs_than_the_recheck_replays_stops_the_next_one(qualified, copied):
    # 上一个评测检查点存下的第一组比这次重评的多一局（像是存下时每组局数更大）：比不全，不开评。
    path = results(copied, FIRST) / "first-group" / "development-a00-g0000.pt"
    kept = torch.load(path)
    kept[run_id(DEVELOPMENT, 0, GROUP)] = kept[run_id(DEVELOPMENT, 0, 0)]
    torch.save(kept, path)

    done = train(qualified, copied, 2 * INTERVAL)

    assert done.returncode == 5, done.stderr
    assert f"复评：上一个评测检查点 {FIRST} 存下的第一组里有 1 局这次没有重评" in done.stderr
    assert not (results(copied, SECOND) / "groups").exists()


# ---- 换钥匙 ----


@pytest.mark.parametrize("change", ["main_assembly", "group_size", "step_limit"])
def test_a_record_of_another_key_does_not_let_an_evaluation_through(qualified, copied, tmp_path, change):
    owe_first_evaluation(copied)
    game, extra = None, ()
    if change == "main_assembly":
        game = fake_game(tmp_path, b"another main assembly")
    elif change == "group_size":
        extra = ("--hosts", str(HOSTS + 1), "--group-size", str(GROUP + 1))
    else:
        extra = ("--step-limit", "9")

    done = evaluate(qualified, copied / "checkpoints" / FIRST, *extra, game=game)

    assert done.returncode == 1 and "没有与当前钥匙对应的通过记录" in done.stderr
    assert not results(copied, FIRST).exists()


def test_another_gpu_driver_or_runtime_image_is_another_key(qualified, monkeypatch, tmp_path):
    monkeypatch.setenv("NEOWMIND_GAME_DIR", str(qualified.game))
    monkeypatch.delenv(IMAGE_VARIABLE, raising=False)
    monkeypatch.setattr(qualification, "INIT_ENVIRONMENT", tmp_path / "no-init-environ")
    arguments = Namespace(group_size=GROUP, entity_limit=8, candidate_limit=4, step_limit=10_000, device="cpu", no_fp16=True)
    network = read_checkpoint(qualified.checkpoint)["identity"]["structure"]["network_size"]
    environment = read_environment(False)
    # 这里算出的钥匙和主控算的一样：它的记录就是那一条。
    admit(qualified.records, qualified.checkpoint, current_key(arguments, environment, network))

    with pytest.raises(NoRecord, match="没有与当前钥匙对应的通过记录"):
        admit(qualified.records, qualified.checkpoint, current_key(arguments, {**environment, "gpu_driver": "999.99"}, network))
    monkeypatch.setenv(IMAGE_VARIABLE, "release-colab_another")
    with pytest.raises(NoRecord, match="没有与当前钥匙对应的通过记录"):
        admit(qualified.records, qualified.checkpoint, current_key(arguments, environment, network))
    # 经 SSH 起的进程自己没有这个变量，Colab 只设在 1 号进程里：照样读得到，换了镜像照样是另一把钥匙。
    monkeypatch.delenv(IMAGE_VARIABLE)
    init = tmp_path / "init-environ"
    init.write_bytes(b"HOME=/root\0COLAB_RELEASE_TAG=release-colab_another\0PATH=/usr/bin\0")
    monkeypatch.setattr(qualification, "INIT_ENVIRONMENT", init)
    with pytest.raises(NoRecord, match="没有与当前钥匙对应的通过记录"):
        admit(qualified.records, qualified.checkpoint, current_key(arguments, environment, network))
    assert current_key(arguments, environment, network)["image"] == "release-colab_another"
    init.write_bytes(b"HOME=/root\0")
    admit(qualified.records, qualified.checkpoint, current_key(arguments, environment, network))
    # 用显卡时读不出驱动的版本：凑不齐钥匙，不当作哪个驱动都行。
    with pytest.raises(NoRecord, match="读不出显卡驱动的版本"):
        current_key(Namespace(**{**vars(arguments), "device": "cuda"}), {**environment, "gpu_driver": None}, network)


def test_a_trial_with_a_new_key_still_has_to_match_the_last_evaluation_in_its_recheck(qualified, copied, short_run_records):
    # 单局步数上限改成 9：这把钥匙有自己的通过记录，准入放行；上一个评测检查点是按原来的钥匙评的，复评不同就停下。
    done = train(qualified, copied, 2 * INTERVAL, "--step-limit", "9", records=short_run_records)

    assert done.returncode == 5, done.stderr
    assert f"复评和上一个评测检查点 {FIRST} 存下的第一组不同" in done.stderr
    assert not (results(copied, SECOND) / "groups").exists()


def history(out: Path, name: str) -> list[Path]:
    """这份评测检查点的历史目录（重评时移过去的旧结果），按时刻排。"""
    return sorted(results(out, name).parent.glob(f"{Path(name).stem}@*"))


def admitted_by(directory: Path) -> set[str]:
    return {group[ADMITTED_BY] for group in groups(directory).values()}


def test_again_gets_a_reading_of_an_evaluated_checkpoint_under_a_new_key_and_keeps_the_old_one(qualified, copied, tmp_path, monkeypatch):
    old = published(qualified.records).name
    before = files(results(copied, FIRST))
    records = tmp_path / "records"
    shutil.copytree(qualified.records, records)
    # 只换 Colab 运行时镜像：在同一份资格检查点上按新钥匙做资格生成。
    monkeypatch.setenv(IMAGE_VARIABLE, "release-colab_another-image")
    assert qualified.qualify(records, tmp_path / "work").returncode == 0
    [new] = {path.name for path in records.glob("*/*.json")} - {old}

    # 不给 --again：已经评完了，什么都不起。
    done = evaluate(qualified, copied / "checkpoints" / FIRST, records=records)
    assert done.returncode == 0 and "--again" in done.stderr and files(results(copied, FIRST)) == before

    done = evaluate(qualified, copied / "checkpoints" / FIRST, "--again", records=records)

    assert done.returncode == 0, done.stderr
    directory = results(copied, FIRST)
    assert len(groups(directory)) == 2 * 500 // GROUP and admitted_by(directory) == {new}
    assert json.loads((directory / "summary.json").read_text())["complete"]
    # 复评先做在旁边，放行之后随新结果进了结果目录。
    assert json.loads((directory / "rechecks" / "recheck-0001" / "session-0001.json").read_text())["result"] == "completed"
    assert not directory.with_name(f"{directory.name}.again").exists()
    [kept] = history(copied, FIRST)
    assert files(kept) == before and admitted_by(kept) == {old}


@pytest.mark.parametrize("refusal", ["admission", "recheck"])
def test_again_not_let_through_leaves_the_old_results_as_they_were(qualified, copied, tmp_path, monkeypatch, refusal):
    records = tmp_path / "records"
    shutil.copytree(qualified.records, records)
    if refusal == "admission":
        monkeypatch.setenv(IMAGE_VARIABLE, "release-colab_not-qualified")
    else:
        flip_record_score(records, digest=True)
    before = files(results(copied, FIRST))

    done = evaluate(qualified, copied / "checkpoints" / FIRST, "--again", records=records)

    assert done.returncode == (1 if refusal == "admission" else 5), done.stderr
    assert files(results(copied, FIRST)) == before and not history(copied, FIRST)


def test_each_again_keeps_its_own_history(qualified, copied):
    first = evaluate(qualified, copied / "checkpoints" / FIRST, "--again")
    assert first.returncode == 0, first.stderr
    between = files(results(copied, FIRST))

    second = evaluate(qualified, copied / "checkpoints" / FIRST, "--again")

    assert second.returncode == 0, second.stderr
    older, newer = history(copied, FIRST)
    assert files(newer) == between and len(groups(older)) == len(groups(newer)) == len(groups(results(copied, FIRST))) == 2 * 500 // GROUP


def test_groups_admitted_under_another_key_are_not_continued_by_an_ordinary_evaluation(qualified, copied, short_run_records):
    (results(copied, FIRST) / "summary.json").unlink()
    (results(copied, FIRST) / "groups" / "development-a00-g0124.json").unlink()
    before = files(results(copied, FIRST))

    done = evaluate(qualified, copied / "checkpoints" / FIRST, "--step-limit", "9", records=short_run_records)

    assert done.returncode == 1 and "另一把钥匙下准入的" in done.stderr and "--again" in done.stderr
    assert files(results(copied, FIRST)) == before and not history(copied, FIRST)


@pytest.fixture(scope="module")
def five_per_group_records(qualified: Qualified, tmp_path_factory) -> Path:
    """另一个记录目录：上面那条通过记录，加上同一份资格检查点上每组 5 局（5 台宿主）那把钥匙的通过记录。"""
    directory = tmp_path_factory.mktemp("five-per-group")
    shutil.copytree(qualified.records, directory / "records")
    done = qualified.qualify(directory / "records", directory / "work", "--hosts", "5", "--group-size", "5")
    assert done.returncode == 0, done.stderr
    return directory / "records"


def test_a_point_stopped_half_way_under_another_group_size_points_both_ordinary_evaluations_to_again(qualified, copied, five_per_group_records, tmp_path):
    # 第一个评测点在每组 4 局下评到一半停下；每组 5 局那把钥匙有自己的通过记录。
    owe_first_evaluation(copied)
    checkpoint, directory = copied / "checkpoints" / FIRST, results(copied, FIRST)
    stop_when(command("evaluate", qualified, *qualified.qualification(), "--checkpoint", str(checkpoint)), qualified.environment(), lambda: len(groups(directory)) >= 2, tmp_path / "half.log")
    half = files(directory)
    five = ("--hosts", "5", "--group-size", "5")

    # 单独评测的普通补评和训练命令补的都拒绝，旧组不动，提示用 --again。
    for done in (evaluate(qualified, checkpoint, *five, records=five_per_group_records), train(qualified, copied, 2 * INTERVAL, *five, records=five_per_group_records)):
        assert done.returncode == 1 and "group_size 从 4 变成 5" in done.stderr and "evaluate --again" in done.stderr, done.stderr
        assert files(directory) == half and not history(copied, FIRST)
    # 照提示加 --again：每组 5 局评完这个点，评到一半的那份进历史目录。
    done = evaluate(qualified, checkpoint, *five, "--again", records=five_per_group_records)
    assert done.returncode == 0, done.stderr
    assert len(groups(directory)) == 2 * 500 // 5 and [files(kept) for kept in history(copied, FIRST)] == [half]


def test_again_stopped_half_way_under_one_key_is_finished_by_again_under_the_next_key(qualified, copied, short_run_records, tmp_path):
    checkpoint, directory = copied / "checkpoints" / FIRST, results(copied, FIRST)
    original = published(qualified.records).name
    [shorter] = {path.name for path in short_run_records.glob("*/*.json")} - {original}
    # 换到单局步数上限 9 的那把钥匙上重评：规范目录里已写出几组时发停下的命令，评测照常停下，没有完整的汇总。
    arguments = [*command("evaluate", qualified, *qualified.qualification(short_run_records), "--checkpoint", str(checkpoint)), "--again", "--step-limit", "9"]
    stop_when(arguments, qualified.environment(), lambda: bool(history(copied, FIRST)) and len(groups(directory)) >= 2, tmp_path / "again.log")
    assert json.loads(max(directory.glob("session-*.json")).read_text())["result"] == "stopped"
    assert not (directory / "summary.json").exists() and 2 <= len(groups(directory)) < 2 * 500 // GROUP
    half = files(directory)

    # 又换回原来的钥匙：同一把钥匙下的半截才能补评，这一半是另一把钥匙下的；--again 可以。
    refused = evaluate(qualified, checkpoint, records=short_run_records)
    assert refused.returncode == 1 and "--again" in refused.stderr and files(directory) == half
    done = evaluate(qualified, checkpoint, "--again", records=short_run_records)

    assert done.returncode == 0, done.stderr
    assert len(groups(directory)) == 2 * 500 // GROUP and admitted_by(directory) == {original}
    complete, halfway = history(copied, FIRST)
    assert len(groups(complete)) == 2 * 500 // GROUP and admitted_by(complete) == {original}
    assert files(halfway) == half and admitted_by(halfway) == {shorter}


@pytest.mark.parametrize("index", ["current", "without_pack_names"])
def test_packs_of_old_results_archived_before_again_are_found_from_the_history_and_kept(qualified, copied, short_run_records, tmp_path, index):
    archive = tmp_path / "archive"
    archive.mkdir()
    environment = {**qualified.environment(), ARCHIVE_VARIABLE: str(archive)}
    stem = Path(FIRST).stem
    old_records = files(results(copied, FIRST) / "records")
    # 评测正常停下之后归档：逐局文件打包到另一块盘，从训练目录清掉。
    archived = subprocess.run(
        [sys.executable, "-m", "neowmind.retention", "archive", "--out", str(copied)], cwd=REPO_ROOT, env=environment, timeout=600, capture_output=True, text=True
    )
    assert archived.returncode == 0, archived.stderr
    assert not (results(copied, FIRST) / "records").exists()
    destination = archive / "runs" / "qualification-test"
    packs = {relative: entry["tar"] for relative, entry in read_state(copied)["packed"].items() if relative.startswith(f"evaluations/{stem}/")}
    digests = {tar: hashlib.sha256((destination / tar).read_bytes()).hexdigest() for tar in packs.values()}
    if index == "without_pack_names":
        # 升级前写下的归档索引没有 pack_names：新包照样不能占用旧包的名字。
        state = read_state(copied)
        del state["pack_names"]
        write_state(copied, state)

    arguments = command("evaluate", qualified, *qualified.qualification(short_run_records), "--checkpoint", str(copied / "checkpoints" / FIRST))
    done = subprocess.run([*arguments, "--again", "--step-limit", "9"], cwd=REPO_ROOT, env=environment, timeout=600, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    [kept] = history(copied, FIRST)
    state = read_state(copied)
    # 归档索引在历史目录的名下记着旧结果原来的包。
    for relative, tar in packs.items():
        assert state["packed"][f"evaluations/{kept.name}/{relative.split('/', 2)[2]}"]["tar"] == tar
    with tarfile.open(destination / packs[f"evaluations/{stem}/records"]) as pack:
        assert {member.name.removeprefix("records/"): pack.extractfile(member).read() for member in pack.getmembers()} == old_records
    # 新结果另打了包，旧的包原样还在。
    renewed = state["packed"][f"evaluations/{stem}/records"]["tar"]
    assert renewed not in digests and (destination / renewed).is_file() and not (results(copied, FIRST) / "records").exists()
    assert {tar: hashlib.sha256((destination / tar).read_bytes()).hexdigest() for tar in digests} == digests


RUN = Path("runs/qualification-test")  # admitted 那一遍在存档里的目录
STEM = Path(FIRST).stem


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packs(state: dict, directory: str) -> dict[str, list[str]]:
    """归档索引里 directory 下各目录记着的包（这份内容分几次打的全部包），键是目录在 directory 下的相对路径。"""
    prefix = f"{directory}/"
    return {relative[len(prefix) :]: entry["tars"] for relative, entry in state["packed"].items() if relative.startswith(prefix)}


def stop_when(arguments: list[str], environment: dict, ready, logs: Path, cwd: Path = REPO_ROOT) -> None:
    """起一条命令，ready() 成立时发停下的命令，等它照常停下（退出码 0）。"""
    with open(logs, "w") as log:
        process = subprocess.Popen(arguments, cwd=cwd, env=environment, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 600
            while not ready():
                assert process.poll() is None and time.monotonic() < deadline, logs.read_text()[-500:]
                time.sleep(0.05)
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=300) == 0, logs.read_text()[-500:]
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def point(directory: Path) -> report.Point | None:
    """成绩报告从一遍的训练目录或存档里读的第一个评测点。"""
    entry = read_state(directory)["checkpoints"][FIRST]
    return report._read_point(directory, entry["run_kind"], entry)


def test_each_history_indexes_only_the_packs_of_its_own_results(qualified, copied, tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    environment = {**qualified.environment(), ARCHIVE_VARIABLE: str(archive)}
    checkpoint, directory = copied / "checkpoints" / FIRST, results(copied, FIRST)
    canonical = f"evaluations/{STEM}"
    destination = archive / RUN
    evaluation = command("evaluate", qualified, *qualified.qualification(), "--checkpoint", str(checkpoint))
    # 第一份结果：评完、归档；欠下两组再补评（又一次复评 recheck-0002）、归档：同一份结果分两次打了包。
    assert archive_run(copied, Storage(archive=archive))["archived"]
    (directory / "summary.json").unlink()
    for name in ("development-a00-g0123", "development-a00-g0124"):
        (directory / "groups" / f"{name}.json").unlink()
    resumed = subprocess.run(evaluation, cwd=REPO_ROOT, env=environment, timeout=600, capture_output=True, text=True)
    assert resumed.returncode == 0, resumed.stderr
    first = packs(read_state(copied), canonical)
    assert "rechecks/recheck-0002/records" in first and len(first["records"]) == 2
    before = {tar: digest(destination / tar) for tars in first.values() for tar in tars}

    # 两次重评：第一份结果移进第一个历史目录，第二份（只有一次复评）移进第二个。
    done = subprocess.run([*evaluation, "--again"], cwd=REPO_ROOT, env=environment, timeout=600, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    second = packs(read_state(copied), canonical)
    assert "rechecks/recheck-0002/records" not in second and not {tar for tars in second.values() for tar in tars} & before.keys()
    done = subprocess.run([*evaluation, "--again"], cwd=REPO_ROOT, env=environment, timeout=600, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr

    older, newer = history(copied, FIRST)
    state = read_state(copied)
    # 每个历史目录名下正好是它那份结果打的包（分几次打的都在），不混进别的那份的；旧包原样还在。
    assert packs(state, f"evaluations/{older.name}") == first and packs(state, f"evaluations/{newer.name}") == second
    assert {tar: digest(destination / tar) for tar in before} == before
    assert all((destination / tar).is_file() for tars in second.values() for tar in tars)


@pytest.mark.parametrize("key", ["same", "another"])
def test_an_again_stopped_half_way_reads_the_same_from_the_external_disk_as_from_the_archive(qualified, copied, short_run_records, tmp_path, key):
    store, external = Storage(archive=tmp_path / "disk"), tmp_path / "external"
    store.archive.mkdir()
    assert archive_run(copied, store)["archived"]
    copy_to_external(store, str(external))
    directory = results(copied, FIRST)
    extra, records = ((), None) if key == "same" else (("--step-limit", "9"), short_run_records)
    arguments = [*command("evaluate", qualified, *qualified.qualification(records), "--checkpoint", str(copied / "checkpoints" / FIRST)), "--again", *extra]

    stop_when(arguments, qualified.environment(), lambda: bool(history(copied, FIRST)) and len(groups(directory)) >= 2, tmp_path / "again.log")
    assert archive_run(copied, store)["archived"]
    copy_to_external(store, str(external))

    # 外置硬盘上和存档里一样：只有新结果评完的组，这个点没评完；旧结果从历史目录取得到。
    primary, outside = point(store.archive / RUN), point(external / RUN)
    assert 0 < primary.groups_done < primary.groups and not primary.complete
    assert (outside.groups_done, outside.complete, outside.qualifications) == (primary.groups_done, False, primary.qualifications)
    [kept] = history(copied, FIRST)
    assert len(groups(external / RUN / "evaluations" / kept.name)) == 2 * 500 // GROUP


def test_packs_of_a_run_restored_from_the_archive_stay_findable_after_again(qualified, copied, tmp_path):
    # 训练目录从完整存档放回来（外置硬盘上的那一份），在它上面 归档 → 重评 → 归档。
    store, external = Storage(archive=tmp_path / "disk"), tmp_path / "external"
    store.archive.mkdir()
    assert archive_run(copied, store)["archived"]
    copy_to_external(store, str(external))
    restored, destination = external / RUN, store.archive / RUN
    assert archive_run(restored, store)["archived"]
    names = ("records", "states", "decisions")
    before = {name: digest(destination / read_state(destination)["packed"][f"evaluations/{STEM}/{name}"]["tar"]) for name in names}

    done = evaluate(qualified, restored / "checkpoints" / FIRST, "--again")
    assert done.returncode == 0, done.stderr
    assert archive_run(restored, store)["archived"]

    # 按存档自己的归档索引从历史目录找旧结果的包：都在，内容没变。
    [old] = history(restored, FIRST)
    state = read_state(destination)
    for name in names:
        referred = destination / state["packed"][f"evaluations/{old.name}/{name}"]["tar"]
        assert referred.is_file() and digest(referred) == before[name]
    # 随结果目录改名进了历史目录的那几个包不当作单个文件再拷一份：存档的历史目录下没有包，也不登记进 copied。
    assert not list((destination / "evaluations" / old.name).rglob("*.tar.zst"))
    assert not [relative for relative in state["copied"] if relative.endswith(".tar.zst")]


def test_a_run_restored_from_the_archive_and_archived_to_a_new_disk_has_every_indexed_pack_there(qualified, copied, tmp_path):
    # 训练目录从完整存档放回来（外置硬盘上的那一份），归档到一块新的空盘。
    store, external = Storage(archive=tmp_path / "disk"), tmp_path / "external"
    store.archive.mkdir()
    assert archive_run(copied, store)["archived"]
    copy_to_external(store, str(external))
    restored, fresh = external / RUN, Storage(archive=tmp_path / "new")
    fresh.archive.mkdir()
    assert archive_run(restored, fresh)["archived"]

    # 索引列着的包都在新盘上，内容和原来的一样；它们不当作单个文件登记。
    destination, state = fresh.archive / RUN, read_state(fresh.archive / RUN)
    tars = {tar for entry in state["packed"].values() for tar in entry["tars"]}
    assert tars and all(digest(destination / tar) == digest(store.archive / RUN / tar) for tar in tars)
    assert not tars & state["copied"].keys()


def test_a_run_restored_and_evaluated_again_is_not_archived_to_a_new_disk_and_the_missing_packs_are_named(qualified, copied, tmp_path):
    # 训练目录从完整存档放回来，重评，评测收场时归档到一块新的空盘：重评把放回来的包随结果目录改了名，新盘上没有、照原名
    # 也拷不过去。不报已归档，写明缺的包；评测本身照常收场。
    store, external, fresh = Storage(archive=tmp_path / "disk"), tmp_path / "external", tmp_path / "new"
    store.archive.mkdir()
    fresh.mkdir()
    assert archive_run(copied, store)["archived"]
    copy_to_external(store, str(external))
    restored = external / RUN
    arguments = [*command("evaluate", qualified, *qualified.qualification(), "--checkpoint", str(restored / "checkpoints" / FIRST)), "--again"]

    done = subprocess.run(arguments, cwd=REPO_ROOT, env={**qualified.environment(), ARCHIVE_VARIABLE: str(fresh)}, timeout=600, capture_output=True, text=True)

    assert done.returncode == 0, done.stderr
    missing = sorted(tar for entry in read_state(restored)["packed"].values() for tar in entry["tars"] if not (fresh / RUN / tar).is_file())
    assert "归档没做完" in done.stderr and history(restored, FIRST)
    assert missing and all(tar in done.stderr for tar in missing), done.stderr
    assert not (fresh / RUN / "archive.json").exists()


def test_an_archive_failing_while_copying_the_history_keeps_a_copy_of_every_archived_group(qualified, copied, tmp_path, monkeypatch):
    store = Storage(archive=tmp_path / "disk")
    store.archive.mkdir()
    assert archive_run(copied, store)["archived"]
    destination = store.archive / RUN
    archived = {path.name: path.read_bytes() for path in (destination / "evaluations" / STEM / "groups").glob("*.json")}
    done = evaluate(qualified, copied / "checkpoints" / FIRST, "--again")
    assert done.returncode == 0, done.stderr
    [kept] = history(copied, FIRST)
    # 下一次归档往另一块盘拷历史目录的第一个文件时出错。
    copy = retention._copy_file

    def fail_on_the_history(source, target, **options):
        if kept.name in target.as_posix():
            raise OSError("注入：往另一块盘拷历史目录时出错")
        return copy(source, target, **options)

    monkeypatch.setattr(retention, "_copy_file", fail_on_the_history)
    with pytest.raises(OSError, match="注入"):
        archive_run(copied, store)

    # 上一次归档的每一组在另一块盘上仍有一份读得出的：在原处，或者已在历史目录下。
    assert archived
    for name, content in archived.items():
        found = [path for path in (destination / "evaluations" / directory / "groups" / name for directory in (STEM, kept.name)) if path.is_file()]
        assert any(path.read_bytes() == content for path in found), name


def test_a_report_read_across_an_again_gives_no_mixed_reading(qualified, copied, short_run_records, monkeypatch):
    read = report.read_group
    switched = False

    def across_switch(directory, group):
        # 读完第一组之后真的重评一次（换钥匙）：结果目录换成新的一份。
        nonlocal switched
        found = read(directory, group)
        if found is not None and not switched:
            switched = True
            done = evaluate(qualified, copied / "checkpoints" / FIRST, "--again", "--step-limit", "9", records=short_run_records)
            assert done.returncode == 0, done.stderr
        return found

    monkeypatch.setattr(report, "read_group", across_switch)
    with pytest.raises(report.ReportError, match="换了一份"):
        point(copied)
    assert switched
    # 不再换的时候照常读：只有新的那一份。
    monkeypatch.setattr(report, "read_group", read)
    found = point(copied)
    assert found.complete and found.qualifications == admitted_by(results(copied, FIRST))


def final_points(qualified: Qualified, out: Path) -> list[str]:
    """把 out 改成最终那一遍走到 8 亿步：7 亿、7.5 亿、8 亿三个评测检查点（权重同第一个评测检查点），都按当前钥匙评完。
    开发池的组和存下的第一组照抄第一个评测点的；7.5 亿另读封存池，那几组照写（每局死亡），记着放行它的通过记录。"""
    record = published(qualified.records)
    keep_round(out, json.loads(record.read_bytes()))
    source = results(out, FIRST)
    settings = groups(source)["development-a10-g0000"]["settings"]
    names = []
    for sequence, steps in ((2, 700_000_000), (3, 750_000_000), (4, 800_000_000)):
        saved = read_checkpoint(out / "checkpoints" / FIRST)
        del saved["format"]
        saved["identity"]["structure"]["run_kind"] = RUN_FINAL
        saved["state"]["simulation_steps"] = steps
        name = f"checkpoint-{sequence:06d}-evaluation.pt"
        write_checkpoint(out / "checkpoints", name, saved)
        shutil.copytree(source, results(out, name))
        (results(out, name) / "summary.json").unlink()
        names.append(name)
    run = {"end_reason": "death", "total_floor": 6, "steps": 12} | dict.fromkeys(("entered_second_act", "entered_third_act", "reached_final_boss"), False)
    for ascension in (10, 0):
        for index in range(4_000 // GROUP):
            group = {"settings": settings, "runs": [run] * GROUP, "evaluation_steps": 12 * GROUP, "started_at": 0.0, "seconds": 0.0, ADMITTED_BY: record.name}
            (results(out, names[1]) / "groups" / f"sealed-a{ascension:02d}-g{index:04d}.json").write_text(json.dumps(group))
    return names


def formal_evaluation(checkout: Published, checkpoint: Path, *extra: str, records: Path | None = None, qualification_checkpoint: Path | None = None) -> list[str]:
    """评正式训练的评测检查点的命令：在已公开的检出里起，宿主是在它的 commit 上构建的（启动条件第 1 条）。"""
    return [
        sys.executable, "-m", "neowmind.evaluate", "--host", str(checkout.host), *PROCESS,
        "--qualification-records", str(records or checkout.records),
        "--qualification-checkpoint", str(qualification_checkpoint or checkout.checkpoint), "--checkpoint", str(checkpoint), *extra,
    ]  # fmt: skip


@pytest.mark.parametrize("change", ["host", "unpushed"])
def test_a_formal_evaluation_checkpoint_is_evaluated_only_with_a_host_built_clean_on_a_pushed_commit(qualified, copied, tmp_path, change):
    _, middle, _ = final_points(qualified, copied)
    directory = results(copied, middle)
    before = files(directory)
    checkout = publish_checkout(qualified, tmp_path / "published")
    if change == "host":
        # 宿主是在另一个 commit 上构建的：别人照评测记下的 commit 构建出来的宿主不是评这些局的那一个。
        (checkout.host.parent / "build-source.txt").write_text(f"commit {'0' * 40}\ndirty false\n", encoding="utf-8")
        reported = "宿主是在 commit"
    else:
        # 启动用的 commit 没推送：它不在成绩 release 的 tag 的历史里。宿主照它构建。
        (checkout.checkout / "note.txt").write_text("local\n")
        head = commit(checkout.checkout, push=False)
        (checkout.host.parent / "build-source.txt").write_text(f"commit {head}\ndirty false\n", encoding="utf-8")
        reported = "不在本机记下的 origin/main"

    done = run(formal_evaluation(checkout, copied / "checkpoints" / middle, "--again"), qualified, cwd=checkout.checkout)

    assert done.returncode == 1 and "启动条件第 1 条" in done.stderr and reported in done.stderr, done.stderr
    assert files(directory) == before and not history(copied, middle)


def test_a_formal_evaluation_let_through_by_another_round_is_refused_for_the_round_before_the_key(qualified, copied, tmp_path):
    seven, _, _ = final_points(qualified, copied)
    checkpoint, directory = copied / "checkpoints" / seven, results(copied, seven)
    (directory / "groups" / "development-a00-g0124.json").unlink()
    before = files(directory)
    # 已公开的检出：它的钥匙（commit 是检出的）和已评的组的不同。另一轮资格：另一份正常生成的资格检查点，这把钥匙在
    # 两轮都有通过记录。
    checkout = publish_checkout(qualified, tmp_path / "published")
    (tmp_path / "another-round").mkdir()
    other = build(tmp_path / "another-round")
    assert digest(other.checkpoint) != digest(qualified.checkpoint)
    wrong = rekey(other.records, tmp_path / "wrong-round", json.loads(published(checkout.records).read_bytes())["key"])

    # 另一轮的记录：先指出轮次不同（退出码 5），不是"别的钥匙已有组"，结果不动。
    done = run(formal_evaluation(checkout, checkpoint, records=wrong, qualification_checkpoint=other.checkpoint), qualified, cwd=checkout.checkout)
    assert done.returncode == 5 and "资格检查点" in done.stderr and "不同" in done.stderr and "--again" not in done.stderr, done.stderr
    assert files(directory) == before and not history(copied, seven)
    # 这一轮在这把钥匙下的记录：普通补评才因别的钥匙已有组拒绝，提示 --again。
    done = run(formal_evaluation(checkout, checkpoint), qualified, cwd=checkout.checkout)
    assert done.returncode == 1 and "另一把钥匙下准入的" in done.stderr and "--again" in done.stderr, done.stderr
    assert files(directory) == before and not history(copied, seven)


def test_a_recheck_does_not_skip_a_point_whose_again_stopped_before_its_first_group(qualified, copied, tmp_path):
    seven, middle, eight = final_points(qualified, copied)
    directory = results(copied, middle)
    checkout = publish_checkout(qualified, tmp_path / "published")

    def evaluate_formal(name: str, *extra: str) -> subprocess.CompletedProcess:
        return run(formal_evaluation(checkout, copied / "checkpoints" / name, *extra), qualified, cwd=checkout.checkout)

    # 7.5 亿重评：先评封存池，评了几组、开发池还没开始就照常停下。
    stop_when(
        formal_evaluation(checkout, copied / "checkpoints" / middle, "--again"),
        qualified.environment(),
        lambda: bool(history(copied, middle)) and len(list((directory / "groups").glob("sealed-*.json"))) >= 2,
        tmp_path / "again.log",
        cwd=checkout.checkout,
    )
    assert not list((directory / "groups").glob("development-*.json")) and not (directory / "first-group").exists()
    before = files(results(copied, eight))

    # 8 亿重评：最近的 7.5 亿存下的第一组还缺着，复评停下，不和 7 亿比；8 亿原来的结果不动。
    done = evaluate_formal(eight, "--again")

    assert done.returncode == 5 and "存下的第一组分数读不出" in done.stderr and seven not in done.stderr, done.stderr
    assert files(results(copied, eight)) == before and not history(copied, eight)

    # 7.5 亿接着评完之后，8 亿和它比。
    finished = evaluate_formal(middle)
    assert finished.returncode == 0, finished.stderr
    done = evaluate_formal(eight, "--again")
    assert done.returncode == 0 and f"复评和上一个评测检查点 {middle} 存下的第一组逐位相同" in done.stderr, done.stderr


# ---- 资格生成 ----


def test_a_record_already_published_for_the_key_is_not_overwritten(qualified, tmp_path):
    records = tmp_path / "records"
    shutil.copytree(qualified.records, records)
    before = files(records)

    done = qualified.qualify(records, tmp_path / "work")

    assert done.returncode == 5 and "不覆盖" in done.stderr
    assert files(records) == before and not (tmp_path / "work").exists()


def test_a_trial_evaluation_checkpoint_is_refused_as_the_qualification_checkpoint(qualified, admitted, tmp_path):
    trial = tmp_path / "trial.pt"
    shutil.copy(admitted[0] / "checkpoints" / FIRST, trial)
    records = tmp_path / "records"
    records.mkdir()
    work = tmp_path / "work"

    done = run(command("qualify", qualified, "--qualification-records", str(records), "--qualification-checkpoint", str(trial), "--work", str(work)), qualified)

    # 资格检查点只能是定数试跑写的评测检查点：开第一遍之前就拒绝，什么都不发布。
    assert done.returncode == 1 and "只收定数试跑" in done.stderr
    assert not (work / "pass-1").exists() and not any(records.iterdir())


def test_publishing_over_a_record_that_appeared_meanwhile_keeps_the_old_one(tmp_path):
    current = Round("checkpoint", "seeds", tmp_path)
    key = {"group_size": GROUP}
    current.record_path(key).write_bytes(b"published before")

    with pytest.raises(RecordExists):
        publish(current, key, {"digest": "new"})

    assert files(tmp_path) == {current.record_path(key).name: b"published before"}


def test_two_publications_of_one_key_at_once_leave_one_complete_record_that_does_not_change(tmp_path):
    current = Round("checkpoint", "seeds", tmp_path)
    key = {"group_size": GROUP}
    outcome = {}

    def slow() -> None:
        try:
            publish(current, key, {"digest": "slow"}, pause=1.0)
            outcome["slow"] = "published"
        except RecordExists:
            outcome["slow"] = "exists"

    thread = threading.Thread(target=slow)
    thread.start()
    # 慢的那一次临时文件写完、正停在发布之前，另一次发布同一把钥匙。
    deadline = time.monotonic() + 30
    while not any(path.read_bytes().endswith(b"\n") for path in tmp_path.glob("*.tmp")):
        assert time.monotonic() < deadline, "没等到临时文件写完"
        time.sleep(0.01)
    publish(current, key, {"digest": "fast"})
    first_seen = current.record_path(key).read_bytes()
    thread.join()

    assert outcome == {"slow": "exists"}
    assert json.loads(first_seen) == {"digest": "fast"}
    assert files(tmp_path) == {current.record_path(key).name: first_seen}


def test_a_published_record_follows_the_operators_umask(tmp_path):
    current = Round("checkpoint", "seeds", tmp_path)
    key = {"group_size": GROUP}
    previous = os.umask(0o077)
    try:
        path = publish(current, key, {"digest": "only mine"})
    finally:
        os.umask(previous)

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert files(tmp_path) == {path.name: path.read_bytes()} and json.loads(path.read_bytes()) == {"digest": "only mine"}


def test_a_game_that_replays_differently_in_a_new_process_fails_the_qualification(qualified, tmp_path):
    records = tmp_path / "records"

    done = qualified.qualify(records, tmp_path / "work", replay_differs=[run_id(DEVELOPMENT, 0, 250)])

    assert done.returncode == 5 and f"重走核对：种子 {SEEDS[250]}（开发池第 250 个）、进阶 0" in done.stderr
    assert not records.exists()


def test_a_host_crash_in_both_passes_fails_the_qualification(qualified, tmp_path):
    # 两遍里同一局都在第一个网络决策之后、下一帧之前宿主崩溃：步序还记着 0，宿主没写出对局记录，动作比不全。
    records = tmp_path / "records"

    done = qualified.qualify(records, tmp_path / "work", crash_runs=[CHANGED])

    assert done.returncode == 5 and f"种子 {SEEDS[7]}（开发池第 7 个）、进阶 0：第 1 遍宿主崩溃" in done.stderr, done.stderr
    assert not records.exists()


def test_a_qualification_started_elsewhere_with_relative_paths_uses_the_checkpoint_and_work_directory_given(qualified, tmp_path):
    shutil.copy(qualified.checkpoint, tmp_path / "qualifier.pt")
    relative = ["--qualification-records", "records", "--qualification-checkpoint", "qualifier.pt", "--work", "work"]

    done = subprocess.run(
        [sys.executable, "-m", "neowmind.qualify", "--host", str(qualified.host), *PROCESS, *relative],
        cwd=tmp_path,
        env={**qualified.environment(), "PYTHONPATH": str(REPO_ROOT)},
        timeout=600,
        capture_output=True,
        text=True,
    )

    assert done.returncode == 0, done.stderr
    record = json.loads(published(tmp_path / "records").read_bytes())
    assert record["qualification_checkpoint"] == {"name": "qualifier.pt", "sha256": hashlib.sha256((tmp_path / "qualifier.pt").read_bytes()).hexdigest()}
    assert all((tmp_path / "work" / f"pass-{number}" / "groups").is_dir() for number in (1, 2))
