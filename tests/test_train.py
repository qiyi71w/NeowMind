"""一条命令的训练：主控、采样端、学习端各是真的进程，宿主是假宿主（tests/fake_host.py），都在 CPU 上、一批 256 个网络决策。

假宿主只对进程、协议和计步这一层算证据；对着真宿主和显卡的验收不在这里。
"""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest
import torch

from fake_host import make_fake_host
from neowmind.checkpoint import list_checkpoints, read_checkpoint, write_checkpoint
from neowmind.evaluation import EXPLORATION_END
from neowmind.retention import ARCHIVE_VARIABLE, BACKUP_VARIABLE, LOCKSTEP_VARIABLE
from neowmind.qualification import keep_round
from neowmind.learner import learning_rate
from neowmind.step_account import read_ledger
from neowmind.training_seeds import training_ascension, training_seed
from qualified import FAKE_LIMITS

REPO_ROOT = Path(__file__).resolve().parents[1]
HOSTS = 4
BATCH = 256
# 假宿主一局 6 个网络决策、每个之后自己走 1 步：一局 12 个模拟步。
RUN = {"decisions": 6, "autos": 1}


@pytest.fixture
def fake_host(tmp_path: Path) -> Path:
    return make_fake_host(tmp_path)


def command(fake_host: Path, out: Path, target: int, *extra: str, stream: str = "test-stream") -> list[str]:
    return [
        sys.executable, "-m", "neowmind.train",
        "--host", str(fake_host), "--out", str(out), "--stream", stream, "--target-steps", str(target),
        "--hosts", str(HOSTS), "--device", "cpu", "--no-compile", "--no-fp16", "--batch-decisions", str(BATCH),
        # 目标写得很远、靠停下命令收场的测试也走得到评测点：每组局数要评得起。
        "--group-size", str(HOSTS),
        # 假宿主的帧只有 8 条实体记录的位置：常用档跟着取小。
        "--network", "128x4", "--common-length", "10", *FAKE_LIMITS,
        # 测试只写几 MB，放在多半不大的临时目录里：不要留存余量。
        "--min-free-gb", "0",
        *extra,
    ]  # fmt: skip


def environment(**behaviour: object) -> dict[str, str]:
    return {**os.environ, "NEOWMIND_FAKE_HOST": json.dumps({**RUN, **behaviour})}


def train(fake_host: Path, out: Path, target: int, *extra: str, **behaviour: object) -> tuple[int, dict, Path]:
    done = subprocess.run(command(fake_host, out, target, *extra), cwd=REPO_ROOT, env=environment(**behaviour), timeout=600)
    segment = out / "segment-0001"
    return done.returncode, json.loads((segment / "segment.json").read_text()), segment


def run(
    fake_host: Path,
    out: Path,
    target: int,
    *extra: str,
    stream: str = "test-stream",
    storage: dict | None = None,
    game: Path | None = None,
    **behaviour: object,
) -> subprocess.CompletedProcess:
    """跑一个训练段到它收场。out 里已经有检查点时是接着训。storage 是要设的存放位置（环境变量）；game 是游戏目录
    （正式训练要过准入，环境钥匙里有它的主程序集的哈希）。"""
    variables = {**environment(**behaviour), **(storage or {})}
    if game is not None:
        variables["NEOWMIND_GAME_DIR"] = str(game)
    return subprocess.run(command(fake_host, out, target, *extra, stream=stream), cwd=REPO_ROOT, env=variables, timeout=600, capture_output=True, text=True)


def storage(root: Path) -> dict[str, str]:
    """本机的几处地方换成测试的临时目录：另一块盘、备份目录、对拍记录的目录（里面先放一份）。"""
    lockstep = root / "lockstep"
    (lockstep / "trial-1").mkdir(parents=True)
    (lockstep / "trial-1" / "events.jsonl.gz").write_bytes(b"lockstep record")
    return {ARCHIVE_VARIABLE: str(root / "archive"), BACKUP_VARIABLE: str(root / "backup"), LOCKSTEP_VARIABLE: str(lockstep)}


def record(out: Path, segment: int = 1) -> dict:
    return json.loads((out / f"segment-{segment:04d}" / "segment.json").read_text())


def checkpoints(out: Path) -> list[tuple[int, str, Path]]:
    return list_checkpoints(out / "checkpoints")


def latest(out: Path) -> tuple[Path, dict]:
    path = checkpoints(out)[-1][2]
    return path, read_checkpoint(path)


def doctor(path: Path, change) -> None:
    """改写一份检查点里的几项，当作它是在别的配置下写的。"""
    saved = read_checkpoint(path)
    del saved["format"]
    change(saved)
    write_checkpoint(path.parent, path.name, saved)


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> Path:
    """从零训到 1,500 步正常停下的一遍。各测试拷一份去接着用。"""
    directory = tmp_path_factory.mktemp("trained")
    done = run(make_fake_host(directory), directory / "out", 1_500)
    assert done.returncode == 0, done.stderr
    return directory / "out"


@pytest.fixture
def stopped(trained: Path, tmp_path: Path) -> Path:
    out = tmp_path / "out"
    shutil.copytree(trained, out)
    return out


def ledgers(segment: Path) -> list:
    return [read_ledger(path) for path in sorted((segment / "ledgers").iterdir())]


def booked_after_kill(segment: Path) -> int:
    """训练段里各台宿主落了账的完成步。训练段被杀或中止的那一刻刚建好、还没写进内容的账本（空文件）没落过账。"""
    return sum(read_ledger(path).completed for path in (segment / "ledgers").iterdir() if path.stat().st_size)


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def kill_mid_training(fake_host: Path, out: Path, storage: dict | None = None) -> None:
    """起一个训练段，等它学完至少一批之后整个训练程序被杀（断电一类）：这个训练段没有收场的记录，也没写周期性检查点。"""
    before = set(out.glob("segment-*"))
    process = subprocess.Popen(command(fake_host, out, 10**9), cwd=REPO_ROOT, env={**environment(), **(storage or {})})
    try:
        deadline = time.monotonic() + 300
        while not any((path / "batches.jsonl").is_file() and (path / "batches.jsonl").stat().st_size for path in set(out.glob("segment-*")) - before):
            assert process.poll() is None and time.monotonic() < deadline, "没等到学完一批"
            time.sleep(0.05)
    finally:
        process.kill()
        process.wait()


def test_training_from_scratch_stops_with_exactly_the_target_and_leaves_its_records(tmp_path, fake_host):
    target = 3_001
    code, record, segment = train(fake_host, tmp_path / "out", target, "--learner-delay-seconds", "0.5")

    assert code == 0
    assert (record["result"], record["simulation_steps"], record["outstanding_quota"]) == ("target_reached", target, 0)
    # 每台宿主的计步账本合起来正好是目标：没有多走一步，也没有哪一步在途。
    books = ledgers(segment)
    assert sum(book.completed for book in books) == target
    assert not any(book.in_flight for book in books)
    # 正常到点收场：采样端等主控结束了全部宿主才关和它们的连接。停在一局当中等动作的宿主没读到断开，不留半截对局记录
    # （假宿主和真宿主一样，一局当中读到断开就写一份）。
    assert not (segment / "crashes").exists()

    # 学习端落在后面时采样端等过它；学完的都是满批，没攒满的那一批丢掉了，走过的步照算。
    assert record["batches_learned"] >= 2 and record["slot_waits"] >= 1 and record["slot_wait_share"] > 0
    unfilled = record["network_decisions"] - BATCH * record["batches_learned"]
    assert 0 <= unfilled < BATCH
    assert 0 <= record["discarded_decisions"] - unfilled <= HOSTS
    # 假宿主每两个模拟步有一个网络决策：自己走的步只计步，不成行。
    assert record["network_decisions"] <= (target + 1) // 2
    assert (segment / "weights.pt").is_file() and (segment / "averaged_weights.pt").is_file()

    batches = lines(segment / "batches.jsonl")
    assert [batch["batch"] for batch in batches] == list(range(record["batches_learned"]))
    assert all(earlier["simulation_steps"] < later["simulation_steps"] for earlier, later in zip(batches, batches[1:]))
    for batch in batches:
        assert batch["window_steps"] > 0 and batch["forwards"] > 0 and 0 < batch["requests_per_forward"] <= HOSTS
        assert 0 <= batch["host_wait_share"] <= 1 and 0 <= batch["slot_wait_share"] <= 1
        assert batch["learner"]["batch"] == batch["batch"] and batch["learner"]["learning_rate"] > 0
        # 对照组：不带整局偏好（偏移为零），没有整局回报那一步，也不多记候选做法的量。
        assert all(batch["learner"][key] is None for key in ("preference_length", "preference_flip_share", "pair_weight", "pair_direction_norm"))
        assert "pairs" not in batch
    assert "candidate" not in record

    summaries = lines(segment / "summaries.jsonl")
    assert len(summaries) == record["runs_finished"] > 0
    assert len({summary["seed_index"] for summary in summaries}) == len(summaries)
    for summary in summaries:
        index = summary["seed_index"]
        assert (summary["stream"], summary["segment"], summary["run_id"]) == ("test-stream", 1, index)
        assert "pair" not in summary
        assert summary["seed"] == training_seed("test-stream", index)
        assert summary["ascension"] == training_ascension(summary["seed"])
        assert (summary["steps"], summary["client_decisions"], summary["end_reason"]) == (12, 6, "death")
        assert (segment / "records" / f"run-{index:016x}.record").is_file()
        assert (segment / "states" / f"run-{index:016x}.states").is_file()
    low = sum(summary["steps"] for summary in summaries if summary["ascension"] == 0)
    assert record["low_ascension_step_share"] == pytest.approx(low / target, abs=12 * HOSTS / target)


def test_a_run_that_hits_the_step_limit_is_counted_and_training_goes_on(tmp_path, fake_host):
    code, record, segment = train(fake_host, tmp_path / "out", 1_500, "--step-limit", "9")

    assert code == 0 and record["simulation_steps"] == 1_500
    assert record["step_limit_runs"] == record["runs_finished"] > 0
    summaries = lines(segment / "summaries.jsonl")
    assert {summary["end_reason"] for summary in summaries} == {"step_limit"}
    # 一局 9 步：5 个网络决策，其余是宿主自己走的。
    assert {(summary["steps"], summary["client_decisions"]) for summary in summaries} == {(9, 5)}
    assert record["batches_learned"] >= 1


def test_killing_a_host_between_steps_costs_only_its_unfinished_run(tmp_path, fake_host):
    crash = {"slot": 1, "launch": 1, "step": 31, "phase": "completed"}
    code, record, segment = train(fake_host, tmp_path / "out", 2_000, crashes=[crash])

    assert code == 0 and (record["result"], record["simulation_steps"]) == ("target_reached", 2_000)
    assert (record["host_crashes"], record["runs_discarded_by_crash"], record["host_launches"]) == (1, 1, HOSTS + 1)
    assert record["host_exit_codes"] == {"1": [9]}
    books = {path.name: read_ledger(path) for path in (segment / "ledgers").iterdir()}
    # 崩溃的那一次启动完成的 31 步照算；那个位置重启之后接着走，合起来仍然正好是目标。
    assert books["slot-01-launch-0001.ledger"].completed == 31
    assert books["slot-01-launch-0002.ledger"].completed > 0
    assert sum(book.completed for book in books.values()) == 2_000
    # 崩溃的那一局没有结局，也就没有每局摘要：它是那次启动的第 3 局。
    crashed_run = books["slot-01-launch-0001.ledger"].run_id
    assert crashed_run not in {summary["seed_index"] for summary in lines(segment / "summaries.jsonl")}
    # 崩溃的那一次启动在那一局里留下半截对局记录（到退出为止的各行和一行故障，没有结局），和这次启动的日志同名、
    # 和账本 slot-01-launch-0001 按位置和启动次数配对；别的启动都没有。
    assert [path.name for path in (segment / "crashes").iterdir()] == ["host-01-0001.record"]
    assert (segment / "logs" / "host-01-0001.log").is_file()
    partial = (segment / "crashes" / "host-01-0001.record").read_text().splitlines()
    assert partial[0] == "neowmind-run-record 1" and partial[-1] == "failure 9 假宿主按配置退出"
    assert not any(line.startswith("outcome") for line in partial)


def test_killing_a_host_with_a_step_in_flight_ends_the_segment_without_a_training_state(tmp_path, fake_host):
    crash = {"slot": 2, "launch": 1, "step": 20, "phase": "in_flight"}
    code, record, segment = train(fake_host, tmp_path / "out", 2_000, crashes=[crash])

    assert code == 3
    assert record["result"] == "ambiguous_step" and "第 20 步" not in record["detail"] and "在途" in record["detail"]
    assert record["host_crashes"] == 1 and record["simulation_steps"] < 2_000
    assert read_ledger(segment / "ledgers" / "slot-02-launch-0001.ledger").in_flight
    assert not (segment / "weights.pt").exists() and not (segment / "averaged_weights.pt").exists()


def test_a_stop_signal_settles_every_step_and_lets_the_learner_finish(tmp_path, fake_host):
    out = tmp_path / "out"
    segment = out / "segment-0001"
    process = subprocess.Popen(command(fake_host, out, 10**9), cwd=REPO_ROOT, env=environment())
    try:
        deadline = time.monotonic() + 300
        while not (segment / "batches.jsonl").is_file() or not (segment / "batches.jsonl").read_text():
            assert process.poll() is None and time.monotonic() < deadline, "没等到第一批学完"
            time.sleep(0.2)
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=120) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()

    record = json.loads((segment / "segment.json").read_text())
    books = ledgers(segment)
    assert record["result"] == "stopped" and 0 < record["simulation_steps"] < 10**9
    # 停下时在途的动作都结清了：账本里完成的步一步不差地算进了累计模拟步。
    assert not any(book.in_flight for book in books)
    assert sum(book.completed for book in books) == record["simulation_steps"]
    assert record["batches_learned"] == len(lines(segment / "batches.jsonl")) >= 1
    assert (segment / "weights.pt").is_file()
    # 停下时写的检查点里是同一个数。
    path, saved = latest(out)
    assert record["last_checkpoint"] == path.name and saved["state"]["simulation_steps"] == record["simulation_steps"]
    assert 0 < record["stop_seconds"] < 60


# ---------------------------------------------------------------------------
# 检查点和接着训
# ---------------------------------------------------------------------------


def test_training_started_again_goes_on_from_the_checkpoint_of_the_stop(stopped, fake_host):
    first = record(stopped)
    path, saved = latest(stopped)
    state, identity = saved["state"], saved["identity"]
    assert first["last_checkpoint"] == path.name
    assert (state["simulation_steps"], state["training_seed_count"], state["stream"]) == (1_500, first["training_seed_count"], "test-stream")
    # 检查点带 4 组身份项。
    assert identity.keys() == {"content", "structure", "written", "provenance"}
    assert identity["content"].keys() == {"vocabulary_sha256", "content_columns_sha256"}
    assert identity["structure"] == {"network_size": "128x4", "method": "control", "run_kind": "trial"}
    written = identity["written"]
    assert written["commit"] == first["commit"] and written["environment"]["game_version"] == "fake"
    assert written["fixing_list"] == {
        "hosts": HOSTS, "gather_wait": 200e-6, "step_limit": 10_000, "common_length": 10, "group_size": HOSTS, "entity_limit": 8, "candidate_limit": 4
    }  # fmt: skip
    assert written["method_settings"]["batch_decisions"] == BATCH and written["method_settings"]["learning_rate"] == 3e-4
    provenance = identity["provenance"]
    assert (provenance["kind"], provenance["segment"], provenance["sequence"], provenance["forked_from"]) == ("resume", 1, 1, None)

    done = run(fake_host, stopped, 3_000)

    assert done.returncode == 0, done.stderr
    second = record(stopped, 2)
    assert second["started_from"]["checkpoint"] == path.name and not second["started_from"]["fork"]
    assert (second["result"], second["simulation_steps"], second["segment_steps"]) == ("target_reached", 3_000, 1_500)
    segment = stopped / "segment-0002"
    assert sum(book.completed for book in ledgers(segment)) == 1_500
    # 训练种子的计数接着发，不重发；每局摘要带训练段序号。
    summaries = lines(segment / "summaries.jsonl")
    assert min(summary["seed_index"] for summary in summaries) == first["training_seed_count"]
    assert {summary["segment"] for summary in summaries} == {2}
    # 学习率是累计模拟步的函数，累计模拟步接着数。
    batches = lines(segment / "batches.jsonl")
    assert batches[0]["simulation_steps"] > 1_500
    for batch in batches:
        assert batch["learner"]["learning_rate"] == pytest.approx(learning_rate(batch["simulation_steps"]))
    # 累计训练时间从检查点里的数接着算：两个训练段之间停着的时间不在里面。
    assert second["settings"]["sampler"]["start_training_seconds"] == state["training_seconds"]
    assert second["training_seconds"] == pytest.approx(state["training_seconds"] + second["seconds"])
    after = latest(stopped)[1]
    assert after["identity"]["provenance"]["sequence"] == 2
    assert state["training_seconds"] < after["state"]["training_seconds"] <= second["training_seconds"]
    assert not (stopped / "interruptions.jsonl").exists()


def test_a_fourth_resume_checkpoint_left_by_a_kill_is_pruned_when_training_starts_again(stopped, fake_host):
    source, saved = latest(stopped)
    del saved["format"]
    # 第 4 份改成正式的名字之后、删掉旧的之前被杀：目录里留着 4 份续训检查点。内容表的哈希改掉，这次握手之后就拒绝，
    # 什么都不写：留下的只是启动时清掉的结果。
    saved["identity"]["content"]["content_columns_sha256"] = "00" * 32
    for sequence in (1, 2, 3, 4):
        saved["identity"]["provenance"]["sequence"] = sequence
        write_checkpoint(source.parent, f"checkpoint-{sequence:06d}-resume.pt", saved)

    done = run(fake_host, stopped, 3_000)

    refused = record(stopped, 2)
    assert done.returncode == 1 and refused["result"] == "checkpoint_refused"
    assert [sequence for sequence, _, _ in checkpoints(stopped)] == [2, 3, 4]
    # 还没开打就被拒：累计训练时间还是检查点里的数。
    assert refused["training_seconds"] == saved["state"]["training_seconds"]


def test_a_host_killed_between_two_checkpoints_keeps_the_steps_it_had_completed(tmp_path, fake_host):
    out = tmp_path / "out"
    crash = {"slot": 1, "launch": 1, "step": 301, "phase": "completed"}
    # 每份都当里程碑留着，好看出崩溃落在哪两份之间。
    intervals = ("--checkpoint-interval-seconds", "0.01", "--milestone-interval-seconds", "0.001")
    done = run(fake_host, out, 2_500, *intervals, crashes=[crash])

    assert done.returncode == 0, done.stderr
    result = record(out)
    assert (result["host_crashes"], result["simulation_steps"]) == (1, 2_500)
    crashed = out / "segment-0001" / "ledgers" / "slot-01-launch-0001.ledger"
    assert read_ledger(crashed).completed == 301
    saved = [read_checkpoint(path) for _, _, path in checkpoints(out)]
    times = [checkpoint["identity"]["provenance"]["written_at"] for checkpoint in saved]
    assert times[0] < crashed.stat().st_mtime < times[-1]
    # 崩溃的那一次启动完成的 301 步在之后的检查点里：最后一份的累计模拟步正好是各账本的合计。
    assert saved[-1]["state"]["simulation_steps"] == sum(book.completed for book in ledgers(out / "segment-0001")) == 2_500


def test_after_a_step_that_could_not_be_settled_training_goes_back_to_the_last_checkpoint(tmp_path, fake_host):
    out = tmp_path / "out"
    crash = {"slot": 2, "launch": 1, "step": 500, "phase": "in_flight"}
    done = run(fake_host, out, 10**9, "--checkpoint-interval-seconds", "0.01", crashes=[crash])

    assert done.returncode == 3
    broken = record(out)
    path, saved = latest(out)
    state = saved["state"]
    # 作废的训练段没有写新的检查点：最新的一份是它中止之前写的。
    assert broken["result"] == "ambiguous_step" and broken["last_checkpoint"] == path.name
    assert saved["identity"]["provenance"]["sequence"] == broken["checkpoints_written"]
    assert state["simulation_steps"] < broken["simulation_steps"] and state["training_seed_count"] <= broken["training_seed_count"]

    done = run(fake_host, out, state["simulation_steps"] + 1_500)

    assert done.returncode == 0, done.stderr
    resumed = record(out, 2)
    start = resumed["settings"]["sampler"]
    # 累计模拟步、训练种子的计数、累计训练时间一起回到那份检查点里的数。
    assert resumed["started_from"]["checkpoint"] == path.name
    assert (start["start_steps"], start["start_seed_count"], start["start_training_seconds"]) == (
        state["simulation_steps"],
        state["training_seed_count"],
        state["training_seconds"],
    )
    assert resumed["simulation_steps"] == state["simulation_steps"] + 1_500
    summaries = lines(out / "segment-0002" / "summaries.jsonl")
    assert min(summary["seed_index"] for summary in summaries) == state["training_seed_count"]
    assert {summary["segment"] for summary in summaries} == {2}
    # 中断记在检查点之外。作废的步取收场记录和各台宿主账本里大的那个：中止时别的宿主可能已经落账、还没回报。
    (entry,) = lines(out / "interruptions.jsonl")
    assert (entry["segment"], entry["result"], entry["resumed_from"]) == (1, "ambiguous_step", path.name)
    booked = booked_after_kill(out / "segment-0001")
    assert entry["lost_simulation_steps"] == max(broken["simulation_steps"], booked) - state["simulation_steps"] and entry["lost_seconds"] >= 0


def test_a_checkpoint_cut_off_half_written_is_ignored_and_the_last_complete_one_is_used(stopped, fake_host):
    complete = latest(stopped)[0]
    slow = ("--checkpoint-interval-seconds", "0.01", "--checkpoint-write-pause-seconds", "600")
    process = subprocess.Popen(command(fake_host, stopped, 10**9, *slow), cwd=REPO_ROOT, env=environment())
    try:
        deadline = time.monotonic() + 300
        while not any(path.stat().st_size for path in (stopped / "checkpoints").glob("*.tmp")):
            assert process.poll() is None and time.monotonic() < deadline, "没等到写了一半的检查点"
            time.sleep(0.05)
    finally:
        # 整个训练程序在检查点写到一半时被杀。
        process.kill()
        process.wait()
    assert [path for _, _, path in checkpoints(stopped)] == [complete]

    done = run(fake_host, stopped, 3_000)

    assert done.returncode == 0, done.stderr
    resumed = record(stopped, 3)
    assert resumed["started_from"]["checkpoint"] == complete.name and resumed["settings"]["sampler"]["start_steps"] == 1_500
    assert resumed["simulation_steps"] == 3_000
    assert not list((stopped / "checkpoints").glob("*.tmp"))
    # 被杀的那个训练段没有收场的记录；中断记了一笔。
    assert record(stopped, 2)["result"] is None
    (entry,) = lines(stopped / "interruptions.jsonl")
    assert (entry["segment"], entry["result"], entry["resumed_from"]) == (2, None, complete.name)


def test_a_trial_forked_from_a_checkpoint_gets_a_new_stream_and_its_own_directory(stopped, tmp_path, fake_host):
    source, saved = latest(stopped)
    # 分出另一次试跑时可以换组别：来源记的是别的组。
    doctor(source, lambda checkpoint: checkpoint["identity"]["structure"].update(method="another"))
    before = {path.name: path.read_bytes() for _, _, path in checkpoints(stopped)}
    out = tmp_path / "fork"

    done = run(fake_host, out, 3_000, "--fork-from", str(source), stream="fork-stream")

    assert done.returncode == 0, done.stderr
    result = record(out)
    origin = {"stream": "test-stream", "run_kind": "trial", "sequence": 1, "kind": "resume", "simulation_steps": 1_500}
    assert result["forked_from"] == origin
    assert result["started_from"]["fork"] and result["started_from"]["checkpoint"] == source.name
    # 累计模拟步和累计训练时间接着用，训练种子的计数从 0 起、用新的流名。
    assert (result["simulation_steps"], result["segment_steps"]) == (3_000, 1_500)
    start = result["settings"]["sampler"]
    assert (start["start_seed_count"], start["start_training_seconds"]) == (0, saved["state"]["training_seconds"])
    summaries = lines(out / "segment-0001" / "summaries.jsonl")
    assert min(summary["seed_index"] for summary in summaries) == 0
    assert all(summary["seed"] == training_seed("fork-stream", summary["seed_index"]) for summary in summaries)
    # 它的检查点写在自己的目录里，记着从哪份分出来的；原来那条运行的检查点没动。
    path, forked = latest(out)
    assert path.name == "checkpoint-000001-resume.pt" and forked["state"]["stream"] == "fork-stream"
    assert forked["identity"]["provenance"]["forked_from"] == origin and forked["identity"]["structure"]["method"] == "control"
    assert {path.name: path.read_bytes() for _, _, path in checkpoints(stopped)} == before
    # 分出的运行不能在下一段变成正式训练：正式训练的每一遍都从零起。
    done = run(fake_host, out, 4_000, "--run-kind", "exploration", stream="fork-stream")
    assert done.returncode == 1 and "分出" in done.stderr and not (out / "segment-0002").exists()
    # 换一台运行时接着训（Colab 控制端放回训练目录再起同一条命令）：原样带着 --fork-from 拒绝，不起新训练段；不带才从
    # 自己的检查点接着训。
    again = run(fake_host, out, 4_000, "--fork-from", str(source), stream="fork-stream")
    assert again.returncode == 1 and "--fork-from" in again.stderr and not (out / "segment-0002").exists()
    plain = run(fake_host, out, 4_000, stream="fork-stream")
    assert plain.returncode == 0, plain.stderr
    assert record(out, 2)["simulation_steps"] == 4_000 and not record(out, 2)["started_from"]["fork"]


@pytest.mark.parametrize(
    "extra, stream, reason",
    [
        ((), "another-stream", "流名"),
        (("--network", "192x4"), "test-stream", "网络档位"),
    ],
)
def test_resuming_is_refused_when_the_configuration_differs_from_the_checkpoint(stopped, fake_host, extra, stream, reason):
    done = run(fake_host, stopped, 3_000, *extra, stream=stream)

    assert done.returncode == 1 and "拒绝启动" in done.stderr and reason in done.stderr
    assert not (stopped / "segment-0002").exists()


@pytest.mark.parametrize(
    "extra, reason",
    [
        (("--hosts", "3"), "fixing_list.hosts"),
        (("--batch-decisions", "128"), "method_settings.batch_decisions"),
        (("--group-size", "5"), "fixing_list.group_size"),
    ],
)
def test_formal_training_is_refused_when_the_configuration_differs_from_the_checkpoint(stopped, published, extra, reason):
    # 当作探索阶段的一遍写的检查点（开训时记下了那一轮资格）：正式训练里定数清单和取法各数要和它一样，是启动条件第 6 条。
    doctor(latest(stopped)[0], lambda checkpoint: checkpoint["identity"]["structure"].update(run_kind="exploration"))
    keep_round(stopped, json.loads(next(published.records.glob("*/*.json")).read_bytes()))

    done = published.train(stopped, 3_000, *extra, stream="test-stream")

    assert done.returncode == 1 and "第 6 条" in done.stderr and f"{reason} 从" in done.stderr, done.stderr
    assert not (stopped / "segment-0002").exists()


@pytest.mark.parametrize("written, current", [("trial", "exploration"), ("trial", "final"), ("exploration", "trial"), ("final", "exploration")])
def test_a_formal_run_only_goes_on_from_its_own_kind_of_checkpoint(stopped, fake_host, written, current):
    doctor(latest(stopped)[0], lambda checkpoint: checkpoint["identity"]["structure"].update(run_kind=written))

    done = run(fake_host, stopped, 3_000, "--run-kind", current)

    assert done.returncode == 1 and "运行类型" in done.stderr
    assert not (stopped / "segment-0002").exists()


def test_resuming_a_checkpoint_of_another_method_is_refused(stopped, fake_host):
    doctor(latest(stopped)[0], lambda checkpoint: checkpoint["identity"]["structure"].update(method="another"))

    done = run(fake_host, stopped, 3_000)

    assert done.returncode == 1 and "组别" in done.stderr
    assert not (stopped / "segment-0002").exists()


@pytest.mark.parametrize(
    "extra, stream, reason",
    [((), "test-stream", "流名"), (("--run-kind", "exploration"), "fork-stream", "探索阶段的每一遍都从零起"), (("--run-kind", "final"), "fork-stream", "最终那一遍只接探索阶段")],
)
def test_forking_is_refused_without_a_new_stream_or_in_formal_training(stopped, tmp_path, fake_host, extra, stream, reason):
    out = tmp_path / "fork"

    done = run(fake_host, out, 3_000, "--fork-from", str(latest(stopped)[0]), *extra, stream=stream)

    assert done.returncode == 1 and reason in done.stderr
    assert list(out.iterdir()) == []


def as_exploration_endpoint(checkpoint: dict) -> None:
    """当作探索阶段一遍终点（4.3 亿模拟步）的评测检查点。"""
    checkpoint["identity"]["structure"]["run_kind"] = "exploration"
    checkpoint["identity"]["provenance"]["kind"] = "evaluation"
    checkpoint["state"]["simulation_steps"] = EXPLORATION_END


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda checkpoint: checkpoint["state"].update(simulation_steps=400_000_000), "终点"),
        (lambda checkpoint: checkpoint["identity"]["provenance"].update(kind="resume"), "终点"),
        (lambda checkpoint: checkpoint["identity"]["structure"].update(method="alternative"), "组别"),
        (lambda checkpoint: checkpoint["identity"]["structure"].update(run_kind="final"), "探索阶段"),
    ],
    ids=["not-the-endpoint", "not-an-evaluation-checkpoint", "another-method", "not-an-exploration-run"],
)
def test_the_final_run_only_continues_the_endpoint_of_an_exploration_run_with_its_method(stopped, tmp_path, fake_host, change, reason):
    source = latest(stopped)[0]
    doctor(source, lambda checkpoint: (as_exploration_endpoint(checkpoint), change(checkpoint)))
    out = tmp_path / "final"

    done = run(fake_host, out, EXPLORATION_END + 1_000, "--fork-from", str(source), "--run-kind", "final", stream="final-stream")

    assert done.returncode == 1 and "拒绝启动" in done.stderr and reason in done.stderr, done.stderr
    assert list(out.iterdir()) == []


def test_the_final_run_continues_an_exploration_endpoint_and_goes_on_as_formal_training(tmp_path, published):
    explored = tmp_path / "explored"
    assert published.train(explored, 1_500).returncode == 0
    source, _ = latest(explored)
    doctor(source, as_exploration_endpoint)
    out = tmp_path / "final"

    done = published.train(out, EXPLORATION_END + 1_000, "--fork-from", str(source), stream="final-stream", run_kind="final")

    assert done.returncode == 0, done.stderr
    result = record(out)
    origin = {"stream": "formal-stream", "run_kind": "exploration", "sequence": 1, "kind": "evaluation", "simulation_steps": EXPLORATION_END}
    assert (result["formal"], result["run_kind"], result["forked_from"]) == (True, "final", origin)
    # 累计模拟步接着数，训练种子换新流名从 0 起。
    assert (result["simulation_steps"], result["segment_steps"], result["settings"]["sampler"]["start_seed_count"]) == (EXPLORATION_END + 1_000, 1_000, 0)
    # 有了自己的检查点之后，下一个训练段照正式训练接着训，不再带 --fork-from。
    again = published.train(out, EXPLORATION_END + 2_000, stream="final-stream", run_kind="final")
    assert again.returncode == 0, again.stderr
    assert record(out, 2)["simulation_steps"] == EXPLORATION_END + 2_000 and record(out, 2)["forked_from"] == origin


def test_a_trial_goes_on_with_changed_settings_and_records_what_changed(stopped, fake_host):
    done = run(fake_host, stopped, 2_500, "--hosts", "3", "--run-kind", "fixing")

    assert done.returncode == 0, done.stderr
    result = record(stopped, 2)
    assert (result["simulation_steps"], result["formal"], result["run_kind"]) == (2_500, False, "fixing")
    assert result["settings_changed"] == {"fixing_list.hosts": [HOSTS, 3]}


def test_formal_training_goes_on_when_nothing_in_the_configuration_changed(tmp_path, published):
    out = tmp_path / "out"
    # 正式训练的每个训练段都要满足启动条件：在"已公开的"检出里、带上它的通过记录和测试用的资格检查点跑。
    assert published.train(out, 1_500).returncode == 0

    done = published.train(out, 2_500)

    assert done.returncode == 0, done.stderr
    result = record(out, 2)
    assert (result["formal"], result["run_kind"], result["simulation_steps"], result["settings_changed"]) == (True, "exploration", 2_500, {})
    assert result["qualification"] == next(published.records.glob("*/*.json")).name


def test_formal_training_keeps_to_the_qualification_checkpoint_it_started_with(tmp_path, published):
    out = tmp_path / "out"
    assert published.train(out, 1_500).returncode == 0
    kept = json.loads((out / "qualification-round.json").read_text())
    assert kept["qualification_checkpoint_sha256"] == hashlib.sha256(published.checkpoint.read_bytes()).hexdigest()
    # 这一遍记下的是另一份资格检查点：这次的通过记录同样完好，也不放行。
    (out / "qualification-round.json").write_text(json.dumps({**kept, "qualification_checkpoint_sha256": "0" * 64}))

    done = published.train(out, 2_500)

    assert done.returncode == 5 and "换 commit 不换资格检查点" in done.stderr
    assert not (out / "segment-0002").exists()


def test_formal_training_that_lost_its_qualification_round_does_not_go_on(tmp_path, published, monkeypatch):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    out = tmp_path / "out"
    assert published.train(out, 1_500).returncode == 0
    # 像是从备份恢复时没放回这一份，新会话又换了镜像、新钥匙还没有通过记录：报的仍是丢了这份文件，不是没有通过记录。
    (out / "qualification-round.json").unlink()
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab_next")

    done = published.train(out, 2_500)

    assert done.returncode == 5 and "qualification-round.json" in done.stderr
    assert not (out / "segment-0002").exists() and not (out / "qualification-round.json").exists()


def test_formal_training_interrupted_before_its_first_checkpoint_does_not_go_on_without_its_qualification_round(tmp_path, published):
    out = tmp_path / "out"
    slow = ("--checkpoint-interval-seconds", "0.01", "--checkpoint-write-pause-seconds", "600")
    process = subprocess.Popen(published.command(out, 1_000_000, *slow), cwd=published.checkout, env=published.environment())
    try:
        deadline = time.monotonic() + 300
        while not (out / "checkpoints").is_dir() or not any(path.stat().st_size for path in (out / "checkpoints").glob("*.tmp")):
            assert process.poll() is None and time.monotonic() < deadline, "没等到写了一半的检查点"
            time.sleep(0.05)
    finally:
        process.kill()
        process.wait()
    assert (out / "segment-0001").is_dir() and not checkpoints(out)
    # 第一个训练段已经在、还没有检查点，那一轮资格的记录又没了：不能当成第一次记下。
    (out / "qualification-round.json").unlink()

    done = published.train(out, 2_500)

    assert done.returncode == 5 and "qualification-round.json" in done.stderr
    assert not (out / "segment-0002").exists() and not (out / "qualification-round.json").exists()


def test_a_fork_interrupted_before_its_first_checkpoint_starts_again_from_the_source(stopped, tmp_path, fake_host):
    source, saved = latest(stopped)
    out = tmp_path / "fork"
    fork = ("--fork-from", str(source))
    slow = ("--checkpoint-interval-seconds", "0.01", "--checkpoint-write-pause-seconds", "600")
    process = subprocess.Popen(command(fake_host, out, 10**9, *fork, *slow, stream="fork-stream"), cwd=REPO_ROOT, env=environment())
    try:
        deadline = time.monotonic() + 300
        while not (out / "checkpoints").is_dir() or not any(path.stat().st_size for path in (out / "checkpoints").glob("*.tmp")):
            assert process.poll() is None and time.monotonic() < deadline, "没等到写了一半的检查点"
            time.sleep(0.05)
    finally:
        process.kill()
        process.wait()
    assert not checkpoints(out)

    # 这时不带 --fork-from 会从零起：拒绝，让人带上原来的来源。
    plain = run(fake_host, out, 3_000, stream="fork-stream")
    assert plain.returncode == 1 and "--fork-from" in plain.stderr and not (out / "segment-0002").exists()

    done = run(fake_host, out, 3_000, *fork, stream="fork-stream")

    assert done.returncode == 0, done.stderr
    result = record(out, 2)
    assert result["started_from"]["fork"] and result["started_from"]["checkpoint"] == source.name
    assert (result["simulation_steps"], result["segment_steps"]) == (3_000, 1_500)
    assert result["settings"]["sampler"]["start_training_seconds"] == saved["state"]["training_seconds"]
    assert min(summary["seed_index"] for summary in lines(out / "segment-0002" / "summaries.jsonl")) == 0
    (entry,) = lines(out / "interruptions.jsonl")
    assert (entry["segment"], entry["result"], entry["resumed_from"]) == (1, None, source.name)
    # 有了自己的检查点之后，接着训不再带 --fork-from。
    again = run(fake_host, out, 4_000, *fork, stream="fork-stream")
    assert again.returncode == 1 and "--fork-from" in again.stderr and not (out / "segment-0003").exists()


def test_an_interruption_is_recorded_once_when_the_start_after_it_is_killed_before_recording_it(stopped, fake_host):
    complete = latest(stopped)[0]
    kill_mid_training(fake_host, stopped)
    booked = booked_after_kill(stopped / "segment-0002")
    # 接着训的那次启动建好了第 3 段的目录，还没记下第 2 段的中断就又被杀。
    for name in ("ledgers", "records", "states", "logs"):
        (stopped / "segment-0003" / name).mkdir(parents=True)
    assert not (stopped / "interruptions.jsonl").exists()

    done = run(fake_host, stopped, 3_000)

    assert done.returncode == 0, done.stderr
    second = [entry for entry in lines(stopped / "interruptions.jsonl") if entry["segment"] == 2]
    assert len(second) == 1
    assert (second[0]["resumed_from"], second[0]["lost_simulation_steps"]) == (complete.name, booked)
    assert record(stopped, 4)["started_from"]["checkpoint"] == complete.name


def test_lost_steps_count_steps_a_host_had_booked_but_not_reported_when_the_segment_ended(tmp_path, fake_host):
    out = tmp_path / "out"
    # 位置 0 记下一步完成之后停住、不回报；随后位置 2 留下没法认定的在途动作，训练段当场中止。
    stall = {"slot": 0, "launch": 1, "step": 40, "phase": "stall"}
    crash = {"slot": 2, "launch": 1, "step": 400, "phase": "in_flight"}
    assert run(fake_host, out, 10**9, crashes=[stall, crash]).returncode == 3
    broken = record(out)
    booked = booked_after_kill(out / "segment-0001")
    assert booked > broken["simulation_steps"] and not checkpoints(out)

    done = run(fake_host, out, 600)

    assert done.returncode == 0, done.stderr
    (entry,) = lines(out / "interruptions.jsonl")
    assert (entry["segment"], entry["result"], entry["lost_simulation_steps"]) == (1, "ambiguous_step", booked)


def test_lost_steps_are_not_under_counted_when_the_record_of_the_killed_segment_is_cut_off(stopped, fake_host):
    kill_mid_training(fake_host, stopped)
    segment = stopped / "segment-0002"
    booked = booked_after_kill(segment)
    # 训练段的记录写到一半被杀：只剩半份 JSON。
    text = (segment / "segment.json").read_text()
    (segment / "segment.json").write_text(text[: len(text) // 2])

    done = run(fake_host, stopped, 3_000)

    assert done.returncode == 0, done.stderr
    (entry,) = lines(stopped / "interruptions.jsonl")
    # 第 2 段从 1,500 步的检查点起，它的账本里完成的步全部作废。
    assert (entry["segment"], entry["lost_simulation_steps"]) == (2, booked)


def test_a_fork_killed_after_making_its_first_segment_directory_starts_again_from_its_source(stopped, tmp_path, fake_host):
    source = latest(stopped)[0]
    out = tmp_path / "fork"
    # 分出的运行建好第一个训练段的目录、还没写下记录就被杀。
    for name in ("ledgers", "records", "states", "logs"):
        (out / "segment-0001" / name).mkdir(parents=True)

    done = run(fake_host, out, 3_000, "--fork-from", str(source), stream="fork-stream")

    assert done.returncode == 0, done.stderr
    result = record(out, 2)
    assert result["started_from"]["fork"] and result["started_from"]["checkpoint"] == source.name
    assert (result["simulation_steps"], result["segment_steps"]) == (3_000, 1_500)


def test_a_fork_interrupted_before_its_first_checkpoint_does_not_start_again_from_another_source(stopped, tmp_path, fake_host):
    source = latest(stopped)[0]
    out = tmp_path / "fork"
    # 上一次从另一份检查点分出，没写下第一份检查点就被杀：这条运行记下的来历是那一份。
    (out / "segment-0001").mkdir(parents=True)
    other = {"checkpoint": "checkpoint-000007-evaluation.pt", "fork": True, "stream": "other-stream", "sequence": 7, "kind": "evaluation", "simulation_steps": 1_200}
    (out / "segment-0001" / "segment.json").write_text(json.dumps({"stream": "fork-stream", "started_from": other}))

    done = run(fake_host, out, 3_000, "--fork-from", str(source), stream="fork-stream")

    assert done.returncode == 1 and "原来的那一份" in done.stderr
    assert not (out / "segment-0002").exists() and not checkpoints(out)


def test_a_finished_segment_is_archived_and_backed_up_and_leaves_only_what_resuming_needs(tmp_path, fake_host):
    out = tmp_path / "out"
    places = storage(tmp_path)
    # 每一份都是里程碑检查点：好看出除最新的一份以外的里程碑从训练目录清掉、留在存档里。
    intervals = ("--checkpoint-interval-seconds", "0.01", "--milestone-interval-seconds", "0.001")

    done = run(fake_host, out, 2_000, *intervals, storage=places)

    assert done.returncode == 0, done.stderr
    result = record(out)
    archived = tmp_path / "archive" / "runs" / "test-stream"
    # 另一块盘上是完整存档：一局一个文件的目录各打成一个包，包里一局不少。
    for name in ("segment.json", "summaries.jsonl", "batches.jsonl", "weights.pt", "averaged_weights.pt", "curve.json", "states.tar.zst", "ledgers.tar.zst", "logs.tar.zst"):
        assert (archived / "segment-0001" / name).is_file(), name
    with tarfile.open(archived / "segment-0001" / "records.tar.zst") as pack:
        records = pack.getnames()
    assert len(records) == result["runs_finished"] and all(name.startswith("records/run-") for name in records)
    latest_name = checkpoints(out)[-1][2].name
    archived_checkpoints = list_checkpoints(archived / "checkpoints")
    assert [sequence for sequence, _, _ in archived_checkpoints] == list(range(1, archived_checkpoints[-1][0] + 1))
    assert archived_checkpoints[-1][2].name == latest_name
    # 训练目录里只留续训要用的：最新的一份检查点，训练段只剩记录和曲线的计数。
    assert [path.name for _, _, path in checkpoints(out)] == [latest_name]
    assert sorted(path.name for path in (out / "segment-0001").iterdir()) == ["curve.json", "segment.json"]
    # Google Drive 那一份只有小而补不回来的：说明、曲线数字、训练段的记录、每局摘要、每批的统计、末尾的检查点。
    backup = tmp_path / "backup" / "runs" / "test-stream"
    segment_files = ["segment-0001/batches.jsonl", "segment-0001/curve.json", "segment-0001/segment.json", "segment-0001/summaries.jsonl"]
    assert sorted(path.relative_to(backup).as_posix() for path in backup.rglob("*") if path.is_file()) == [
        f"checkpoints/{latest_name}",
        "curves.jsonl",
        "run.json",
        *segment_files,
    ]
    # 对拍记录的目录训练程序不读：它的备份只由留存的命令做。
    assert not (tmp_path / "backup" / "lockstep").exists()
    # 各遍的说明：宿主读的语言、玩家档案、宿主构建都在，路径不带本机的目录。
    text = (out / "run.json").read_text()
    assert str(tmp_path) not in text
    (first,) = json.loads(text)["segments"]
    assert (first["host"]["language"], first["host"]["profile_name"], first["result"]) == ("zhs", "fake-profile", "target_reached")
    assert (out / first["host_build"]["directory"] / "fake-host").is_file()

    done = run(fake_host, out, 3_000, *intervals, storage=places)

    assert done.returncode == 0, done.stderr
    assert (archived / "segment-0002" / "records.tar.zst").is_file()
    # 末尾的那一份换成了新的：Google Drive 上不留上一份（它不是每 24 小时的那种）。
    assert [path.name for path in (backup / "checkpoints").iterdir()] == [checkpoints(out)[-1][2].name] != [latest_name]


def test_a_killed_segment_is_archived_once_the_next_start_has_recorded_its_interruption(stopped, tmp_path, fake_host):
    places = storage(tmp_path)
    kill_mid_training(fake_host, stopped, storage=places)
    played = lines(stopped / "segment-0002" / "summaries.jsonl")
    # 被杀的训练段没有收场，也就没有归档；它开头归档了之前正常停下的第 1 段。
    archived = tmp_path / "archive" / "runs" / "test-stream"
    assert played and (archived / "segment-0001" / "records.tar.zst").is_file() and not (archived / "segment-0002").exists()

    done = run(fake_host, stopped, 3_000, storage=places)

    assert done.returncode == 0, done.stderr
    (entry,) = lines(stopped / "interruptions.jsonl")
    assert (entry["segment"], entry["resumed_simulation_steps"]) == (2, 1_500)
    for segment in ("segment-0001", "segment-0002", "segment-0003"):
        assert (archived / segment / "records.tar.zst").is_file(), segment
        assert sorted(path.name for path in (stopped / segment).iterdir()) == ["curve.json", "segment.json"]
    # 被杀的那一段在 1,500 步的检查点之后打完的局随它作废，不进曲线数字。
    curve = json.loads((stopped / "segment-0002" / "curve.json").read_text())
    assert (curve["runs_voided"], curve["windows"]) == (len(played), {})
    (whole,) = [row for row in lines(stopped / "curves.jsonl") if row["scope"] == "run"]
    assert whole["all"]["runs"] == record(stopped, 1)["runs_finished"] + record(stopped, 3)["runs_finished"]


def test_a_killed_segment_keeps_its_settings_in_the_run_description(stopped, fake_host):
    kill_mid_training(fake_host, stopped)

    description = json.loads((stopped / "run.json").read_text())
    killed = description["segments"][-1]
    assert (killed["segment"], killed["result"]) == (2, None)
    assert killed["settings"]["sampler"]["stream"] == "test-stream" and killed["settings"]["learner"]
    assert description["method"] is not None


def test_starting_is_refused_when_the_training_disk_is_below_the_reserve(tmp_path, fake_host):
    out = tmp_path / "out"

    done = run(fake_host, out, 1_000, "--min-free-gb", "1e9")

    assert done.returncode == 1 and "留存余量" in done.stderr
    assert list(out.iterdir()) == []


# ---------------------------------------------------------------------------
# 候选做法：首选、备选和配合试跑的三样
# ---------------------------------------------------------------------------

PREFERRED = ("--method", "preferred", "--perturbation", "0.5", "--pair-weight", "0.002")


def test_a_preferred_run_plays_mirror_pairs_takes_the_pair_step_voids_a_crashed_pair_and_goes_on_from_its_checkpoint(tmp_path, fake_host):
    out = tmp_path / "out"
    continuation = ("--pair-weight-target-ratio", "0.3", "--pair-weight-rescale-at", "3000")
    crash = {"slot": 1, "launch": 1, "step": 31, "phase": "completed"}

    done = run(fake_host, out, 5_000, *PREFERRED, *continuation, floors_follow_action=True, crashes=[crash])

    assert done.returncode == 0, done.stderr
    result = record(out)
    assert (result["result"], result["simulation_steps"], result["runs_discarded_by_crash"]) == ("target_reached", 5_000, 1)
    candidate = result["candidate"]
    assert candidate["pairs_voided"] == 1 and candidate["pairs_finished"] > candidate["pairs_tied"] >= 0
    # 一遍的第一批学完之前开出第一局的镜像对不带整局偏好。
    assert candidate["pairs_without_preference"] >= 1 and candidate["preference_scale"] > 0
    summaries = lines(out / "segment-0001" / "summaries.jsonl")
    by_seed: dict[int, list[dict]] = {}
    for summary in summaries:
        by_seed.setdefault(summary["seed_index"], []).append(summary)
    # 每个训练种子打一个镜像对：两局同一个种子、进阶，局编号是 2 × 计数和 2 × 计数 + 1。
    for index, runs in by_seed.items():
        assert len(runs) <= 2 and {summary["run_id"] // 2 for summary in runs} == {index}
        assert {(summary["seed"], summary["ascension"], summary["pair"]) for summary in runs} == {
            (training_seed("test-stream", index), training_ascension(training_seed("test-stream", index)), 2 * index)
        }
    assert max(by_seed) < result["training_seed_count"] <= max(by_seed) + 1 + HOSTS
    assert {summary["perturbation"] for summary in summaries} == {0.0, 0.5}
    # 有镜像对落进来的批走了整局回报那一步；到了 3,000 步之后的那一批把权重缩放一次，之后不动。
    reports = [batch["learner"] for batch in lines(out / "segment-0001" / "batches.jsonl")]
    stepped = [report for report in reports if report["pair_direction_norm"] is not None]
    assert stepped and all(report["preference_length"] > 0 and report["pair_step_ratio"] > 0 for report in stepped)
    weights = [report["pair_weight"] for report in reports]
    assert weights[0] == 0.002 and len(set(weights)) == 2 and weights[-1] != 0.002
    # 训练段汇总的镜像对数只算交给学习端的批里的：停下时丢掉的那一批里落下的对不算。
    batches = lines(out / "segment-0001" / "batches.jsonl")
    assert (candidate["pairs_finished"], candidate["pairs_tied"]) == (
        sum(batch["pairs"] for batch in batches),
        sum(batch["tied_pairs"] for batch in batches),
    )

    path, saved = latest(out)
    state = saved["state"]
    assert state["preference_generator"].dtype == torch.uint8 and state["preference_scale"] > 0
    assert state["pair_weight"]["scaled"] and state["pair_weight"]["value"] == weights[-1]
    assert saved["identity"]["structure"]["method"] == "preferred"
    assert saved["identity"]["written"]["method_settings"]["perturbation"] == 0.5

    # 接着训：全部宿主重新成对开局，训练种子从检查点里的计数起。
    done = run(fake_host, out, 6_000, *PREFERRED, *continuation, floors_follow_action=True)
    assert done.returncode == 0, done.stderr
    later = lines(out / "segment-0002" / "summaries.jsonl")
    assert min(summary["seed_index"] for summary in later) == state["training_seed_count"]
    assert all(summary["run_id"] // 2 == summary["seed_index"] for summary in later)
    # 接着训的第一批就有检查点里的 r：开出来的镜像对都带偏好。
    assert record(out, 2)["candidate"]["pairs_without_preference"] == 0
    assert latest(out)[1]["state"]["pair_weight"]["value"] == weights[-1]


def test_the_alternative_gives_every_run_its_own_seed_and_no_pair_step(tmp_path, fake_host):
    out = tmp_path / "out"

    done = run(fake_host, out, 4_000, "--method", "alternative", "--perturbation", "0.5")

    assert done.returncode == 0, done.stderr
    summaries = lines(out / "segment-0001" / "summaries.jsonl")
    assert all(summary["run_id"] == summary["seed_index"] and summary["pair"] is None for summary in summaries)
    assert len({summary["seed_index"] for summary in summaries}) == len(summaries)
    assert {summary["perturbation"] for summary in summaries} == {0.0, 0.5}
    reports = [batch["learner"] for batch in lines(out / "segment-0001" / "batches.jsonl")]
    assert all(report["pair_weight"] is None and report["pair_direction_norm"] is None for report in reports)
    assert any(report["preference_flip_share"] is not None for report in reports)
    assert record(out)["candidate"]["pairs_finished"] == 0
    assert latest(out)[1]["state"]["pair_weight"] is None


@pytest.mark.parametrize("extra", [("--pair-weight", "0.002"), ("--perturbation", "-1"), ("--probe-seeds", "3")])
def test_inconsistent_candidate_settings_are_refused_before_anything_starts(tmp_path, fake_host, extra):
    out = tmp_path / "out"

    done = run(fake_host, out, 1_000, "--method", "alternative", "--perturbation", "0.5", *extra)

    assert done.returncode == 2 and not out.exists()


def test_the_signal_check_plays_preferred_pairs_on_frozen_weights_and_keeps_each_pair(stopped, tmp_path, fake_host):
    source, saved = latest(stopped)
    out = tmp_path / "signal"
    probe = ("--fork-from", str(source), "--method", "preferred", "--perturbation", "0.5", "--probe", "signal_check", "--probe-seeds", "6")

    done = run(fake_host, out, 1_500 + 10_000, *probe, stream="signal-stream", floors_follow_action=True)

    assert done.returncode == 0, done.stderr
    result = record(out)
    assert (result["result"], result["candidate"]["pairs_finished"], result["checkpoints_written"]) == ("probe_finished", 6, 0)
    assert checkpoints(out) == [] and not (out / "segment-0001" / "weights.pt").exists()
    pairs = torch.load(out / "segment-0001" / "signal_check.pt", weights_only=True)
    # 6 个训练种子各一对，按对存下方向、符号和策略那一部分对战斗外那组权重的梯度；r 用冻结的那份检查点里的。
    assert pairs["seed_indexes"].tolist() == list(range(6)) and pairs["keys"].tolist() == [2 * index for index in range(6)]
    assert pairs["directions"].shape == pairs["gradients"].shape == (6, 128)
    assert torch.allclose(pairs["directions"].norm(dim=1), torch.ones(6))
    assert set(pairs["outcomes"].tolist()) <= {-1, 0, 1} and torch.isfinite(pairs["gradients"]).all()
    assert pairs["preference_scale"] == saved["state"]["preference_scale"]
    assert pairs["ratio_deviation_max"] < 1e-4


def test_the_pre_check_reports_floors_with_and_without_preference_and_the_tied_share(stopped, tmp_path, fake_host):
    source, _ = latest(stopped)
    out = tmp_path / "pre-check"
    probe = ("--fork-from", str(source), "--method", "preferred", "--probe", "pre_check", "--probe-perturbations", "0.25", "1.0", "--probe-seeds", "3")

    done = run(fake_host, out, 1_500 + 10_000, *probe, stream="pre-check-stream", floors_follow_action=True)

    assert done.returncode == 0, done.stderr
    tiers = {tier["perturbation"]: tier for tier in record(out)["candidate"]["tiers"]}
    # 每个种子上两档各一对，另打两局不带偏好的。
    assert {perturbation: (tier["runs"], tier["pairs"]) for perturbation, tier in tiers.items()} == {0.0: (6, 0), 0.25: (6, 3), 1.0: (6, 3)}
    assert all(tier["mean_total_floor"] > 0 for tier in tiers.values())
    assert all(0 <= tiers[perturbation]["tied_share"] <= 1 for perturbation in (0.25, 1.0))
    # 3 个种子，每个 2 档 × 2 局加 2 局不带偏好的。
    assert len(lines(out / "segment-0001" / "summaries.jsonl")) == 18
