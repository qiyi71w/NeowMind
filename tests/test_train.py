"""一条命令的训练：主控、采样端、学习端各是真的进程，宿主是假宿主（tests/fake_host.py），都在 CPU 上、一批 256 个网络决策。

假宿主只对进程、协议和计步这一层算证据；对着真宿主和显卡的验收不在这里。
"""

import json
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from neowmind.step_account import read_ledger
from neowmind.training_seeds import training_ascension, training_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
HOSTS = 4
BATCH = 256
# 假宿主一局 6 个网络决策、每个之后自己走 1 步：一局 12 个模拟步。
RUN = {"decisions": 6, "autos": 1}


@pytest.fixture
def fake_host(tmp_path: Path) -> Path:
    script = tmp_path / "fake-host"
    script.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{REPO_ROOT / "tests" / "fake_host.py"}" "$@"\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def command(fake_host: Path, out: Path, target: int, *extra: str) -> list[str]:
    return [
        sys.executable, "-m", "neowmind.train",
        "--host", str(fake_host), "--out", str(out), "--stream", "test-stream", "--target-steps", str(target),
        "--hosts", str(HOSTS), "--device", "cpu", "--no-compile", "--no-fp16", "--batch-decisions", str(BATCH),
        # 假宿主的帧只有 8 条实体记录的位置：常用档跟着取小。
        "--common-length", "10",
        *extra,
    ]  # fmt: skip


def environment(**behaviour: object) -> dict[str, str]:
    return {**os.environ, "NEOWMIND_FAKE_HOST": json.dumps({**RUN, **behaviour})}


def train(fake_host: Path, out: Path, target: int, *extra: str, **behaviour: object) -> tuple[int, dict, Path]:
    done = subprocess.run(command(fake_host, out, target, *extra), cwd=REPO_ROOT, env=environment(**behaviour), timeout=600)
    segment = out / "segment-0001"
    return done.returncode, json.loads((segment / "segment.json").read_text()), segment


def ledgers(segment: Path) -> list:
    return [read_ledger(path) for path in sorted((segment / "ledgers").iterdir())]


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_training_from_scratch_stops_with_exactly_the_target_and_leaves_its_records(tmp_path, fake_host):
    target = 3_001
    code, record, segment = train(fake_host, tmp_path / "out", target, "--learner-delay-seconds", "0.5")

    assert code == 0
    assert (record["result"], record["simulation_steps"], record["outstanding_quota"]) == ("target_reached", target, 0)
    # 每台宿主的计步账本合起来正好是目标：没有多走一步，也没有哪一步在途。
    books = ledgers(segment)
    assert sum(book.completed for book in books) == target
    assert not any(book.in_flight for book in books)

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

    summaries = lines(segment / "summaries.jsonl")
    assert len(summaries) == record["runs_finished"] > 0
    assert len({summary["seed_index"] for summary in summaries}) == len(summaries)
    for summary in summaries:
        index = summary["seed_index"]
        assert (summary["stream"], summary["segment"], summary["run_id"]) == ("test-stream", 1, index)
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
