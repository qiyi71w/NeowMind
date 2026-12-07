"""一条命令的训练对着真的宿主和本机显卡：从零训到步数目标停下，杀一台宿主接着训，一个动作在途时被杀就整段作废，
单局触顶。批取小（2,048 个网络决策）、宿主 8 台，好在一两分钟里跑完；其余开关是训练时的默认值。

故障注入不改宿主：盯着各台宿主的计步账本，看到要的那种状态（两步之间，或者一个动作当中）就让那个进程停住（SIGSTOP），
停稳之后再读一遍账本，还是那种状态才杀。
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from neowmind.step_account import LedgerError, LedgerState, StepAccount, read_ledger
from neowmind.training_seeds import training_ascension, training_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
HOST_BINARY = REPO_ROOT / "host" / "NeowMind.Host" / "bin" / "Release" / "net9.0" / "linux-x64" / "neowmind-host"

pytestmark = pytest.mark.skipif(
    "NEOWMIND_GAME_DIR" not in os.environ or not HOST_BINARY.exists() or not torch.cuda.is_available(),
    reason="要有构建好的宿主、NEOWMIND_GAME_DIR 指向的固定版本副本和显卡",
)

HOSTS = 8
BATCH = 2_048


def command(out: Path, target: int, *extra: str) -> list[str]:
    return [
        sys.executable, "-m", "neowmind.train",
        "--host", str(HOST_BINARY), "--out", str(out), "--stream", "real-host-test", "--target-steps", str(target),
        "--hosts", str(HOSTS), "--batch-decisions", str(BATCH),
        *extra,
    ]  # fmt: skip


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def ledgers(segment: Path) -> dict[str, LedgerState]:
    return {path.name: read_ledger(path) for path in sorted((segment / "ledgers").iterdir())}


def host_processes(master: int) -> list[tuple[int, Path]]:
    """主控起的宿主进程，连同各自的计步账本。"""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            parent = int((entry / "stat").read_text().rsplit(")", 1)[1].split()[1])
            arguments = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if parent == master and b"--ledger" in arguments:
            found.append((int(entry.name), Path(os.fsdecode(arguments[arguments.index(b"--ledger") + 1]))))
    return found


def stopped(pid: int) -> bool:
    """这个进程的每个线程都停住了。"""
    states = [(task / "stat").read_text().rsplit(")", 1)[1].split()[0] for task in Path(f"/proc/{pid}/task").iterdir()]
    return all(state in "Tt" for state in states)


def wanted(path: Path, in_flight: bool, after_steps: int) -> LedgerState | None:
    """账本里是要的那种状态就返回它：这次启动已经完成过这么多步，在途标志是要的那一种。"""
    try:
        book = read_ledger(path)
    except (OSError, LedgerError):
        return None
    return book if book.segment_id and book.in_flight == in_flight and book.completed >= after_steps else None


def kill_a_host(process: subprocess.Popen, *, in_flight: bool, after_steps: int = 200) -> tuple[Path, LedgerState]:
    """杀掉一台停在要的那种状态上的宿主，返回它的账本。只在账本看着对的时候才去停进程：一直停停走走的宿主起不来。"""
    deadline = time.monotonic() + 300
    hosts: list[tuple[int, Path]] = []
    while time.monotonic() < deadline:
        assert process.poll() is None, "训练程序先退出了"
        if len(hosts) < HOSTS:
            hosts = host_processes(process.pid)
            time.sleep(0.05)
        for pid, path in hosts:
            if wanted(path, in_flight, after_steps) is None:
                continue
            try:
                os.kill(pid, signal.SIGSTOP)
                while not stopped(pid):
                    time.sleep(0.0001)
                book = wanted(path, in_flight, after_steps)
                if book is not None:
                    os.kill(pid, signal.SIGKILL)
                    return path, book
                os.kill(pid, signal.SIGCONT)
            except OSError:
                hosts = []
                break
    raise AssertionError("没等到一台停在要的地方的宿主")


def finish(process: subprocess.Popen, timeout: float = 600) -> int:
    try:
        return process.wait(timeout=timeout)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_training_from_scratch_stops_at_the_target_after_waiting_for_the_learner(tmp_path):
    target = 30_001
    out = tmp_path / "out"
    # 学习端每批多睡 3 秒：采样端攒满第二个批位时它还没学完。
    code = subprocess.run(command(out, target, "--learner-delay-seconds", "3"), cwd=REPO_ROOT, timeout=900).returncode
    segment = out / "segment-0001"
    record = json.loads((segment / "segment.json").read_text())

    assert code == 0
    assert (record["result"], record["simulation_steps"], record["outstanding_quota"]) == ("target_reached", target, 0)
    books = ledgers(segment)
    assert len(books) == HOSTS and sum(book.completed for book in books.values()) == target
    assert not any(book.in_flight for book in books.values())

    # 两个批位都满、采样端等着的情形出现过；学完的都是满批，没攒满的那一批丢掉，走过的步照算。
    assert record["slot_waits"] >= 1 and record["slot_wait_share"] > 0
    assert record["batches_learned"] >= 2
    unfilled = record["network_decisions"] - BATCH * record["batches_learned"]
    assert 0 <= unfilled < BATCH and 0 <= record["discarded_decisions"] - unfilled <= HOSTS
    assert record["network_decisions"] < target
    assert (segment / "weights.pt").is_file() and (segment / "averaged_weights.pt").is_file()

    # 每个训练段要记的量。
    assert record["settings"]["sampler"]["compiled"] and record["settings"]["sampler"]["gather_wait"] == pytest.approx(200e-6)
    for key in ("host_wait_share", "slot_wait_share", "learner_busy_share", "low_ascension_step_share"):
        assert 0 <= record[key] <= 1
    assert record["requests_per_forward"] > 1 and record["fallback_forwards"] >= 0
    assert (record["host_crashes"], record["runs_discarded_by_crash"], record["step_limit_runs"]) == (0, 0, 0)
    # 学习端认"还在同一场战斗里"靠的是中间没有公开奖励事实：真的局里没有出现过中间没有事实却换了一场的情形。
    assert record["combat_changes_without_facts"] == 0
    assert {"gpu_temperature_c", "gpu_power_w", "gpu_utilization_percent"} <= record["machine"]["mean"].keys()
    summary = record["learner"]
    assert summary["learning_rate"] > 0 and len(summary["value_losses"]) == 8
    assert {"approximate_kl", "clipped_before_first_step", "entropy_in_combat", "entropy_out_of_combat", "expanded_share"} <= summary.keys()
    assert {"gradient_norm_mean", "gradient_norm_max", "clipped_step_share", "loss_scale", "skipped_steps"} <= summary.keys()
    batches = lines(segment / "batches.jsonl")
    assert [batch["batch"] for batch in batches] == list(range(record["batches_learned"]))
    assert all(batch["learner"]["batch"] == batch["batch"] and batch["window_steps"] > 0 for batch in batches)

    # 每局摘要带流名和训练种子的计数；对局记录和房间末的状态摘要都在盘上，照记录重走逐字节相同。
    summaries = lines(segment / "summaries.jsonl")
    assert len(summaries) == record["runs_finished"] > 0
    for summary in summaries:
        index = summary["seed_index"]
        assert (summary["stream"], summary["segment"]) == ("real-host-test", 1)
        assert summary["seed"] == training_seed("real-host-test", index)
        assert summary["ascension"] == training_ascension(summary["seed"])
        assert (segment / "records" / f"run-{index:016x}.record").is_file()
        assert (segment / "states" / f"run-{index:016x}.states").is_file()
    assert {summary["ascension"] for summary in summaries} <= {0, 10}
    longest = max(summaries, key=lambda summary: summary["steps"])
    name = f"run-{longest['seed_index']:016x}"
    replay = subprocess.run(
        [str(HOST_BINARY), "replay", "--record", str(segment / "records" / f"{name}.record"), "--states", str(segment / "states" / f"{name}.states")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert replay.returncode == 0 and f"replay_identical steps={longest['steps']}" in replay.stdout
    assert f"record_sha256={longest['record_sha256']}" in replay.stdout and "room_states_identical" in replay.stdout


def test_killing_a_real_host_between_steps_drops_its_run_and_training_goes_on(tmp_path):
    target = 12_000
    out = tmp_path / "out"
    process = subprocess.Popen(command(out, target, "--no-compile"), cwd=REPO_ROOT)
    try:
        path, book = kill_a_host(process, in_flight=False)
    finally:
        code = finish(process)
    segment = out / "segment-0001"
    record = json.loads((segment / "segment.json").read_text())

    assert code == 0
    assert (record["result"], record["simulation_steps"]) == ("target_reached", target)
    # 崩溃记了一次，那一局没交的部分丢了；这个位置额度结清之后重启，新的一次启动接着走。
    assert (record["host_crashes"], record["runs_discarded_by_crash"], record["host_launches"]) == (1, 1, HOSTS + 1)
    books = ledgers(segment)
    restarted = path.name.replace("launch-0001", "launch-0002")
    assert books[path.name] == book and books[restarted].completed > 0
    # 被杀之前完成的步照算，重启不重算：各次启动的账本合起来正好是目标。
    assert sum(ledger.completed for ledger in books.values()) == target
    assert book.run_id not in {summary["seed_index"] for summary in lines(segment / "summaries.jsonl")}
    assert record["batches_learned"] >= 1 and (segment / "weights.pt").is_file()


def test_killing_a_real_host_with_a_step_in_flight_ends_the_segment_without_a_training_state(tmp_path):
    out = tmp_path / "out"
    process = subprocess.Popen(command(out, 10**9, "--no-compile"), cwd=REPO_ROOT)
    try:
        path, book = kill_a_host(process, in_flight=True)
    finally:
        code = finish(process)
    segment = out / "segment-0001"
    record = json.loads((segment / "segment.json").read_text())

    assert code == 3
    assert record["result"] == "ambiguous_step" and "在途" in record["detail"] and record["host_crashes"] == 1
    assert (book.in_flight, book.registered) == (True, book.completed + 1)
    assert read_ledger(path) == book
    # 最后一步算不清：这一段不留下新的权重。
    assert not (segment / "weights.pt").exists() and not (segment / "averaged_weights.pt").exists()
    # 换一个训练段之后，旧段的回执再送来不算。
    following = StepAccount(2, target=10**9, completed=0)
    following.open_launch(book.launch_id)
    following.start_run(book.launch_id, book.run_id)
    assert following.settle(book.receipt) == 0 and following.completed == 0


def test_real_runs_that_hit_the_step_limit_are_counted_and_still_learned_from(tmp_path):
    out = tmp_path / "out"
    code = subprocess.run(command(out, 8_000, "--no-compile", "--step-limit", "25"), cwd=REPO_ROOT, timeout=900).returncode
    segment = out / "segment-0001"
    record = json.loads((segment / "segment.json").read_text())
    summaries = lines(segment / "summaries.jsonl")

    assert code == 0 and record["simulation_steps"] == 8_000
    capped = [summary for summary in summaries if summary["end_reason"] == "step_limit"]
    assert record["step_limit_runs"] == len(capped) > 0
    assert all(summary["steps"] == 25 for summary in capped)
    assert record["batches_learned"] >= 1
