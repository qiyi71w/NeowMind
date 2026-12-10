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

from neowmind.checkpoint import list_checkpoints, read_checkpoint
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
        # 目标写得很远、靠停下命令收场的测试也走得到评测点：每组局数要评得起（不超过宿主数，整除 500）。
        "--group-size", "4",
        # 测试写的东西不多，放在多半不大的临时目录里：不要留存余量。
        "--min-free-gb", "0",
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


def wait_for_a_checkpoint(process: subprocess.Popen, out: Path, *, within: float = 300.0) -> None:
    deadline = time.monotonic() + within
    while not list_checkpoints(out / "checkpoints"):
        assert process.poll() is None, "训练程序先退出了"
        assert time.monotonic() < deadline, f"{within:.0f} 秒里没有写出检查点"
        time.sleep(0.05)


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
    # 正常到点收场时宿主停在一局当中等动作：主控先结束它们，采样端才关连接，所以没有宿主读到断开、写半截对局记录。
    assert not (segment / "crashes").exists()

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


def test_a_real_host_killed_between_checkpoints_keeps_its_steps_and_training_goes_on_after_a_stop(tmp_path):
    out = tmp_path / "out"
    first = out / "segment-0001"
    # 每份检查点都当里程碑留着，一份不删。
    intervals = ("--checkpoint-interval-seconds", "0.5", "--milestone-interval-seconds", "0.001")
    process = subprocess.Popen(command(out, 16_000, "--no-compile", *intervals), cwd=REPO_ROOT)
    try:
        wait_for_a_checkpoint(process, out)
        # 事件顺序靠先后看到的东西认定，不靠文件的修改时刻：杀之前已经看到的一份写在杀之前；杀完马上列一遍，
        # 之后才出现的序号写在杀之后。
        written_before = list_checkpoints(out / "checkpoints")[-1][0]
        path, book = kill_a_host(process, in_flight=False)
        listed_at_kill = list_checkpoints(out / "checkpoints")[-1][0]
    finally:
        code = finish(process)
    record = json.loads((first / "segment.json").read_text())

    assert code == 0
    assert (record["result"], record["simulation_steps"], record["host_crashes"]) == ("target_reached", 16_000, 1)
    found = list_checkpoints(out / "checkpoints")
    assert written_before <= listed_at_kill < found[-1][0]
    saved = read_checkpoint(found[-1][2])
    # 对得上账：被杀的那次启动完成的步留在杀之后写的检查点里。
    assert ledgers(first)[path.name] == book
    assert saved["state"]["simulation_steps"] == sum(ledger.completed for ledger in ledgers(first).values()) == 16_000
    assert saved["state"]["action_generator"]["device"] == "cuda"

    # 停下之后再启动：从停下时的那份检查点接着训。
    code = subprocess.run(command(out, 22_000, "--no-compile"), cwd=REPO_ROOT, timeout=900).returncode
    second = out / "segment-0002"
    resumed = json.loads((second / "segment.json").read_text())

    assert code == 0
    assert resumed["started_from"]["checkpoint"] == record["last_checkpoint"]
    assert (resumed["result"], resumed["simulation_steps"], resumed["segment_steps"]) == ("target_reached", 22_000, 6_000)
    assert sum(ledger.completed for ledger in ledgers(second).values()) == 6_000
    summaries = lines(second / "summaries.jsonl")
    assert min(summary["seed_index"] for summary in summaries) >= record["training_seed_count"]
    assert {summary["segment"] for summary in summaries} == {2}
    assert resumed["training_seconds"] == pytest.approx(saved["state"]["training_seconds"] + resumed["seconds"])
    assert not (out / "interruptions.jsonl").exists()


def test_a_real_step_left_in_flight_sends_training_back_to_the_last_checkpoint(tmp_path):
    out = tmp_path / "out"
    process = subprocess.Popen(command(out, 10**9, "--no-compile", "--checkpoint-interval-seconds", "0.5"), cwd=REPO_ROOT)
    try:
        wait_for_a_checkpoint(process, out)
        kill_a_host(process, in_flight=True)
    finally:
        code = finish(process)
    broken = json.loads((out / "segment-0001" / "segment.json").read_text())

    assert code == 3 and broken["result"] == "ambiguous_step"
    # 没有写新的检查点：最新的一份是中止之前写的。
    sequence, _, path = list_checkpoints(out / "checkpoints")[-1]
    state = read_checkpoint(path)["state"]
    assert (broken["last_checkpoint"], broken["checkpoints_written"]) == (path.name, sequence)
    assert state["simulation_steps"] < broken["simulation_steps"] and state["training_seed_count"] <= broken["training_seed_count"]

    target = state["simulation_steps"] + 6_000
    code = subprocess.run(command(out, target, "--no-compile"), cwd=REPO_ROOT, timeout=900).returncode
    resumed = json.loads((out / "segment-0002" / "segment.json").read_text())

    assert code == 0
    # 累计模拟步、训练种子的计数、累计训练时间一起回到那份检查点；之后发过的训练种子再发一次。
    start = resumed["settings"]["sampler"]
    assert resumed["started_from"]["checkpoint"] == path.name
    assert (start["start_steps"], start["start_seed_count"], start["start_training_seconds"]) == (
        state["simulation_steps"],
        state["training_seed_count"],
        state["training_seconds"],
    )
    assert (resumed["result"], resumed["simulation_steps"]) == ("target_reached", target)
    summaries = lines(out / "segment-0002" / "summaries.jsonl")
    assert min(summary["seed_index"] for summary in summaries) == state["training_seed_count"]
    (entry,) = lines(out / "interruptions.jsonl")
    assert (entry["segment"], entry["result"], entry["resumed_from"]) == (1, "ambiguous_step", path.name)
    # 丢掉的步数还算上中止时别的宿主已经落账、还没回报的完成步（只在账本里）。
    booked = sum(read_ledger(path).completed for path in (out / "segment-0001" / "ledgers").iterdir())
    assert entry["lost_simulation_steps"] == max(broken["simulation_steps"], booked) - state["simulation_steps"]
