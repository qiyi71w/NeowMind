"""资格生成（双跑检查加重走核对）：在资格检查点上先后两次冷启动，各评一遍开发池前 500 个种子的两个进阶，两遍逐局互比；
都相同再从第一遍里抽 20 局，各在新进程里按对局记录重走；都过了才按当前的环境钥匙原子发布通过记录。

    uv run python -m neowmind.qualify --host <neowmind-host> --qualification-checkpoint <资格检查点> \
        --qualification-records <通过记录的目录> --work <工作目录> --hosts <宿主数> --group-size <G> --step-limit <单局步数上限> \
        --entity-limit <实体记录条数上限> --candidate-limit <候选动作个数上限>

钥匙里的定数照命令行算，不从检查点取：每组局数、单局步数上限和帧的两个上限给定数清单里定下的数（不给时是训练的默认值和
宿主的默认值，不是定下的数），网络档位取资格检查点里的，设备和 fp16 默认 cuda、开（换了就是另一把钥匙）。资格检查点要是
定数试跑写的评测检查点，别的在第一遍之前就拒绝。

每一遍另起一个主控进程，由它起评测端和全部宿主，评完全部退出，下一遍再从头起：同一个进程里重跑、只抽几局都不算。
资格生成自己不经准入，不读以前的评测结果；同一把钥匙的通过记录已经在了就停下，不覆盖。没过什么都不发布，报出第一处
不同。两遍的结果留在工作目录里。规矩见 docs/evaluation-protocol.md 的"评测资格"一节。
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

from neowmind.checkpoint import KIND_EVALUATION, CheckpointError, read_checkpoint
from neowmind.evaluation import (
    RECORDS,
    RUN_FIXING,
    RUN_TRIAL,
    STATES,
    EvaluationRefused,
    checkpoint_run_kind,
    development_groups,
    group_size_problem,
    run_id,
    run_name,
)
from neowmind.evaluation_pools import DEVELOPMENT, PoolError, load_pools
from neowmind.evaluator import RESULT_COMPLETED
from neowmind.qualification import (
    Different,
    QualificationError,
    RecordExists,
    build_record,
    compare_passes,
    expected_host,
    publish,
    qualification_round,
    replay_sample,
)
from neowmind.retention import RetentionError
from neowmind.sampler import RESULT_STOPPED, SamplerSettings
from neowmind.train import (
    EXIT_ERROR,
    EXIT_OK,
    DirectoryInUse,
    EvaluationSession,
    RunDirectoryLock,
    StopSignals,
    add_process_arguments,
    current_key,
    read_environment,
    report_qualification,
)

PASSES = (1, 2)


def pass_directory(work: Path, number: int) -> Path:
    return work / f"pass-{number}"


def qualification_key(arguments: argparse.Namespace) -> dict:
    """当前的环境钥匙。网络档位取资格检查点里的。资格检查点要是定数试跑写的评测检查点，不是就抛 EvaluationRefused。"""
    identity = read_checkpoint(arguments.qualification_checkpoint)["identity"]
    name = arguments.qualification_checkpoint.name
    if identity["provenance"]["kind"] != KIND_EVALUATION:
        raise EvaluationRefused(f"资格检查点 {name} 不是评测检查点")
    if (kind := checkpoint_run_kind(identity)) != RUN_FIXING:
        raise EvaluationRefused(f"资格检查点 {name} 是运行类型 {kind} 写的：只收定数试跑（{RUN_FIXING}）写的评测检查点")
    return current_key(arguments, read_environment(arguments.device != "cpu"), identity["structure"]["network_size"])


def run_pass(arguments: argparse.Namespace) -> int:
    """一遍：这个进程是这一遍的主控，起评测端和全部宿主，在资格检查点上评开发池前 500 个种子的两个进阶，评完全部退出。"""
    key = qualification_key(arguments)
    arguments.out = str(arguments.work)
    with StopSignals() as signals:
        session = EvaluationSession(
            arguments,
            signals,
            arguments.qualification_checkpoint,
            results=pass_directory(arguments.work, arguments.run_pass),
            groups=development_groups(arguments.group_size),
            expected_host=expected_host(key),
        )
        return session.run()


def run_cold(argv: list[str], number: int, signals: StopSignals) -> int:
    """冷启动一遍：另起一个主控进程跑第 number 遍，等它和它起的全部进程退出。这边收到停下的命令就转给它。它和这边在同一个
    目录下启动，命令行上的相对路径指的是同一处。"""
    process = subprocess.Popen([sys.executable, "-m", "neowmind.qualify", *argv, "--run-pass", str(number)])
    forwarded = False
    while (code := process.poll()) is None:
        if signals.requested and not forwarded:
            process.send_signal(signal.SIGTERM)
            forwarded = True
        time.sleep(0.2)
    return code


def replay(host: str, first: Path, timeout: float) -> list[dict]:
    """重走核对：从第一遍里按种子序号等距抽 20 局（两个进阶各 10 局），每局在一个新的宿主进程里按对局记录单独重走，
    重新生成的记录逐字节相同、每个房间结束时的状态摘要全部相同才算过。有一局不过抛 Different。"""
    seeds = load_pools()[DEVELOPMENT]
    replayed = []
    for ascension, index in replay_sample():
        identifier = run_id(DEVELOPMENT, ascension, index)
        where = f"种子 {seeds[index]}（开发池第 {index} 个）、进阶 {ascension}"
        record = first / RECORDS / f"{run_name(identifier)}.record"
        states = first / STATES / f"{run_name(identifier)}.states"
        if not record.is_file() or not states.is_file():
            raise Different(f"重走核对：{where} 在第一遍里没有留下对局记录或房间末的状态摘要，重走不了")
        try:
            done = subprocess.run([host, "replay", "--record", str(record), "--states", str(states)], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise Different(f"重走核对：{where} 在 {timeout:g} 秒里没有重走完") from None
        words = done.stdout.split()
        if done.returncode != 0 or "room_states_identical" not in words:
            output = (done.stderr or done.stdout).strip()[-500:]
            raise Different(f"重走核对：{where} 在新进程里按对局记录重走，和第一遍不同（退出码 {done.returncode}）：{output}")
        fields = dict(word.split("=", 1) for word in words if "=" in word)
        replayed.append(
            {"run_id": identifier, "seed": seeds[index], "seed_index": index, "ascension": ascension, "rooms": int(fields["rooms"]), "record_sha256": fields.get("record_sha256")}
        )
    return replayed


def generate(arguments: argparse.Namespace, argv: list[str]) -> int:
    key = qualification_key(arguments)
    current = qualification_round(arguments.qualification_records, arguments.qualification_checkpoint)
    final = current.record_path(key)
    if final.exists():
        raise RecordExists(f"钥匙 {final.stem} 的通过记录已经在了（{final}）：不覆盖，停下找作者")
    work: Path = arguments.work
    work.mkdir(parents=True, exist_ok=True)
    with RunDirectoryLock(work), StopSignals() as signals:
        if any(work.iterdir()):
            raise EvaluationRefused(f"工作目录 {work} 不是空的：两遍都要从头评，换一个新的目录")
        for number in PASSES:
            code = run_cold(argv, number, signals)
            session = pass_directory(work, number) / "session-0001.json"
            result = json.loads(session.read_text(encoding="utf-8"))["result"] if session.is_file() else None
            if result == RESULT_STOPPED and code == EXIT_OK:
                print(f"第 {number} 遍停下了：没有发布通过记录", file=sys.stderr)
                return EXIT_OK
            if result != RESULT_COMPLETED:
                raise QualificationError(f"第 {number} 遍没评完（{result}，退出码 {code}）：没有发布通过记录")
        groups = development_groups(arguments.group_size)
        first = pass_directory(work, 1)
        difference = compare_passes(first, pass_directory(work, 2), groups)
        if difference is not None:
            raise Different(f"两遍不同，第一处：{difference}。没有发布通过记录")
        replayed = replay(arguments.host, first, arguments.replay_timeout_seconds)
        record = build_record(key=key, current=current, checkpoint_name=arguments.qualification_checkpoint.name, first=first, groups=groups, replay=replayed)
        path = publish(current, key, record, pause=arguments.publish_pause_seconds)
    print(f"两遍逐局相同，重走核对 {len(replayed)} 局都相同；已发布通过记录 {path}", file=sys.stderr)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="资格生成：在资格检查点上两次冷启动各评一遍，逐局互比，再做重走核对，都过了才发布通过记录")
    add_process_arguments(parser, SamplerSettings(stream="", segment=1, target_steps=0))
    parser.add_argument("--work", required=True, type=Path, help="两遍的评测结果放在这里：要是新的或者空的目录")
    parser.add_argument("--replay-timeout-seconds", type=float, default=600.0, help="重走核对里一局最多等这么久")
    parser.add_argument("--publish-pause-seconds", type=float, default=0.0, help="只给验收和测试：通过记录的临时文件写完之后、发布之前停这么久")
    parser.add_argument("--run-pass", type=int, choices=PASSES, help=argparse.SUPPRESS)  # 由资格生成自己起的那一遍用
    arguments = parser.parse_args(argv)
    if arguments.qualification_records is None or arguments.qualification_checkpoint is None:
        parser.error("要给 --qualification-records 和 --qualification-checkpoint")
    # 评测端在仓库目录下起：交给它的路径都要是绝对的。
    for name in ("work", "qualification_records", "qualification_checkpoint"):
        setattr(arguments, name, getattr(arguments, name).absolute())
    problem = group_size_problem(RUN_TRIAL, arguments.hosts, arguments.group_size)
    if problem is not None:
        parser.error(problem)
    try:
        if arguments.run_pass is not None:
            return run_pass(arguments)
        return generate(arguments, argv)
    except (CheckpointError, RetentionError, EvaluationRefused, PoolError, DirectoryInUse) as error:
        print(f"拒绝启动：{error}", file=sys.stderr)
        return EXIT_ERROR
    except QualificationError as error:
        return report_qualification(error)


if __name__ == "__main__":
    sys.exit(main())
