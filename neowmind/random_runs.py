"""带固定随机数的随机策略客户端：起一个宿主进程，在同一条连接上连打一批局，每局写一行摘要。

用法见 docs/host-design.md 的"命令"一节。宿主要用的环境变量（固定版本副本的位置）从当前环境继承。
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path

from neowmind.host_protocol import GLOBAL_CANDIDATE_COUNT, SEED_ALPHABET, SEED_LENGTH, HostConnection, HostListener, Outcome, Step


def generate_seeds(count: int, batch_seed: int) -> list[str]:
    """由一个整数确定地生成一批游戏种子。"""
    rng = random.Random(batch_seed)
    return ["".join(rng.choice(SEED_ALPHABET) for _ in range(SEED_LENGTH)) for _ in range(count)]


def character_id(connection: HostConnection, character: str) -> int:
    """角色的模型编号（例如 CHARACTER.IRONCLAD）在词表里的编号。"""
    return connection.hello.vocabulary_names().index(f"model:{character}")


def play_run(
    connection: HostConnection,
    *,
    seed: str,
    ascension: int,
    character: int,
    step_limit: int,
    run_id: int,
    policy_seed: int,
) -> Outcome:
    """打一局：每一帧在候选动作里均匀地随机选一个。随机数只由 policy_seed、种子和进阶决定。"""
    rng = random.Random(f"{policy_seed}:{seed}:{ascension}")
    connection.start_run(seed, ascension, character, step_limit, run_id)
    while True:
        message = connection.receive()
        if not isinstance(message, Step):
            return message
        connection.act(message.step, rng.randrange(message.globals[GLOBAL_CANDIDATE_COUNT]))


def run_batch(
    host_command: list[str],
    runs: Iterable[tuple[str, int]],
    *,
    character: str,
    step_limit: int,
    policy_seed: int,
    connect_timeout: float = 120.0,
) -> Iterator[tuple[str, int, int, Outcome]]:
    """起一个宿主，按给的（种子，进阶）顺序连打，逐局给出（种子，进阶，局编号，结局）。"""
    with tempfile.TemporaryDirectory(prefix="neowmind-") as directory:
        socket_path = Path(directory) / "host.sock"
        with HostListener(socket_path) as listener:
            process = subprocess.Popen([*host_command, "--socket", str(socket_path)])
            try:
                connection = listener.accept(connect_timeout)
                try:
                    chosen = character_id(connection, character)
                    for run_id, (seed, ascension) in enumerate(runs):
                        outcome = play_run(
                            connection,
                            seed=seed,
                            ascension=ascension,
                            character=chosen,
                            step_limit=step_limit,
                            run_id=run_id,
                            policy_seed=policy_seed,
                        )
                        yield seed, ascension, run_id, outcome
                finally:
                    connection.close()
                exit_code = process.wait(timeout=60)
                if exit_code != 0:
                    raise RuntimeError(f"宿主以退出码 {exit_code} 结束")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()


def summary_fields(seed: str, ascension: int, run_id: int, outcome: Outcome) -> dict[str, object]:
    """每局摘要里宿主给的字段，加上种子和进阶（评测要的五个量是结局里的通关、进第二幕、进第三幕、打到最终 Boss、到达层数）。"""
    return {
        "run_id": run_id,
        "seed": seed,
        "ascension": ascension,
        "end_reason": outcome.end_reason.name.lower(),
        "hp": outcome.hp,
        "max_hp": outcome.max_hp,
        "steps": outcome.steps,
        "client_decisions": outcome.client_decisions,
        "act_index": outcome.act_index,
        "total_floor": outcome.total_floor,
        "act_floor": outcome.act_floor,
        "entered_second_act": outcome.entered_second_act,
        "entered_third_act": outcome.entered_third_act,
        "reached_final_boss": outcome.reached_final_boss,
        "elites_fought": list(outcome.elites_fought),
        "elites_won": list(outcome.elites_won),
        "overflow_frames": outcome.overflow_frames,
        "max_entities_before_truncation": outcome.max_entities_before_truncation,
        "max_candidates_before_truncation": outcome.max_candidates_before_truncation,
        "crystal_sphere_encounters": outcome.crystal_sphere_encounters,
        "crystal_sphere_curses": outcome.crystal_sphere_curses,
        "record_sha256": outcome.record_sha256.hex(),
    }


def summary_line(seed: str, ascension: int, run_id: int, outcome: Outcome) -> str:
    """每局摘要的一行 JSON。"""
    return json.dumps(summary_fields(seed, ascension, run_id, outcome), sort_keys=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="用带固定随机数的随机策略经协议打一批局")
    parser.add_argument("--host", required=True, help="宿主的可执行文件")
    parser.add_argument("--seeds", help="逗号分隔的游戏种子；不给就用 --seed-count 和 --batch-seed 生成")
    parser.add_argument("--seed-count", type=int, default=4)
    parser.add_argument("--batch-seed", type=int, default=0)
    parser.add_argument("--ascensions", default="0,10", help="逗号分隔的进阶，每个种子各打一局")
    parser.add_argument("--character", default="CHARACTER.IRONCLAD")
    parser.add_argument("--policy-seed", type=int, default=0)
    parser.add_argument("--step-limit", type=int, default=5000)
    parser.add_argument("--record-dir", help="让宿主把每局的对局记录写到这个目录")
    parser.add_argument("--lockstep-dir", help="让宿主把每局的整状态摘要写到这个目录（对拍用，不公开）")
    parser.add_argument("--state-dir", help="让宿主把每局每个房间结束时的状态摘要写到这个目录（重走核对用，不公开）")
    parser.add_argument("--trace-dir", help="让宿主把每局的走向（进了哪种房间、每步的场合和动作）写到这个目录，统计用")
    parser.add_argument("--language", help="核对用：让宿主读这种语言的本地化表")
    parser.add_argument("--summary", help="每局摘要写到这个文件，一局一行 JSON；不给就写到标准输出")
    arguments = parser.parse_args(argv)

    seeds = arguments.seeds.split(",") if arguments.seeds else generate_seeds(arguments.seed_count, arguments.batch_seed)
    ascensions = [int(value) for value in arguments.ascensions.split(",")]
    host_command = [arguments.host, "serve"]
    for option in ("record_dir", "lockstep_dir", "state_dir", "trace_dir", "language"):
        value = getattr(arguments, option)
        if value is not None:
            host_command += [f"--{option.replace('_', '-')}", value]

    output = open(arguments.summary, "w", encoding="utf-8") if arguments.summary else sys.stdout
    try:
        for seed, ascension, run_id, outcome in run_batch(
            host_command,
            [(seed, ascension) for seed in seeds for ascension in ascensions],
            character=arguments.character,
            step_limit=arguments.step_limit,
            policy_seed=arguments.policy_seed,
        ):
            print(summary_line(seed, ascension, run_id, outcome), file=output, flush=True)
    finally:
        if output is not sys.stdout:
            output.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
