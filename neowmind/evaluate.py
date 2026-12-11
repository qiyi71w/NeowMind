"""单独评一份评测检查点：起评测端和一组无界面宿主，把它上面欠着的组评完；或者重评，在当前的环境钥匙下重取它的读数。

    uv run python -m neowmind.evaluate --host <neowmind-host> --checkpoint <输出目录>/checkpoints/checkpoint-<序号>-evaluation.pt \
        --qualification-records <通过记录的目录> --qualification-checkpoint <资格检查点> [--again]

读哪些池只由检查点自己记下的运行类型和累计模拟步定，这里不能另指；评过的组不再评。结果和训练命令自动评的一样写在
<输出目录>/evaluations/<检查点的文件名去掉 .pt>/ 下。常规评测先过准入、做复评；已评的组是另一把钥匙下准入的时不混着
补评。定数试跑写的评测检查点上的是定数采样评测，不经准入；不给 --step-limit 时用检查点的定数清单里记的单局步数上限。
--again 重评：已经评完、已评的组是另一把钥匙下准入的、或者已评的组是用别的办法选动作评的检查点，过了准入和复评之后
（定数采样评测不经这两道，查过可以重评就开始），原有的结果整个移到同级的 <检查点名>@<UTC 时刻>/ 留着，再从头评。评测的
规矩见 docs/evaluation-protocol.md。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from neowmind.checkpoint import KIND_EVALUATION, CheckpointError, read_checkpoint
from neowmind.evaluation import RUN_FIXING, EvaluationRefused, group_size_problem, owed_groups, results_directory, write_missing_summary
from neowmind.evaluation_pools import PoolError
from neowmind.qualification import QualificationError
from neowmind.retention import CHECKPOINTS_DIRECTORY, RetentionError
from neowmind.sampler import SamplerSettings
from neowmind.train import (
    EXIT_ERROR,
    EXIT_OK,
    DirectoryInUse,
    RunDirectoryLock,
    StopSignals,
    add_process_arguments,
    checkpoint_index,
    evaluate_checkpoint,
    report_qualification,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="单独评一份评测检查点，或者把它上面没评完的组补完，或者在当前的环境钥匙下重评")
    defaults = SamplerSettings(stream="", segment=1, target_steps=0)
    add_process_arguments(parser, defaults)
    # 单局步数上限不给时：定数采样评测取检查点的定数清单里记的，别的评测用训练的默认值。
    parser.set_defaults(step_limit=None)
    parser.add_argument("--checkpoint", required=True, type=Path, help="要评的评测检查点：一遍训练的输出目录里 checkpoints/ 下的文件")
    parser.add_argument(
        "--again",
        action="store_true",
        help="重评：只给已经评完、已评的组是另一把钥匙下准入的、或者已评的组是用别的办法选动作评的检查点。过了准入和复评"
        "（定数采样评测不经这两道），原有的结果整个移到同级的 <检查点名>@<UTC 时刻>/ 留着，再从头评",
    )
    arguments = parser.parse_args(argv)
    checkpoint: Path = arguments.checkpoint
    if checkpoint.parent.name != CHECKPOINTS_DIRECTORY or not checkpoint.is_file():
        parser.error(f"--checkpoint 要是一遍训练的输出目录里 {CHECKPOINTS_DIRECTORY}/ 下的检查点")
    arguments.out = str(checkpoint.parent.parent)
    try:
        out = Path(arguments.out)
        with RunDirectoryLock(out):
            index = checkpoint_index(out)
            entry = index.get(checkpoint.name)
            if entry is None or entry["kind"] != KIND_EVALUATION:
                raise EvaluationRefused(f"{checkpoint.name} 不是评测检查点：只有评测检查点能评")
            problem = group_size_problem(entry["run_kind"], arguments.hosts, arguments.group_size)
            if problem is not None:
                raise EvaluationRefused(problem)
            if arguments.step_limit is None:
                fixing = entry["run_kind"] == RUN_FIXING
                arguments.step_limit = read_checkpoint(checkpoint)["identity"]["written"]["fixing_list"]["step_limit"] if fixing else defaults.step_limit
            results = results_directory(out, checkpoint.name)
            if not arguments.again and not owed_groups(results, entry["run_kind"], entry["simulation_steps"], arguments.group_size):
                if write_missing_summary(results, entry["run_kind"], entry["simulation_steps"], arguments.group_size):
                    print(f"{checkpoint.name} 已经评完了，补写了缺着的汇总", file=sys.stderr)
                else:
                    print(f"{checkpoint.name} 已经评完了（要在当前的环境钥匙下重取读数，用 --again）", file=sys.stderr)
                return EXIT_OK
            with StopSignals() as signals:
                code, _ = evaluate_checkpoint(arguments, signals, out, index, checkpoint.name, again=arguments.again)
                return code
    except (CheckpointError, RetentionError, EvaluationRefused, PoolError, DirectoryInUse) as error:
        print(f"拒绝启动：{error}", file=sys.stderr)
        return EXIT_ERROR
    except QualificationError as error:
        return report_qualification(error)


if __name__ == "__main__":
    sys.exit(main())
