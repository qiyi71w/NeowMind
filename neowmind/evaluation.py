"""评测点、各评测点读哪些池、评测结果放在哪里，以及从评测检查点和已有的评测结果算出欠着哪些评测、最终那一遍能不能跑下一段。

评测的规矩写在 docs/evaluation-protocol.md，评测结果的文件写在 docs/training-design.md 的"评测模式"一节；改这里要同时改那两处。
这里不起进程，只写评完之后缺着的汇总：评测模式的进程在 neowmind/evaluator.py，主控在 neowmind/train.py。
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from neowmind.checkpoint import KIND_EVALUATION
from neowmind.evaluation_pools import DEVELOPMENT, EXPLORATION, POOL_SIZES, SEALED
from neowmind.files import write_json

# 运行类型：一遍训练是哪一种，写进它的每一份检查点。只有探索阶段的一遍和最终那一遍是正式训练。
RUN_TRIAL = "trial"  # 试跑：累计模拟步每到评测间隔的倍数评开发池前 500 个种子
RUN_FIXING = "fixing"  # 定数试跑的第 1 步：到评测点只留评测检查点，不自动评
RUN_EXPLORATION = "exploration"  # 探索阶段的一遍：终点另读探索池
RUN_FINAL = "final"  # 最终那一遍：每段的终点和 7.5 亿步另读封存池
RUN_KINDS = (RUN_TRIAL, RUN_FIXING, RUN_EXPLORATION, RUN_FINAL)
FORMAL_RUN_KINDS = (RUN_EXPLORATION, RUN_FINAL)

EVALUATION_INTERVAL = 50_000_000
EXPLORATION_END = 430_000_000
FINAL_STAGE_ENDS = (500_000_000, 1_000_000_000, 2_000_000_000, 3_000_000_000)
FINAL_REPORT_POINT = 750_000_000  # 只报告，不决定跑不跑下一段
# 各段的放行线：封存池上进阶 10 的胜率不低于它。第 4 段之后没有下一段，它的线只用来说明读数落在哪一侧。
RELEASE_LINES = (Fraction(178, 1000), Fraction(4645, 10000), Fraction(540, 1000), Fraction(586, 1000))
RELEASE_POOL = SEALED
RELEASE_ASCENSION = 10
DEVELOPMENT_PREFIX = 500  # 每个评测点都读开发池的前这么多个种子
ASCENSIONS = (10, 0)  # 每个池在两个进阶上用同一批种子各打一遍
DEFAULT_GROUP_SIZE = 10  # 每组局数 G 的临时值，定数试跑之后改成定数清单里的数
# 评测局的局编号：高 16 位是池，32–47 位是进阶，低 32 位是种子在池里的序号。对局记录的文件名由它定。
POOL_CODES = {DEVELOPMENT: 1, EXPLORATION: 2, SEALED: 3}

EVALUATIONS = "evaluations"  # <输出目录>/evaluations/<评测检查点的文件名去掉 .pt>/
# 重评（evaluate --again）把一份评测检查点原有的结果整个移到同级的 <检查点名>@<UTC 时刻>/。常规评测的重评，复评先做在同级的
# <检查点名>.again/ 里，放行了它就是新的结果目录；定数采样评测不复评，没有 .again/。只有规范目录 <检查点名>/ 算这份检查点的评测结果。
HISTORY_SEPARATOR = "@"
AGAIN_SUFFIX = ".again"
GROUPS = "groups"
RECORDS = "records"  # 宿主写的对局记录：run-<局编号>.record
STATES = "states"  # 宿主写的房间末状态摘要：run-<局编号>.states
DECISIONS = "decisions"  # 评测端写的每一步的决策细节：run-<局编号>.decisions
RECHECKS = "rechecks"  # 每次开评之前的复评：<这个评测点的结果>/rechecks/recheck-<序号>/
# 过了准入的评测另存开发池第一组（两个进阶）每步的分数：<这个评测点的结果>/first-group/<组名>.pt。下一个评测点的复评拿它比；
# 它不是一局一个文件，归档时不清。
FIRST_GROUP = "first-group"
SUMMARY = "summary.json"
END_HOST_CRASH = "host_crash"  # 评测局里宿主崩溃：计为输
# 组的结果里这一项是放行这次评测的通过记录的名字：这一组是过了准入评的。定数采样评测、资格生成和复评的组没有这一项。
ADMITTED_BY = "qualification"
# 评测怎么选动作，记进每一组的设置：按网络给的概率抽，随机数按局固定（见 docs/evaluation-protocol.md 的"打法"）。
# 加这一项之前评的组是贪心评的，设置里没有它：和现在的组不混着补评，要用 evaluate --again 重取读数。
ACTION_CHOICE = "sampled"
EVALUATION_ACTION_STRING = "neowmind/evaluation-action/v1"


def action_seed(seed: str, ascension: int) -> int:
    """一局评测局按概率抽动作的随机数起点：SHA-256(固定串 ‖ 换行 ‖ 种子 ‖ 换行 ‖ 进阶的十进制写法) 的前 8 个字节按大端读成
    整数、右移一位。只由这一局的种子和进阶定，和评的是哪份检查点、分在哪一组、每组局数都无关：同一个种子在两份检查点上
    用同一串随机数。"""
    return int.from_bytes(hashlib.sha256(f"{EVALUATION_ACTION_STRING}\n{seed}\n{ascension}".encode()).digest()[:8], "big") >> 1


def played_otherwise(results: Path) -> bool:
    """这份检查点上已评的组里有用别的办法选动作评的（加打法这一项之前的贪心组没有它）。"""
    return any(
        json.loads(path.read_text(encoding="utf-8"))["settings"].get("action_choice") != ACTION_CHOICE
        for path in sorted((results / GROUPS).glob("*.json"))
    )


class EvaluationRefused(Exception):
    """要评的检查点不是评测检查点，或者评测的设置和这个评测点上已评完的组对不上。"""


def is_formal(kind: str) -> bool:
    return kind in FORMAL_RUN_KINDS


def checkpoint_run_kind(identity: dict) -> str:
    """检查点身份项里记的运行类型。加运行类型之前写的检查点都是试跑写的，没有这一项。"""
    return identity["structure"].get("run_kind", RUN_TRIAL)


def run_end(kind: str) -> int | None:
    """这种运行最多走到多少累计模拟步；试跑没有。"""
    if kind == RUN_EXPLORATION:
        return EXPLORATION_END
    if kind == RUN_FINAL:
        return FINAL_STAGE_ENDS[-1]
    return None


def is_evaluation_point(kind: str, steps: int, interval: int = EVALUATION_INTERVAL) -> bool:
    return steps > 0 and (steps % interval == 0 or steps == run_end(kind))


def next_stop(kind: str, steps: int, target: int, interval: int = EVALUATION_INTERVAL) -> tuple[int, bool]:
    """从累计模拟步 steps 起，这个训练段走到哪里停（目标和下一个评测点里近的那个），以及那里是不是评测点。"""
    stop = min(target, (steps // interval + 1) * interval)
    end = run_end(kind)
    if end is not None and steps < end:
        stop = min(stop, end)
    return stop, is_evaluation_point(kind, stop, interval)


def evaluation_pools(kind: str, steps: int) -> tuple[tuple[str, int], ...]:
    """一份评测检查点读哪些池、各读前几个种子。只由检查点自己记下的运行类型和累计模拟步定，评测怎么起都一样：
    探索池只有探索阶段那一遍的终点读，封存池只有最终那一遍各段的终点和 7.5 亿步读。"""
    development = (DEVELOPMENT, DEVELOPMENT_PREFIX)
    if kind == RUN_EXPLORATION and steps == EXPLORATION_END:
        return (EXPLORATION, POOL_SIZES[EXPLORATION]), development
    if kind == RUN_FINAL and (steps in FINAL_STAGE_ENDS or steps == FINAL_REPORT_POINT):
        return (SEALED, POOL_SIZES[SEALED]), development
    return (development,)


def release_line(kind: str, steps: int) -> Fraction | None:
    """最终那一遍某段终点的放行线；别的点没有。"""
    if kind == RUN_FINAL and steps in FINAL_STAGE_ENDS:
        return RELEASE_LINES[FINAL_STAGE_ENDS.index(steps)]
    return None


@dataclass(frozen=True)
class Group:
    """齐步走的一组：一个池在一个进阶上的第 index 组，种子是池里序号 index·G 到 (index+1)·G − 1 的那几个。"""

    pool: str
    ascension: int
    index: int
    size: int

    @property
    def name(self) -> str:
        return f"{self.pool}-a{self.ascension:02d}-g{self.index:04d}"

    @property
    def seed_indexes(self) -> range:
        return range(self.index * self.size, (self.index + 1) * self.size)


def evaluation_groups(kind: str, steps: int, group_size: int) -> list[Group]:
    """一份评测检查点要评的全部组，按评的先后：池，进阶（先 10 后 0），组序号。"""
    groups = []
    for pool, count in evaluation_pools(kind, steps):
        if count % group_size:
            raise EvaluationRefused(f"每组局数 {group_size} 不整除 {pool} 池要读的 {count} 个种子")
        for ascension in ASCENSIONS:
            groups.extend(Group(pool, ascension, index, group_size) for index in range(count // group_size))
    return groups


def development_groups(group_size: int) -> list[Group]:
    """开发池前 500 个种子在两个进阶上的全部组，按评的先后。资格生成每一遍评的就是这些。"""
    return [Group(DEVELOPMENT, ascension, index, group_size) for ascension in ASCENSIONS for index in range(DEVELOPMENT_PREFIX // group_size)]


def first_groups(group_size: int) -> list[Group]:
    """开发池的第一组在两个进阶上的那两组：复评重评的就是它们。"""
    return [Group(DEVELOPMENT, ascension, 0, group_size) for ascension in ASCENSIONS]


def run_name(identifier: int) -> str:
    """一局的文件名（不带后缀）：对局记录、状态摘要和决策细节都用它。"""
    return f"run-{identifier:016x}"


def run_id(pool: str, ascension: int, seed_index: int) -> int:
    return POOL_CODES[pool] << 48 | ascension << 32 | seed_index


def results_directory(out: Path, checkpoint: str) -> Path:
    """一份评测检查点的评测结果（规范目录）：<输出目录>/evaluations/<检查点的文件名去掉 .pt>/。"""
    return out / EVALUATIONS / Path(checkpoint).stem


def history_directory(results: Path) -> Path:
    """重评时放这个评测点原有结果的历史目录：同级的 <检查点名>@<现在的 UTC 时刻>/。同一秒里已经有这个名字的（同一秒里第二次
    重评），后面接着加 -2、-3……：每次一个新目录，按名字排仍是先后的次序。"""
    name = f"{results.name}{HISTORY_SEPARATOR}{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    target, number = results.with_name(name), 2
    while target.exists():
        target, number = results.with_name(f"{name}-{number}"), number + 1
    return target


def again_directory(results: Path) -> Path:
    """重评的复评先做在这里（同级的 <检查点名>.again/）：放行了才把它换成规范目录。"""
    return results.with_name(f"{results.name}{AGAIN_SUFFIX}")


def ascension_key(ascension: int) -> str:
    """评测汇总和通过记录里一个进阶的键。"""
    return f"ascension_{ascension}"


def group_path(results: Path, group: Group) -> Path:
    return results / GROUPS / f"{group.name}.json"


def read_group(results: Path, group: Group) -> dict | None:
    """一组的结果；这一组还没评完（文件不在）时是 None。组的结果整份替换着写，在就是完整的。"""
    path = group_path(results, group)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def recorded_group_size(results: Path) -> int | None:
    """这个评测点上已评完的组用的每组局数；还没有评完的组时是 None。同一个评测点上的组都用同一套设置。"""
    path = next((results / GROUPS).glob("*.json"), None)
    return None if path is None else json.loads(path.read_text(encoding="utf-8"))["settings"]["group_size"]


def other_admissions(results: Path, record: str) -> list[str]:
    """这个评测点上已评完的组里，不是由通过记录 record 放行的：放行它们的通过记录的名字（没经准入的组记作空串），排好序。
    通过记录以钥匙命名，名字不同就是另一把钥匙。"""
    found = {json.loads(path.read_text(encoding="utf-8")).get(ADMITTED_BY) or "" for path in (results / GROUPS).glob("*.json")}
    return sorted(found - {record})


def owed_groups(results: Path, kind: str, steps: int, group_size: int) -> list[Group]:
    """这份评测检查点上还欠着的组：要评、还没有结果的。已评完的组用的每组局数和这次的不一样时，组的序号换了含义：按它们
    自己的每组局数算，都评完了就不欠；还欠着就抛 EvaluationRefused：补评要用原来的每组局数，要在这次的每组局数（另一把
    钥匙）下重取这个点的读数用 evaluate --again。"""
    recorded = recorded_group_size(results)
    if recorded is not None and recorded != group_size:
        if any(not group_path(results, group).is_file() for group in evaluation_groups(kind, steps, recorded)):
            raise EvaluationRefused(
                f"评测的设置和这个评测点上已评完的组不一样：group_size 从 {recorded!r} 变成 {group_size!r}。补评要用原来的每组局数；"
                "要在这次的每组局数下重取这个点的读数，用 evaluate --again"
            )
        return []
    return [group for group in evaluation_groups(kind, steps, group_size) if not group_path(results, group).is_file()]


def group_size_problem(kind: str, hosts: int, group_size: int) -> str | None:
    """这种运行的评测点上开不起一组评测局，或者每组局数不整除要读的种子数时，返回原因。"""
    if group_size < 1:
        return "每组局数要是正数"
    if hosts < group_size:
        return f"宿主数 {hosts} 不到每组局数 {group_size}"
    counts = {DEVELOPMENT: DEVELOPMENT_PREFIX}
    if kind == RUN_EXPLORATION:
        counts[EXPLORATION] = POOL_SIZES[EXPLORATION]
    if kind == RUN_FINAL:
        counts[SEALED] = POOL_SIZES[SEALED]
    for pool, count in counts.items():
        if count % group_size:
            return f"每组局数 {group_size} 不整除 {pool} 池要读的 {count} 个种子"
    return None


def _evaluated_automatically(index: dict) -> list[dict]:
    """训练命令自动评的评测检查点的索引条目，按检查点的先后。定数试跑写的评测检查点不自动评。"""
    entries = sorted(index.values(), key=lambda entry: entry["sequence"])
    return [entry for entry in entries if entry["kind"] == KIND_EVALUATION and entry["run_kind"] != RUN_FIXING]


def owed_evaluations(out: Path, index: dict, group_size: int) -> list[dict]:
    """这一遍还欠着的评测，按检查点的先后：每项是检查点的索引条目（见 retention.index_checkpoints）加 owed（欠着的组）。
    定数试跑写的评测检查点不自动评，不算欠着。"""
    owed = []
    for entry in _evaluated_automatically(index):
        groups = owed_groups(results_directory(out, entry["name"]), entry["run_kind"], entry["simulation_steps"], group_size)
        if groups:
            owed.append({**entry, "owed": groups})
    return owed


def _has_admitted_group(results: Path) -> bool:
    """这个结果目录里有过了准入评的组（组的结果里记着放行它的通过记录）。"""
    return any(json.loads(path.read_text(encoding="utf-8")).get(ADMITTED_BY) for path in (results / GROUPS).glob("*.json"))


def admitted_evaluation_before(out: Path, index: dict, sequence: int) -> dict | None:
    """这一遍里序号在 sequence 之前、最近一份过了准入评过的评测检查点的索引条目；没有时是 None。过了准入评过的：结果目录里，
    或者重评之前移走的历史目录里，有过了准入评的组，不论评完没有、评到了哪个池。复评要拿它存下的第一组比：重评还没评到
    第一组时它存下的分数缺着，复评停下，不跳过它去和更早的比。"""
    for entry in reversed(_evaluated_automatically(index)):
        if entry["sequence"] >= sequence:
            continue
        results = results_directory(out, entry["name"])
        if any(_has_admitted_group(directory) for directory in (results, *results.parent.glob(f"{results.name}{HISTORY_SEPARATOR}*"))):
            return entry
    return None


def write_missing_summary(results: Path, kind: str, steps: int, group_size: int) -> bool:
    """组都评完了却没有汇总（最后一组落盘之后、写汇总之前被杀）：从组的结果补写汇总，不重打组。补写了返回 True。"""
    if (results / SUMMARY).exists() or not (results / GROUPS).is_dir() or owed_groups(results, kind, steps, group_size):
        return False
    write_json(results / SUMMARY, summarize(results, kind, steps, recorded_group_size(results) or group_size))
    return True


def write_missing_summaries(out: Path, index: dict, group_size: int) -> None:
    """训练命令自动评的各份评测检查点里，评完了却没有汇总的，补写汇总。"""
    for entry in _evaluated_automatically(index):
        write_missing_summary(results_directory(out, entry["name"]), entry["run_kind"], entry["simulation_steps"], group_size)


def tally(runs: list[dict]) -> dict:
    """一池一个进阶上的五个量（通关、进第二幕、进第三幕、打到最终 Boss、到达层数），以及宿主崩溃和触顶的局数。
    崩溃和触顶都计为输。"""
    count = len(runs)
    victories = sum(run["end_reason"] == "victory" for run in runs)

    def share(key: str) -> float | None:
        return sum(bool(run[key]) for run in runs) / count if count else None

    return {
        "runs": count,
        "victories": victories,
        "win_rate": victories / count if count else None,
        "second_act_share": share("entered_second_act"),
        "third_act_share": share("entered_third_act"),
        "final_boss_share": share("reached_final_boss"),
        "mean_total_floor": sum(run["total_floor"] for run in runs) / count if count else None,
        "host_crashes": sum(run["end_reason"] == END_HOST_CRASH for run in runs),
        "step_limit_runs": sum(run["end_reason"] == "step_limit" for run in runs),
    }


def wall_seconds(groups: list[dict]) -> float:
    """这些组从开评到评完占的墙钟秒：同时在评的组重叠的那段只算一次。"""
    total, reached = 0.0, float("-inf")
    for start, end in sorted((group["started_at"], group["started_at"] + group["seconds"]) for group in groups):
        if end > reached:
            total += end - max(start, reached)
            reached = end
    return total


def summarize(results: Path, kind: str, steps: int, group_size: int) -> dict:
    """一个评测点的汇总：每个池每个进阶的五个量，评测走的模拟步和用的墙钟秒，放行线和读数落在哪一侧。只读已评完的组；
    complete 说明是不是全都评完了。"""
    pools: dict[str, dict] = {}
    complete = True
    every: list[dict] = []
    for pool, count in evaluation_pools(kind, steps):
        by_ascension = {}
        for ascension in ASCENSIONS:
            groups = [read_group(results, Group(pool, ascension, index, group_size)) for index in range(count // group_size)]
            done = [group for group in groups if group is not None]
            every += done
            complete &= len(done) == len(groups)
            by_ascension[ascension_key(ascension)] = {
                **tally([run for group in done for run in group["runs"]]),
                "seeds": count,
                "groups": len(groups),
                "groups_done": len(done),
                "evaluation_steps": sum(group["evaluation_steps"] for group in done),
                "seconds": wall_seconds(done),
                "attention_count_max": max((group["attention_count_max"] for group in done), default=None),
            }
        pools[pool] = by_ascension
    summary = {
        "run_kind": kind,
        "simulation_steps": steps,
        "group_size": group_size,
        "complete": complete,
        "evaluation_steps": sum(group["evaluation_steps"] for group in every),
        "seconds": wall_seconds(every),
        "pools": pools,
    }
    line = release_line(kind, steps)
    if line is not None:
        reading = pools[RELEASE_POOL][ascension_key(RELEASE_ASCENSION)]
        passed = None
        if reading["groups_done"] == reading["groups"]:
            passed = Fraction(reading["victories"], reading["runs"]) >= line
        summary["release"] = {
            "stage": FINAL_STAGE_ENDS.index(steps) + 1,
            "line": float(line),
            "win_rate": reading["win_rate"],
            "passed": passed,
            "decides_next_stage": steps != FINAL_STAGE_ENDS[-1],
        }
    return summary


def final_stage_block(out: Path, index: dict, steps: int, group_size: int) -> str | None:
    """最终那一遍走到了累计模拟步 steps：已走到的前三段终点里，有一段的放行评测没评完或者没过，就不跑下一段，返回原因；
    都过了返回 None。第 4 段之后没有下一段，不在这里看。"""
    entries = {entry["simulation_steps"]: entry for entry in index.values() if entry["kind"] == KIND_EVALUATION}
    for stage, end in enumerate(FINAL_STAGE_ENDS[:-1], start=1):
        if steps < end:
            break
        entry = entries.get(end)
        if entry is None:
            return f"第 {stage} 段的终点 {end} 步没有评测检查点"
        results = results_directory(out, entry["name"])
        # 按已评完的组自己的每组局数读：组的序号只在那个每组局数下有意义。
        summary = summarize(results, RUN_FINAL, end, recorded_group_size(results) or group_size)
        release = summary["release"]
        if release["passed"] is None:
            return f"第 {stage} 段的放行评测（{entry['name']}）没评完"
        if not release["passed"]:
            return f"第 {stage} 段的放行评测没过：封存池进阶 10 的胜率 {release['win_rate']:.4f}，低于放行线 {release['line']:.4f}"
    return None
