"""成绩报告：从各遍正式训练的输出目录里的评测结果生成要公开的成绩。

    uv run python -m neowmind.report --manifest <清单.json> --out <目录>

生成四样：每遍一行的成绩表；探索阶段 3 遍对 3 遍的判定和对照组的 8% 线；最终那一遍每个读过封存池的点一行的对照，
带双方点值、差值、条件和选停与重开史；成绩旁的说明，每项带读数和读数的来源。写 <目录>/report.json（键名是英文
snake_case）和 <目录>/report.md（要公开的中文文字）；生成不了时什么都不写，退出码 1。

规矩写在 docs/evaluation-protocol.md 的"成绩报告"一节和 docs/experiment-design.md 的"主指标和判定"一节；改这里要同时
改那两处。这里只读输出目录里的小文件（各遍的说明、训练段的记录、评测的组结果）和对拍的通过记录，不起进程。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from pathlib import Path

from neowmind.candidate import METHOD_ALTERNATIVE, METHOD_CONTROL, METHOD_PREFERRED
from neowmind.checkpoint import KIND_EVALUATION, checkpoint_name
from neowmind.evaluation import (
    ADMITTED_BY,
    ASCENSIONS,
    END_HOST_CRASH,
    EXPLORATION_END,
    FINAL_REPORT_POINT,
    FINAL_STAGE_ENDS,
    RELEASE_ASCENSION,
    RELEASE_LINES,
    RUN_EXPLORATION,
    RUN_FINAL,
    Group,
    evaluation_pools,
    read_group,
    recorded_group_size,
    results_directory,
    wall_seconds,
)
from neowmind.evaluation_pools import DEVELOPMENT, EXPLORATION, SEALED
from neowmind.files import write_atomically, write_json
from neowmind.lockstep_all import SITUATION_LABELS
from neowmind.retention import RUN_DESCRIPTION, read_record, segment_numbers
from neowmind.sampler import RESULT_STOPPED, RESULT_TARGET
from neowmind.training_seeds import LOW_ASCENSION_SHARE

REPORT_FORMAT = 1
REPORT_JSON = "report.json"
REPORT_MARKDOWN = "report.md"

# 三组的英文名，进 report.json 的键和值。
GROUP_CONTROL = "control"  # 对照组
GROUP_CANDIDATE = "candidate"  # 候选做法组
GROUP_FINAL = "final_run"  # 最终那一遍
GROUP_NAMES = {GROUP_CONTROL: "对照组", GROUP_CANDIDATE: "候选做法组", GROUP_FINAL: "最终那一遍"}

# 候选做法的试跑走到了哪里：清单里由作者照实验设计里填好的去向给出。
TRIAL_PREFERRED = "preferred"  # 首选进了 3 对 3
TRIAL_ALTERNATIVE = "alternative"  # 换了备选，备选进了 3 对 3
TRIAL_ALTERNATIVE_UNTRIED = "alternative_untried"  # 信号检查两次的符号翻转检验都没过
TRIAL_ALTERNATIVE_FAILED = "alternative_trial_failed"  # 换了备选，备选的接续试跑和降一档重跑都没过
TRIAL_METHODS = {TRIAL_PREFERRED: METHOD_PREFERRED, TRIAL_ALTERNATIVE: METHOD_ALTERNATIVE}
TRIAL_NOT_ADOPTED = {
    TRIAL_ALTERNATIVE_UNTRIED: "首选未过；备选未试，不采用",
    TRIAL_ALTERNATIVE_FAILED: "首选未过；备选试跑未过，不采用",
}
TRIAL_OUTCOMES = (*TRIAL_METHODS, *TRIAL_NOT_ADOPTED)

# 主指标：6 遍合并的进阶 10 胜率低于这条线时换成进阶 10 的平均到达层数。
METRIC_WIN_RATE = "win_rate"
METRIC_FLOOR = "mean_total_floor"
PRIMARY_WIN_RATE_LINE = Fraction(5, 100)
PRIMARY_ASCENSION = 10
VERDICT_EFFECTIVE, VERDICT_WORSE, VERDICT_NO_DIFFERENCE = "effective", "worse", "no_difference"
VERDICT_WORDS = {VERDICT_EFFECTIVE: "有效", VERDICT_WORSE: "更差", VERDICT_NO_DIFFERENCE: "没量出差别"}
RUNS_PER_GROUP = 3

# 对照组的 8% 线：已跑完各遍对照组终点的开发池前 500 个种子、进阶 10 胜率的平均低于它，停下查程序缺陷。没查到缺陷、
# 探索阶段跑完之后仍低于它时，作者在两条路里选一条，清单的 control_line_choice 给出，写进报告。
CONTROL_LINE = Fraction(8, 100)
CHOICE_FINAL_RUN = "final_run"
CHOICE_REPORT_NOW = "report_now"
CONTROL_LINE_CHOICES = {CHOICE_FINAL_RUN: "照跑最终那一遍", CHOICE_REPORT_NOW: "就此报告"}

# 训练段正常走到目标或停下时，收场记录里一定有走的模拟步、网络决策数和进阶 0 的步数占比；缺了就是读数缺了。别的收场
# 记下了就照算（意外中断的训练段在最后一份检查点之后走的作废了，但走过的步和做过的网络决策照样是实测的比），被杀没留下
# 收场记录的训练段没有这几个数，不算。
NORMAL_RESULTS = (RESULT_TARGET, RESULT_STOPPED)

# 评测模式一开始就写下的记录里，这种收场是还没开评就被拒绝：一局都没打，没读过池。
EVALUATION_REFUSED = "evaluation_refused"
SESSION_PATTERN = "session-*.json"

# 正态分布的 0.975 分位点（名义差值区间），和自由度 4 的 t 分布的 0.975 分位点（两组平均之差的区间）。
Z_975 = 1.959963984540054
T_975_DF4 = 2.7764451051977987


@dataclass(frozen=True)
class Reference:
    """参照曲线上的一点：对方在多少决策处的进阶 10 胜率，读了多少局。数字是作者自报的。"""

    source: str
    decisions: int
    win_rate: Fraction
    games: int


# 每个读封存池的评测点对的参照值。最终那一遍各段的终点对 spire-mentor（拿模拟步直接对它的决策数，ADR 0003）；
# 7.5 亿步那次只报告的评测对 AlphaDefect 在 7.4 亿处的读数。
REFERENCES = {
    FINAL_STAGE_ENDS[0]: Reference("spire-mentor", 500_000_000, Fraction(278, 1000), 1000),
    FINAL_REPORT_POINT: Reference("AlphaDefect", 740_000_000, Fraction(573, 1000), 1000),
    FINAL_STAGE_ENDS[1]: Reference("spire-mentor", 1_000_000_000, Fraction(4945, 10000), 2000),
    FINAL_STAGE_ENDS[2]: Reference("spire-mentor", 2_000_000_000, Fraction(570, 1000), 2000),
    FINAL_STAGE_ENDS[3]: Reference("spire-mentor", 3_000_000_000, Fraction(616, 1000), 2000),
}
SEALED_POINTS = tuple(sorted(REFERENCES))


class ReportError(Exception):
    """报告生成不了：清单不对、某一遍的文件缺了或对不上，或者成绩旁的说明缺读数。"""


# ---- 读输出目录 ----


@dataclass
class Tally:
    """一个池一个进阶上评完的局：五个量的分子，以及崩溃、触顶、溢出和 Crystal Sphere 的次数。宿主崩溃的局没有结局消息，
    溢出帧数和 Crystal Sphere 次数不计它；别的局缺这两项时是 None（读数缺了）。"""

    runs: int = 0
    victories: int = 0
    second_act: int = 0
    third_act: int = 0
    final_boss: int = 0
    floors: int = 0
    host_crashes: int = 0
    step_limit_runs: int = 0
    overflow_frames: int | None = 0
    overflow_runs: int | None = 0
    crystal_sphere_encounters: int | None = 0

    def add_run(self, run: dict) -> None:
        self.runs += 1
        self.victories += run["end_reason"] == "victory"
        self.second_act += bool(run["entered_second_act"])
        self.third_act += bool(run["entered_third_act"])
        self.final_boss += bool(run["reached_final_boss"])
        self.floors += run["total_floor"]
        self.host_crashes += run["end_reason"] == END_HOST_CRASH
        self.step_limit_runs += run["end_reason"] == "step_limit"
        if run["end_reason"] == END_HOST_CRASH:
            return
        overflow, crystal = run.get("overflow_frames"), run.get("crystal_sphere_encounters")
        self.overflow_frames = None if overflow is None or self.overflow_frames is None else self.overflow_frames + overflow
        self.overflow_runs = None if overflow is None or self.overflow_runs is None else self.overflow_runs + (overflow > 0)
        self.crystal_sphere_encounters = None if crystal is None or self.crystal_sphere_encounters is None else self.crystal_sphere_encounters + crystal

    def add(self, other: Tally) -> None:
        for name in ("runs", "victories", "second_act", "third_act", "final_boss", "floors", "host_crashes", "step_limit_runs"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        for name in ("overflow_frames", "overflow_runs", "crystal_sphere_encounters"):
            mine, theirs = getattr(self, name), getattr(other, name)
            setattr(self, name, None if mine is None or theirs is None else mine + theirs)

    @property
    def win_rate(self) -> Fraction:
        return Fraction(self.victories, self.runs)

    @property
    def mean_floor(self) -> Fraction:
        return Fraction(self.floors, self.runs)

    def quantities(self) -> dict:
        return {
            "runs": self.runs,
            "victories": self.victories,
            "win_rate": float(self.win_rate),
            "second_act_share": self.second_act / self.runs,
            "third_act_share": self.third_act / self.runs,
            "final_boss_share": self.final_boss / self.runs,
            "mean_total_floor": float(self.mean_floor),
            "host_crashes": self.host_crashes,
            "step_limit_runs": self.step_limit_runs,
        }


@dataclass
class Point:
    """一遍训练的一个评测点：已评完的组，和评完了的池与进阶的读数。开过评、一组都还没评完的点也在这里，groups_done 是 0。"""

    steps: int
    checkpoint: str
    training_seconds: float | None
    groups: int
    groups_done: int
    tallies: dict[tuple[str, int], Tally]
    evaluation_steps: int
    evaluation_seconds: float
    checkpoints_named: set[str]
    qualifications: set[str]
    unnamed_groups: int  # 评完的组里没有 checkpoint 的
    unadmitted_groups: int  # 评完的组里没有放行它的通过记录的

    @property
    def complete(self) -> bool:
        return self.groups_done == self.groups

    def has(self, pool: str, ascension: int) -> bool:
        """这个池这个进阶的组都评完了。"""
        return (pool, ascension) in self.tallies

    def reading(self, pool: str, ascension: int) -> Tally:
        return self.tallies[(pool, ascension)]


@dataclass
class Run:
    """清单里的一遍：它的说明、各训练段的记录和读过池的评测点。"""

    group: str
    order: int
    stream: str
    method: str
    run_kind: str
    void: dict | None
    has_void_field: bool
    latest: dict | None
    segments: list[dict]
    forked_from: dict | None = None  # 最终那一遍接的是哪一遍的哪份检查点（说明 run.json 的 forked_from）；从零起是 None
    points: dict[int, Point] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{GROUP_NAMES[self.group]}第 {self.order} 遍"

    def _counted(self, keys: tuple[str, ...], upto: int | None = None) -> list[dict] | None:
        """记下了 keys 这几个数的训练段（收场时累计模拟步不超过 upto）；正常收场的训练段缺了其中一个时是 None。"""
        counted = []
        for record in self.segments:
            if upto is not None and (record.get("simulation_steps") is None or record["simulation_steps"] > upto):
                continue
            if all(record.get(key) is not None for key in keys):
                counted.append(record)
            elif record.get("result") in NORMAL_RESULTS:
                return None
        return counted

    def steps_per_decision(self, upto: int) -> Fraction | None:
        """到累计模拟步 upto 为止实测的模拟步与网络决策数之比：各训练段走的模拟步之和除以写进批位的网络决策数之和。
        停下时丢掉的那一批里的行已经算在写进批位的里面，不再加；各台宿主待定的那一行（每个训练段至多宿主数那么多）
        不在里面。读不出时是 None。"""
        counted = self._counted(("segment_steps", "network_decisions"), upto)
        if counted is None:
            return None
        steps = sum(record["segment_steps"] for record in counted)
        decisions = sum(record["network_decisions"] for record in counted)
        return Fraction(steps, decisions) if steps and decisions else None

    def low_ascension_step_share(self) -> float | None:
        """各训练段里进阶 0 的局占的模拟步比例，按各段走的模拟步加权。读不出时是 None。"""
        counted = self._counted(("segment_steps", "low_ascension_step_share"))
        steps = sum(record["segment_steps"] for record in counted or [])
        return None if not steps else sum(record["low_ascension_step_share"] * record["segment_steps"] for record in counted) / steps

    def host_commits(self) -> set[str] | None:
        """各训练段用的宿主构建的 commit；有训练段读不出时是 None。被杀、没留下这一项的训练段不算。"""
        commits = set()
        for record in self.segments:
            build = record.get("host_build")
            if build and build.get("commit"):
                commits.add(build["commit"])
            elif record.get("result") in NORMAL_RESULTS:
                return None
        return commits or None


def _started_size(results: Path) -> int | None:
    """一组都还没评完的评测点：开过评、没被拒绝的那次评测模式的每组局数；没开过评时是 None。"""
    for path in sorted(results.glob(SESSION_PATTERN)):
        try:
            session = json.loads(path.read_text(encoding="utf-8"))
            if session.get("result") != EVALUATION_REFUSED:
                return int(session["settings"]["group_size"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise ReportError(f"读不了评测模式的记录 {path.name}：{error}") from error
    return None


def _directory_identity(path: Path) -> tuple[int, int] | None:
    try:
        status = path.stat()
    except FileNotFoundError:
        return None
    return status.st_dev, status.st_ino


def _read_point(directory: Path, run_kind: str, entry: dict) -> Point | None:
    """评测检查点 entry 上已评完的组。一组都还没评完、也没开过评时是 None（没读过任何池）。读的时候结果目录换了一份（重评
    evaluate --again 把它移走、换上新的）抛 ReportError：一个点的读数只出自同一份结果。"""
    results = results_directory(directory, entry["name"])
    identity = _directory_identity(results)
    point = _read_groups(results, run_kind, entry)
    if _directory_identity(results) != identity:
        raise ReportError(f"{entry['name']} 的评测结果在读的时候换了一份（重评）：等重评停下再生成报告")
    return point


def _read_groups(results: Path, run_kind: str, entry: dict) -> Point | None:
    size = recorded_group_size(results) or _started_size(results)
    if size is None:
        return None
    tallies: dict[tuple[str, int], Tally] = {}
    groups = done = evaluation_steps = 0
    found_groups: list[dict] = []
    for pool, count in evaluation_pools(run_kind, entry["simulation_steps"]):
        for ascension in ASCENSIONS:
            members = [Group(pool, ascension, index, size) for index in range(count // size)]
            present = [(member, group) for member in members if (group := read_group(results, member)) is not None]
            groups += len(members)
            done += len(present)
            # 评完的组每一组都要读得出：这一对池和进阶还没评完，它的组也照样核对。
            tally = Tally()
            for member, group in present:
                try:
                    for run in group["runs"]:
                        tally.add_run(run)
                    evaluation_steps += group["evaluation_steps"]
                except (KeyError, TypeError) as error:
                    raise ReportError(f"{entry['name']} 的评测组结果 {member.name}.json 读不出每局的结局或评测走的模拟步：缺 {error}") from error
                found_groups.append(group)
            if len(present) == len(members):
                tallies[(pool, ascension)] = tally
    try:
        seconds = wall_seconds(found_groups)
    except (KeyError, TypeError) as error:
        raise ReportError(f"{entry['name']} 的评测组结果读不出评测用的墙钟：缺 {error}") from error
    return Point(
        steps=entry["simulation_steps"],
        checkpoint=entry["name"],
        training_seconds=entry.get("training_seconds"),
        groups=groups,
        groups_done=done,
        tallies=tallies,
        evaluation_steps=evaluation_steps,
        evaluation_seconds=seconds,
        checkpoints_named={group["checkpoint"] for group in found_groups if group.get("checkpoint")},
        qualifications={group[ADMITTED_BY] for group in found_groups if group.get(ADMITTED_BY)},
        unnamed_groups=sum(not group.get("checkpoint") for group in found_groups),
        unadmitted_groups=sum(not group.get(ADMITTED_BY) for group in found_groups),
    )


def _group_of(label: str, run_kind: str, method: str) -> str:
    if run_kind == RUN_FINAL:
        return GROUP_FINAL
    if run_kind == RUN_EXPLORATION:
        return GROUP_CONTROL if method == METHOD_CONTROL else GROUP_CANDIDATE
    raise ReportError(f"{label}：成绩只报告正式训练（探索阶段的一遍和最终那一遍），这一遍的运行类型是 {run_kind!r}")


def load_runs(base: Path, labels: list[str]) -> list[Run]:
    """清单里的各遍，按清单的先后；同一组里的第几遍按它在清单里的先后数。"""
    runs: list[Run] = []
    orders: dict[str, int] = {}
    streams: dict[str, str] = {}
    for label in labels:
        directory = base / label
        try:
            description = json.loads((directory / RUN_DESCRIPTION).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ReportError(f"{label}：读不了这一遍的说明 {RUN_DESCRIPTION}：{error}") from error
        stream, run_kind, method = description.get("stream"), description.get("run_kind"), description.get("method")
        group = _group_of(label, run_kind, method)
        if stream in streams:
            raise ReportError(f"{label} 和 {streams[stream]} 的流名都是 {stream!r}：清单里一遍只能列一次")
        streams[stream] = label
        orders[group] = orders.get(group, 0) + 1
        run = Run(
            group=group,
            order=orders[group],
            stream=stream,
            method=method,
            run_kind=run_kind,
            void=description.get("void"),
            has_void_field="void" in description,
            latest=description.get("latest_checkpoint"),
            segments=[record for number in segment_numbers(directory) if (record := read_record(directory, number)) is not None],
            forked_from=description.get("forked_from"),
        )
        for entry in description.get("evaluation_checkpoints", []):
            point = _read_point(directory, run_kind, entry)
            if point is not None:
                run.points[entry["simulation_steps"]] = point
        runs.append(run)
    return runs


# ---- 数字的写法 ----


def _exact(value: Fraction | int | float) -> Fraction:
    """报告里的 float（JSON 里的数）换回它表示的那个分数，按分数写出来。"""
    return Fraction(value).limit_denominator(10**6) if isinstance(value, float) else Fraction(value)


def _number(value: Fraction | int | float, places: int = 3, minimum: int = 1) -> str:
    """四舍五入到 places 位小数，去掉末尾的 0，至少留 minimum 位。负数用 "−"。"""
    value = _exact(value)
    rounded = math.floor(abs(value) * 10**places + Fraction(1, 2))
    whole, part = divmod(rounded, 10**places)
    digits = f"{part:0{places}d}".rstrip("0").ljust(minimum, "0") if places else ""
    return ("−" if value < 0 and rounded else "") + f"{whole:,}" + (f".{digits}" if digits else "")


def _percent(rate: Fraction | float) -> str:
    return f"{_number(_exact(rate) * 100)}%"


def _steps(steps: int | Fraction) -> str:
    """模拟步按亿写：5 亿、7.5 亿、4.3 亿。"""
    return f"{_number(Fraction(steps) / 10**8, places=2, minimum=0)} 亿"


def _signed(value: float, places: int = 1) -> str:
    return f"{value:+.{places}f}".replace("-", "−")


def _interval(bounds: tuple[float, float], places: int = 1) -> str:
    return f"[{_signed(bounds[0], places)}, {_signed(bounds[1], places)}]"


def _hours(seconds: float | None) -> str:
    return "—" if seconds is None else _number(Fraction(seconds) / 3600, places=1)


def _one_line(text: str) -> str:
    """作者写的一段（例如作废的原因）放进一句话里：换行和连着的空白合成一个空格。"""
    return " ".join(text.split())


def _cell(text: str) -> str:
    """放进 Markdown 表格的一格：一行，竖线转义。"""
    return _one_line(text).replace("|", "\\|")


# ---- 读过封存池的点 ----


def nominal_interval(victories: int, runs: int, reference: Reference) -> tuple[float, float]:
    """差值（本项目减参照值，单位：点）的名义 95% 区间：两边当成互不相关的两个样本，各按二项比例的正态近似算方差。"""
    ours = victories / runs
    theirs = float(reference.win_rate)
    half = Z_975 * math.sqrt(ours * (1 - ours) / runs + theirs * (1 - theirs) / reference.games) * 100
    difference = (ours - theirs) * 100
    return difference - half, difference + half


def point_sentence(victories: int, runs: int, reference: Reference, passed: bool | None) -> str:
    """一个读过封存池的点上要写的那句话。只说这一点的观测读数比参照值高或低多少；passed 不是 None 时接着写"过了放行线"或
    "没过放行线"（前三段的终点才给：第 4 段之后没有下一段，7.5 亿步那次没有放行线）；名义区间跨 0 只写"未分出高低"。"""
    difference = Fraction(victories * 100, runs) - reference.win_rate * 100
    if difference > 0:
        head = f"这一点的读数高过参照值 {_number(difference)} 点"
    elif difference < 0:
        head = f"这一点的读数低于参照值 {_number(-difference)} 点"
    else:
        head = "这一点的读数和参照值相同（差 0 点）"
    parts = [head]
    if passed is not None:
        parts.append("过了放行线" if passed else "没过放行线")
    low, high = nominal_interval(victories, runs, reference)
    if low <= 0 <= high:
        parts.append("名义区间跨 0，这一点和参照值未分出高低")
    return "；".join(parts)


def _stage(steps: int) -> int | None:
    return FINAL_STAGE_ENDS.index(steps) + 1 if steps in FINAL_STAGE_ENDS else None


def _released(point: Point | None) -> bool:
    """这一点的放行读数（封存池进阶 10）评完了。"""
    return point is not None and point.has(SEALED, RELEASE_ASCENSION)


def _passed(point: Point, stage: int) -> bool:
    return point.reading(SEALED, RELEASE_ASCENSION).win_rate >= RELEASE_LINES[stage - 1]


def _reads_sealed(run: Run) -> bool:
    return any(steps in run.points for steps in SEALED_POINTS)


def final_status(run: Run) -> str:
    """最终那一遍的一遍停在了哪里，作废了的另写原因。"""
    text = None
    last = None
    for stage, end in enumerate(FINAL_STAGE_ENDS, start=1):
        point = run.points.get(end)
        if not _released(point):
            break
        if stage == len(FINAL_STAGE_ENDS):
            text = f"走完了第 {stage} 段（{_steps(end)}）"
        elif not _passed(point, stage):
            text = f"停在第 {stage} 段（{_steps(end)}），没过放行线"
            break
        last = stage
    if text is None:
        text = "还没有评完的放行评测" if last is None else f"评完的放行评测到第 {last} 段（{_steps(FINAL_STAGE_ENDS[last - 1])}），都过了放行线"
    if run.void:
        text += f"；这一遍作废，原因：{_one_line(run.void['reason'])}"
    return text


def _history(final_runs: list[Run], run: Run, steps: int) -> list[str]:
    """这一点之前的选停和重开史：之前各遍停在哪、有没有作废；这一遍之前各段过没过放行线；这一遍停在哪；封存池被几遍训练
    读过（只数真读过封存池的遍）。"""
    position = final_runs.index(run)
    lines = [f"{earlier.name}（流名 {earlier.stream}）：{final_status(earlier)}" for earlier in final_runs[:position]]
    for stage, end in enumerate(FINAL_STAGE_ENDS, start=1):
        point = run.points.get(end)
        if end >= steps or not _released(point):
            break
        rate = point.reading(SEALED, RELEASE_ASCENSION).win_rate
        verdict = "过了放行线" if _passed(point, stage) else "没过放行线"
        lines.append(f"这一遍第 {stage} 段（{_steps(end)}）：读数 {_percent(rate)}，{verdict} {_percent(RELEASE_LINES[stage - 1])}")
    lines.append(f"这一遍：{final_status(run)}")
    reads = sum(_reads_sealed(earlier) for earlier in final_runs[: position + 1])
    lines.append(f"封存池到这一点为止被 {reads} 遍训练读过")
    return lines


def sealed_rows(final_runs: list[Run], missing: list[str]) -> list[dict]:
    """每个读过封存池的点一行：各段的放行评测、7.5 亿步那次只报告的评测、作废那一遍的各段；开过评还没评完的点也列。"""
    rows = []
    for run in final_runs:
        for steps in SEALED_POINTS:
            point = run.points.get(steps)
            if point is None:
                continue
            stage = _stage(steps)
            ratio = run.steps_per_decision(steps)
            if ratio is None:
                missing.append(f"2:{run.name} 到 {_steps(steps)} 的训练段记录里读不出模拟步和网络决策数")
            reference = REFERENCES[steps]
            row: dict = {
                "group": run.group,
                "order": run.order,
                "stream": run.stream,
                "void": run.void,
                "stage": stage,
                "report_only": stage is None,
                "simulation_steps": steps,
                "steps_per_network_decision": None if ratio is None else float(ratio),
                "network_decision_position": None if ratio is None else round(steps / ratio),
                "checkpoint": point.checkpoint,
                "weights": "averaged",
                "complete": point.complete,
                "sealed_complete": _released(point),
                "groups": point.groups,
                "groups_done": point.groups_done,
                "reference_curve": {
                    "source": reference.source,
                    "decisions": reference.decisions,
                    "win_rate": float(reference.win_rate),
                    "games": reference.games,
                },
                "history": _history(final_runs, run, steps),
            }
            if _released(point):
                reading = point.reading(SEALED, RELEASE_ASCENSION)
                passed = None if stage is None else _passed(point, stage)
                difference = Fraction(reading.victories * 100, reading.runs) - reference.win_rate * 100
                decides = stage is not None and stage < len(FINAL_STAGE_ENDS)
                sentence = point_sentence(reading.victories, reading.runs, reference, passed if decides else None)
                if not point.complete:
                    sentence += f"（这个评测点还有别的组没评完：评完 {point.groups_done} 组，共 {point.groups} 组）"
                row.update(
                    {
                        "victories": reading.victories,
                        "runs": reading.runs,
                        "win_rate": float(reading.win_rate),
                        "difference_points": float(difference),
                        "nominal_interval_points": list(nominal_interval(reading.victories, reading.runs, reference)),
                        "release": None
                        if stage is None
                        else {"line": float(RELEASE_LINES[stage - 1]), "passed": passed, "decides_next_stage": decides},
                        "sentence": sentence,
                    }
                )
            else:
                row["sentence"] = f"这一点的封存池评测开了评、没评完：评完 {point.groups_done} 组，共 {point.groups} 组"
            rows.append(row)
    return rows


# ---- 成绩表 ----


def _table_point(run: Run) -> tuple[Point | None, str]:
    """成绩表里这一遍取哪个评测点、哪个池：探索阶段的一遍取终点的探索池；最终那一遍取放行读数评完了的最后一段终点的
    封存池。这个池进阶 10 评完了就有读数；进阶 0 还欠着时那一格空着。"""
    pool = SEALED if run.group == GROUP_FINAL else EXPLORATION
    ends = FINAL_STAGE_ENDS if run.group == GROUP_FINAL else (EXPLORATION_END,)
    done = [run.points[end] for end in ends if end in run.points and run.points[end].has(pool, PRIMARY_ASCENSION)]
    return (done[-1] if done else None), pool


def results_table(runs: list[Run], missing: list[str]) -> list[dict]:
    rows = []
    for run in runs:
        point, pool = _table_point(run)
        row: dict = {"group": run.group, "order": run.order, "stream": run.stream, "method": run.method, "void": run.void, "pool": pool}
        if point is None:
            latest = run.latest or {}
            row.update({"evaluated": False, "simulation_steps": latest.get("simulation_steps"), "training_seconds": latest.get("training_seconds")})
        else:
            ratio = run.steps_per_decision(point.steps)
            if ratio is None:
                missing.append(f"2:{run.name} 到 {_steps(point.steps)} 的训练段记录里读不出模拟步和网络决策数")
            row.update(
                {
                    "evaluated": True,
                    "point_complete": point.complete,
                    "checkpoint": point.checkpoint,
                    "simulation_steps": point.steps,
                    "network_decision_position": None if ratio is None else round(point.steps / ratio),
                    "training_seconds": point.training_seconds,
                    "ascensions": {
                        f"ascension_{ascension}": point.reading(pool, ascension).quantities() if point.has(pool, ascension) else None for ascension in ASCENSIONS
                    },
                    "evaluation_steps": point.evaluation_steps,
                    "evaluation_seconds": point.evaluation_seconds,
                }
            )
        rows.append(row)
    return rows


# ---- 探索阶段 ----


def _primary(run: Run, metric: str) -> Fraction:
    reading = run.points[EXPLORATION_END].reading(EXPLORATION, PRIMARY_ASCENSION)
    return reading.win_rate if metric == METRIC_WIN_RATE else reading.mean_floor


def _finished(run: Run, pool: str = EXPLORATION) -> bool:
    """没作废、终点上这个池的进阶 10 评完了的遍。"""
    point = run.points.get(EXPLORATION_END)
    return not run.void and point is not None and point.has(pool, PRIMARY_ASCENSION)


def judgment(control: list[Run], candidate: list[Run]) -> dict:
    """有效的 3 遍对 3 遍的判定。一遍是一个样本：候选做法 3 遍全都严格高过对照组 3 遍是"有效"，全都严格低于是"更差"，
    交叠或相接是"没量出差别"；组内同分不妨碍判定。两组平均的差和它的区间只作说明。"""
    total = Tally()
    for run in control + candidate:
        total.add(run.points[EXPLORATION_END].reading(EXPLORATION, PRIMARY_ASCENSION))
    metric = METRIC_WIN_RATE if total.win_rate >= PRIMARY_WIN_RATE_LINE else METRIC_FLOOR
    ours = [_primary(run, metric) for run in candidate]
    theirs = [_primary(run, metric) for run in control]
    if min(ours) > max(theirs):
        verdict = VERDICT_EFFECTIVE
    elif max(ours) < min(theirs):
        verdict = VERDICT_WORSE
    else:
        verdict = VERDICT_NO_DIFFERENCE
    scale = 100 if metric == METRIC_WIN_RATE else 1
    mean_ours, mean_theirs = sum(ours) / len(ours), sum(theirs) / len(theirs)
    squares = sum((value - mean_ours) ** 2 for value in ours) + sum((value - mean_theirs) ** 2 for value in theirs)
    pooled = float(squares) / (len(ours) + len(theirs) - 2)
    half = T_975_DF4 * math.sqrt(pooled * (1 / len(ours) + 1 / len(theirs))) * scale
    difference = float(mean_ours - mean_theirs) * scale
    return {
        "metric": metric,
        "combined_win_rate": float(total.win_rate),
        "control": [float(value) for value in theirs],
        "candidate": [float(value) for value in ours],
        "verdict": verdict,
        "carried_into_final_run": verdict == VERDICT_EFFECTIVE,
        "mean_difference": difference,
        "mean_difference_interval": [difference - half, difference + half],
    }


def verdict_phrase(verdict: str, metric: str) -> str:
    return VERDICT_WORDS[verdict] if metric == METRIC_WIN_RATE else f"进阶 10 平均到达层数上{VERDICT_WORDS[verdict]}"


def control_line(control: list[Run]) -> dict | None:
    """对照组的 8% 线：已跑完的各遍对照组终点的开发池前 500 个种子、进阶 10 胜率的平均。还没有跑完的对照组时是 None。"""
    done = [run for run in control if _finished(run, DEVELOPMENT)]
    if not done:
        return None
    rates = [run.points[EXPLORATION_END].reading(DEVELOPMENT, PRIMARY_ASCENSION).win_rate for run in done]
    mean = sum(rates) / len(rates)
    stop = mean < CONTROL_LINE
    verdict = "低于 8%：停下查程序缺陷，取法不改" if stop else "没有低于 8%"
    return {
        "runs": len(done),
        "win_rates": [float(rate) for rate in rates],
        "mean": float(mean),
        "line": float(CONTROL_LINE),
        "stop_to_look_for_defects": stop,
        "statement": f"对照组已跑完的 {len(done)} 遍，终点开发池前 500 个种子上进阶 10 胜率的平均是 {_percent(mean)}，{verdict}",
    }


def exploration(runs: list[Run], trial: str | None, choice: str | None = None) -> dict | None:
    control = [run for run in runs if run.group == GROUP_CONTROL]
    candidate = [run for run in runs if run.group == GROUP_CANDIDATE]
    if not control and not candidate:
        if choice is not None:
            raise ReportError("清单里没有探索阶段的遍，不该给 control_line_choice")
        return None
    if trial not in TRIAL_OUTCOMES:
        raise ReportError(f"清单里有探索阶段的遍，candidate_trial 要是 {', '.join(TRIAL_OUTCOMES)} 之一，现在是 {trial!r}")
    if trial in TRIAL_NOT_ADOPTED and candidate:
        raise ReportError(f"候选做法的试跑去向是 {trial}（不跑候选做法组），清单里却有候选做法组的遍：{', '.join(run.stream for run in candidate)}")
    if trial in TRIAL_METHODS:
        wrong = [run.stream for run in candidate if run.method != TRIAL_METHODS[trial]]
        if wrong:
            raise ReportError(f"候选做法的试跑去向是 {trial}，候选做法组要用 {TRIAL_METHODS[trial]}，这几遍不是：{', '.join(wrong)}")
    valid = {group: [run for run in members if _finished(run)] for group, members in ((GROUP_CONTROL, control), (GROUP_CANDIDATE, candidate))}
    for group, members in valid.items():
        if len(members) > RUNS_PER_GROUP:
            raise ReportError(f"{GROUP_NAMES[group]}没作废、跑完了的有 {len(members)} 遍，多于 {RUNS_PER_GROUP} 遍：作废的遍要在它的说明里标明")
    readers = [run for run in control + candidate if EXPLORATION_END in run.points]
    section: dict = {
        "candidate_trial": trial,
        "judgment": None,
        "voided_runs": [
            {"group": run.group, "order": run.order, "stream": run.stream, "void": run.void}
            | (
                {"primary_readings": run.points[EXPLORATION_END].reading(EXPLORATION, PRIMARY_ASCENSION).quantities()}
                if EXPLORATION_END in run.points and run.points[EXPLORATION_END].has(EXPLORATION, PRIMARY_ASCENSION)
                else {}
            )
            for run in control + candidate
            if run.void
        ],
        # 读过探索池的遍（终点开过评的）和其中作废的：作废的遍读过、没作废的遍也读过时，探索池被重读过。
        "exploration_pool_reads": {
            "runs": len(readers),
            "voided": sum(bool(run.void) for run in readers),
            "reread": any(run.void for run in readers) and not all(run.void for run in readers),
        },
        "control_line": control_line(control),
    }
    finished = len(valid[GROUP_CONTROL]) == RUNS_PER_GROUP and (trial in TRIAL_NOT_ADOPTED or len(valid[GROUP_CANDIDATE]) == RUNS_PER_GROUP)
    record_choice(section["control_line"], finished, choice)
    if trial in TRIAL_NOT_ADOPTED:
        section["statement"] = TRIAL_NOT_ADOPTED[trial]
        section["note"] = "没跑候选做法组：只有对照组的遍，不产出 3 遍对 3 遍的判定，最终那一遍不带候选做法"
        return section
    if len(valid[GROUP_CONTROL]) < RUNS_PER_GROUP or len(valid[GROUP_CANDIDATE]) < RUNS_PER_GROUP:
        section["statement"] = (
            f"探索阶段还没跑完：没作废、跑完了的对照组 {len(valid[GROUP_CONTROL])} 遍、候选做法组 {len(valid[GROUP_CANDIDATE])} 遍，还没有判定"
        )
        return section
    result = judgment(valid[GROUP_CONTROL], valid[GROUP_CANDIDATE])
    section["judgment"] = result
    phrase = verdict_phrase(result["verdict"], result["metric"])
    section["statement"] = phrase if trial == TRIAL_PREFERRED else f"首选未过；备选{phrase}"
    if result["metric"] == METRIC_FLOOR:
        section["note"] = (
            f"6 遍合并的进阶 10 胜率是 {_percent(result['combined_win_rate'])}，低于 5%，主指标换成探索池上进阶 10 的平均到达层数；"
            "这个结论只说到达层数，不说、也不暗示胜率提高"
        )
    return section


def record_choice(line: dict | None, finished: bool, choice: str | None) -> None:
    """探索阶段跑完之后对照组的平均仍低于 8% 时，作者在"照跑最终那一遍"和"就此报告"里选的那条写进 8% 线那一句；
    这时清单里非给不可，别的时候不收。"""
    required = finished and line is not None and line["stop_to_look_for_defects"]
    if not required:
        if choice is not None:
            raise ReportError("control_line_choice 只在探索阶段跑完之后对照组的平均仍低于 8% 时给，这批成绩不是这样")
        if line is not None:
            line["choice"] = None
        return
    if choice not in CONTROL_LINE_CHOICES:
        raise ReportError(
            "探索阶段跑完之后对照组的平均仍低于 8%：清单里的 control_line_choice 要写作者选了哪条，"
            f"{'、'.join(f'{key}（{words}）' for key, words in CONTROL_LINE_CHOICES.items())}，现在是 {choice!r}"
        )
    line["choice"] = choice
    line["statement"] += f"；探索阶段跑完之后仍低于 8%，作者选了\"{CONTROL_LINE_CHOICES[choice]}\""


def check_final_method(section: dict | None, final_runs: list[Run]) -> None:
    """最终那一遍的组别要照探索阶段的判定：判"有效"才带候选做法（用候选做法组的组别），否则用对照组的做法。清单里没有
    探索阶段的遍时不核对；作废的那一遍不核对（探索阶段跟着重来时判定可能变了，它照它当时的判定起）。"""
    if section is None or not final_runs:
        return
    trial = section["candidate_trial"]
    if trial in TRIAL_METHODS:
        if section["judgment"] is None:
            raise ReportError("清单里有最终那一遍，探索阶段却还没有判定")
        expected = TRIAL_METHODS[trial] if section["judgment"]["carried_into_final_run"] else METHOD_CONTROL
    else:
        expected = METHOD_CONTROL
    wrong = [f"{run.stream}（{run.method}）" for run in final_runs if not run.void and run.method != expected]
    if wrong:
        raise ReportError(f"照探索阶段的判定，最终那一遍要用 {expected}，这几遍不是：{'、'.join(wrong)}")


def _secondary(metric: str) -> str:
    return METRIC_FLOOR if metric == METRIC_WIN_RATE else METRIC_WIN_RATE


def final_source(section: dict | None, runs: list[Run]) -> tuple[Run, str, list[Run]] | None:
    """照 ADR 0021 该接的那一遍：探索阶段带进最终那一遍的那一组（判"有效"是候选做法组，否则对照组）里没作废、跑完了的
    各遍，主指标最高的一遍；并列比进阶 10 的另一个量，再并列取流名排在前面的。返回那一遍、主指标和那一组的各遍；
    探索阶段还挑不出来时是 None。"""
    if section is None:
        return None
    result = section["judgment"]
    carried = result is not None and result["carried_into_final_run"]
    group = GROUP_CANDIDATE if carried else GROUP_CONTROL
    members = [run for run in runs if run.group == group and _finished(run)]
    if len(members) < RUNS_PER_GROUP or (section["candidate_trial"] in TRIAL_METHODS and result is None):
        return None
    if result is not None:
        metric = result["metric"]
    else:
        # 没跑候选做法组：只有对照组 3 遍，主指标按这 3 遍合并的胜率定（实验设计"主指标和判定"）。
        total = Tally()
        for run in members:
            total.add(run.points[EXPLORATION_END].reading(EXPLORATION, PRIMARY_ASCENSION))
        metric = METRIC_WIN_RATE if total.win_rate >= PRIMARY_WIN_RATE_LINE else METRIC_FLOOR
    chosen = min(members, key=lambda run: (-_primary(run, metric), -_primary(run, _secondary(metric)), run.stream))
    return chosen, metric, members


def _void_time(void: dict) -> float | None:
    """作废标记写下的时刻（retention annotate --void 记的 ISO 时刻），读不出时是 None。"""
    try:
        return datetime.fromisoformat(void["at"]).timestamp()
    except (KeyError, TypeError, ValueError):
        return None


def check_final_source(section: dict | None, runs: list[Run], final_runs: list[Run]) -> str | None:
    """最终那一遍的起点合不合 ADR 0021，返回第 12 项的读数。第一遍接探索阶段一遍终点的评测检查点，清单里有探索阶段的遍
    时那一遍要是照规则挑出的；作废之后最多重来 1 次，接同一份或者从零起。对不上时抛 ReportError。清单里没有最终那一遍
    时返回说明；没有探索阶段的遍时照 forked_from 写读数，不核对挑的是哪一遍（同 check_final_method）；接的那一遍后来
    作废了时不再按现在的读数核对挑选；带进去的那一组还不全、挑不出来时是 None（缺读数）。"""
    if not final_runs:
        return "这批成绩里没有最终那一遍"
    if len(final_runs) > 2:
        raise ReportError(f"最终那一遍有 {len(final_runs)} 遍：作废之后最多重来 1 次")
    first, rerun = final_runs[0], (final_runs[1] if len(final_runs) == 2 else None)
    if rerun is not None and not first.void:
        raise ReportError(f"{first.name}没作废，不能另有{rerun.name}：最终那一遍只在作废之后重来")
    forked = first.forked_from
    if forked is None:
        raise ReportError(f"{first.name}（流名 {first.stream}）是从零起的：照 ADR 0021，最终那一遍接探索阶段挑出的那一遍，只有作废之后重来的那一遍可以从零起")
    sequence = forked.get("sequence")
    name = checkpoint_name(sequence, KIND_EVALUATION) if isinstance(sequence, int) else None
    origin = next((run for run in runs if run.group != GROUP_FINAL and run.stream == forked.get("stream")), None)
    found = {key: forked.get(key) for key in ("run_kind", "kind", "simulation_steps")}
    endpoint = None if origin is None or EXPLORATION_END not in origin.points else origin.points[EXPLORATION_END].checkpoint
    if found != {"run_kind": RUN_EXPLORATION, "kind": KIND_EVALUATION, "simulation_steps": EXPLORATION_END} or name is None or (origin and name != endpoint):
        raise ReportError(
            f"{first.name}（流名 {first.stream}）接的是 {forked.get('stream')!r} 的第 {sequence} 份检查点（{forked.get('kind')}，"
            f"{forked.get('simulation_steps')} 模拟步，运行类型 {forked.get('run_kind')!r}）：照 ADR 0021 要接探索阶段一遍终点的评测检查点"
        )
    starts = [f"{first.name}接自{origin.name if origin else '探索阶段'}（流名 {forked['stream']}）{_steps(EXPLORATION_END)}模拟步的评测检查点 {name}"]
    if rerun is not None:
        if rerun.forked_from is None:
            starts.append(f"{rerun.name}从零起（作废之后从零重来）")
        elif rerun.forked_from != forked:
            raise ReportError(f"{rerun.name}（流名 {rerun.stream}）接的不是{first.name}接的那一份：作废之后重来，接同一份或者从零起")
        else:
            starts.append(f"{rerun.name}接同一份重来")
    started = "；".join(starts)
    if section is None:
        return f"{started}。清单里没有探索阶段的遍，挑的是不是那一组主指标最高的一遍没有核对"
    if origin is not None and origin.void:
        # 接的那一遍后来作废了（缺陷探索阶段也走过）：当时的挑选没法照现在的读数重算；重来的那一遍要从零起。最终那一遍
        # 开始之前就作废了的那一遍不能接。
        started_at = first.segments[0].get("started_at") if first.segments else None
        voided_at = _void_time(origin.void)
        if not isinstance(started_at, (int, float)) or voided_at is None or voided_at <= started_at:
            raise ReportError(f"{first.name}接的{origin.name}在最终那一遍开始之前就作废了（或者读不出两者的先后）：照 ADR 0021 要接没作废的那一遍")
        if rerun is not None and rerun.forked_from is not None:
            raise ReportError(f"{rerun.name}接的那一遍已经作废：作废之后重来要从零起")
        return f"{started}。{origin.name}在那之后作废了，当时的挑选不再照现在的读数核对"
    source = final_source(section, runs)
    if source is None:
        return None
    chosen, metric, members = source
    if chosen is not origin:
        raise ReportError(
            f"{first.name}（流名 {first.stream}）接的是 {forked.get('stream')!r}；照 ADR 0021 该接 {chosen.stream!r} 终点的评测检查点 {chosen.points[EXPLORATION_END].checkpoint}"
        )
    quantity = "胜率" if metric == METRIC_WIN_RATE else "平均到达层数"

    def value(run: Run) -> str:
        reading = _primary(run, metric)
        return _percent(reading) if metric == METRIC_WIN_RATE else _number(reading, places=2)

    readings = "、".join(f"{run.name}（流名 {run.stream}）{value(run)}" for run in members)
    return f"{started}。挑选时那一组各遍探索池上进阶 10 的{quantity}：{readings}；挑的是最高的一遍（{chosen.name}）"


# ---- 成绩旁的说明 ----

NOTE_TITLES = {
    1: "参照数字的来历",
    2: "横轴口径",
    3: "spire-mentor 曲线的来历",
    4: "评的是哪份权重",
    5: "模型拿到的信息",
    6: "Crystal Sphere",
    7: "评测局里的溢出、崩溃和触顶",
    8: "实机对拍的覆盖面",
    9: "作废的遍",
    10: "可复现的范围",
    11: "训练局的进阶",
    12: "最终那一遍的起点",
}


def _reported_points(runs: list[Run]) -> list[tuple[Run, Point]]:
    """成绩用到的评测点（有评完了的组的）：探索阶段各遍的终点，最终那一遍各个读封存池的点。"""
    chosen = []
    for run in runs:
        steps = SEALED_POINTS if run.group == GROUP_FINAL else (EXPLORATION_END,)
        chosen += [(run, run.points[step]) for step in steps if step in run.points and run.points[step].groups_done]
    return chosen


def _lockstep_record(path: Path) -> dict:
    """读一份对拍的通过记录（neowmind.lockstep_all 写的）。不是通过记录、缺项或类型不对时抛 ValueError。"""
    passed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(passed, dict) or passed.get("check") != "lockstep" or passed.get("passed") is not True:
        raise ValueError("不是一份对拍的通过记录")
    coverage = passed.get("coverage")
    unverified = coverage.get("unverified") if isinstance(coverage, dict) else None
    if not isinstance(passed.get("source_commit"), str) or not passed["source_commit"]:
        raise ValueError("缺 source_commit")
    if not isinstance(passed.get("hard_floor"), dict) or not isinstance(passed["hard_floor"].get("met"), bool):
        raise ValueError("缺 hard_floor.met")
    if not isinstance(passed.get("records"), list) or not all(isinstance(record, dict) and isinstance(record.get("role"), str) for record in passed["records"]):
        raise ValueError("缺 records 或其中的 role")
    for key in ("rooms", "decisions", "situations"):
        if not isinstance(coverage, dict) or not isinstance(coverage.get(key), dict):
            raise ValueError(f"缺 coverage.{key}")
    for key in ("rooms", "occasions", "situations", "unjudged"):
        if not isinstance(unverified, dict) or not isinstance(unverified.get(key), list):
            raise ValueError(f"缺 coverage.unverified.{key}")
    for where, situations in (("coverage.situations", coverage["situations"]), ("coverage.unverified.situations", unverified["situations"]),
                              ("coverage.unverified.unjudged", unverified["unjudged"])):
        unknown = [situation for situation in situations if situation not in SITUATION_LABELS]
        if unknown:
            raise ValueError(f"{where} 里有不认识的情形 {unknown[0]}")
    return passed


def _lockstep_text(passed: dict, users: list[str]) -> str:
    """一份对拍通过记录的读数：比到了哪些，没比到、列为未验证的是哪些。"""
    coverage, unverified = passed["coverage"], passed["coverage"]["unverified"]
    formal = sum(isinstance(record, dict) and record.get("role") == "formal" for record in passed["records"])

    def listed(names: list[str]) -> str:
        return "、".join(names) or "无"

    def counted(counts: dict) -> str:
        return "、".join(f"{name} {count:,}" for name, count in sorted(counts.items()) if count > 0) or "无"

    def situations(names: list[str]) -> list[str]:
        return [SITUATION_LABELS[name] for name in names]

    reached = "、".join(f"{SITUATION_LABELS[name]} {count:,}" for name, count in coverage["situations"].items() if count > 0) or "无"

    decisions = "、".join(f"{room} 的 {label} {count:,}" for room, row in sorted(coverage["decisions"].items()) for label, count in sorted(row.items()) if count > 0)
    return (
        f"宿主 commit {passed['source_commit']}（{'、'.join(users)}）：比了 {len(passed['records'])} 份记录（正式记录 {formal} 份），全部逐点通过；"
        f"硬下限{'达到' if passed['hard_floor']['met'] else '没达到'}。比到的房间：{counted(coverage['rooms'])}；比到的决策：{decisions or '无'}；"
        f"比到的情形：{reached}。未验证：没比到的房间 {listed(unverified['rooms'])}；"
        f"没比到的场合 {listed(unverified['occasions'])}；没走到的情形 {listed(situations(unverified['situations']))}；"
        f"比对程序判断不了、按未验证算的情形 {listed(situations(unverified['unjudged']))}"
    )


def _lockstep_reading(paths: list[Path], runs: list[Run]) -> tuple[str | None, str]:
    """第 8 项的读数：每一遍用的宿主构建的 commit 都要有一份在那个 commit 上重比通过的对拍记录。"""
    if not paths:
        return None, "清单里没有 lockstep_records"
    by_commit: dict[str, dict] = {}
    for path in paths:
        try:
            passed = _lockstep_record(path)
        except (OSError, ValueError) as error:
            return None, f"读不了对拍的通过记录 {path.name}：{error}"
        by_commit[passed["source_commit"]] = passed
    users: dict[str, list[str]] = {}
    for run in runs:
        commits = run.host_commits()
        if commits is None:
            return None, f"{run.name} 的训练段记录里读不出宿主构建的 commit"
        for commit in sorted(commits):
            if commit not in by_commit:
                return None, f"{run.name} 的宿主构建 commit {commit} 没有对应的对拍通过记录"
            users.setdefault(commit, []).append(run.name)
    return "；".join(_lockstep_text(by_commit[commit], names) for commit, names in users.items()), ""


def notes(runs: list[Run], lockstep_records: list[Path], missing: list[str], final_start: str | None = None) -> list[dict]:
    """成绩旁的说明，每项带读数和来源。缺读数的项记进 missing（"项号:原因"）；一处缺了不拿别处的读数补。"""
    points = _reported_points(runs)
    readings: dict[int, str | None] = {}

    def need(item: int, reading: str | None, why: str) -> None:
        readings[item] = reading
        if reading is None:
            missing.append(f"{item}:{why}")

    no_points = "还没有评完的、要报告的评测点"

    references = "；".join(
        f"{reference.source} 在 {_steps(reference.decisions)}决策处 {_percent(reference.win_rate)}（{reference.games:,} 局）"
        for _, reference in sorted(REFERENCES.items())
    )
    need(1, references, "")

    ratios: list[str] | None = []
    for run in [run for run in runs if any(point.tallies for point in run.points.values())]:
        upto = max(step for step, point in run.points.items() if point.tallies)
        ratio = run.steps_per_decision(upto)
        if ratio is None:
            ratios = None
            break
        ratios.append(f"{run.name}（到 {_steps(upto)}）{_number(ratio, places=3)}")
    need(2, None if not ratios else "实测的模拟步 ÷ 网络决策数：" + "；".join(ratios), no_points if ratios == [] else "训练段的记录里读不出模拟步和网络决策数")

    need(3, "作者自述：前 0.8 亿决策由两个旧网络示范，0.8–5 亿带一项逐渐衰减的模仿拉力；1 亿到 7.5 亿的点在 1,000 个开发种子上读，10 亿起在 2,000 个上读", "")

    unnamed = [f"{run.name} 在 {_steps(point.steps)}" for run, point in points if point.unnamed_groups]
    named = sorted({name for _, point in points for name in point.checkpoints_named})
    need(4, None if unnamed or not named else "、".join(named), no_points if not points else f"这几处的评测组结果里没有 checkpoint：{'、'.join(unnamed)}")

    need(5, "不给敌人当前招式的内部编号、下下招的概率、试走一步的后果", "")

    # 第 6、7 项只数评完了的池和进阶的局；用到的点上还没有评完的池和进阶时是缺读数，不写成 0。
    counted = [tally for _, point in points for tally in point.tallies.values()]
    no_counted = "报告用到的评测点上还没有评完的池和进阶"
    total = Tally()
    for tally in counted:
        total.add(tally)
    crashed = "" if not total.host_crashes else f"；宿主崩溃的 {total.host_crashes:,} 局没有结局消息，不计在内"
    crystal = None if not counted or total.crystal_sphere_encounters is None else f"报告用到的评测局里遇到 Crystal Sphere {total.crystal_sphere_encounters:,} 次{crashed}"
    need(6, crystal, no_counted if not counted else "评测局的结局里缺 crystal_sphere_encounters")
    overflow = (
        None
        if not counted or total.overflow_frames is None
        else f"报告用到的评测局共 {total.runs:,} 局：宿主崩溃 {total.host_crashes:,} 局，触到单局步数上限 {total.step_limit_runs:,} 局，都计为输；"
        f"其余 {total.runs - total.host_crashes:,} 局里实体记录或候选动作溢出的帧 {total.overflow_frames:,} 帧（在 {total.overflow_runs:,} 局里）"
        + ("；宿主崩溃的局没有结局消息，溢出帧数不计它" if total.host_crashes else "")
    )
    need(7, overflow, no_counted if not counted else "评测局的结局里缺 overflow_frames")

    lockstep, why = _lockstep_reading(lockstep_records, runs)
    need(8, lockstep, why)

    voided = [run for run in runs if run.void]
    unexplained = [run.name for run in voided if not _one_line(str(run.void.get("reason") or ""))]
    if not all(run.has_void_field for run in runs):
        need(9, None, "有的遍的说明里没有 void 这一项")
    elif unexplained:
        need(9, None, f"这几遍作废了却没写原因：{'、'.join(unexplained)}")
    else:
        need(9, f"作废 {len(voided)} 遍" + ("：" + "；".join(f"{run.name}（流名 {run.stream}）：{_one_line(run.void['reason'])}" for run in voided) if voided else ""), "")

    unadmitted = [f"{run.name} 在 {_steps(point.steps)}" for run, point in points if point.unadmitted_groups]
    qualifications = sorted({name for _, point in points for name in point.qualifications})
    need(
        10,
        None if unadmitted or not qualifications else "放行这些评测的通过记录：" + "、".join(qualifications),
        no_points if not points else f"这几处的评测组结果里没有放行它的通过记录：{'、'.join(unadmitted)}",
    )

    shares = [(run, run.low_ascension_step_share()) for run in runs if run.segments]
    need(
        11,
        None if not shares or any(share is None for _, share in shares) else "进阶 0 的局占的模拟步：" + "；".join(f"{run.name} {_percent(share)}" for run, share in shares),
        "训练段的记录里读不出 low_ascension_step_share",
    )

    need(12, final_start, "清单里探索阶段带进最终那一遍的那一组还不全，挑不出最终那一遍该接的那一遍")

    numerator, denominator = LOW_ASCENSION_SHARE
    texts = {
        1: "参照数字是对方作者自报的，来自别的游戏版本、别的种子集、别的引擎，和本项目的成绩不是同种子配对；名义区间按两个互不相关的样本算。",
        2: "放行时拿本项目的模拟步直接对 spire-mentor 的决策数，不换算。本项目的模拟步含只有一个候选动作、由宿主自己走的步，比网络决策多，所以按模拟步比只会对本项目不利。每个点另给出按网络决策数算的位置（模拟步 ÷ 实测的比）。",
        3: "spire-mentor 的前 5 亿决策有旧网络带着，它的读数在它自己的开发种子上读、带选择偏差，30 亿之前的点跨了它自己模拟器的更新。",
        4: "评的是滑动平均权重；按网络给的概率抽动作，每局的随机数由种子和进阶定，不带搜索；整局偏好恒为零。",
        5: "模型拿到的信息比同类项目少。",
        6: "Crystal Sphere 小游戏由写死的规则代打，不由模型决策。",
        7: "评测局里实体记录或候选动作超出帧的上限时照规则截断，宿主崩溃和触到单局步数上限的局计为输。",
        8: "宿主和实机的等价只由实机对拍证明到比到的部分；没比到的部分未验证。",
        9: "一遍只因程序缺陷或数据损坏作废，不因成绩作废；作废的遍数据保留，读数照列。",
        10: "逐局可复现只在同一种环境（同一把环境钥匙）里成立，换机器、换驱动或软件版本不保证。",
        11: f"训练局按事先定的比例打进阶 0：每个训练种子以 {numerator}/{denominator} 的机会打进阶 0，其余打进阶 10；成绩在进阶 10 上报告。",
        12: "最终那一遍不从零练（作废之后从零重来的那一遍除外）：从探索阶段带进最终那一遍的那一组里，按事先写好的规则挑主指标最高的一遍，从它终点的评测检查点接着练，累计模拟步接着数。挑出的那一遍的成绩里有初始化和训练随机数正好走运的成分，接着练会带进后面的读数，所以和参照值的差可能偏向本项目一边，第一段最明显。这样做是为了得到尽量强的模型，是判断，没有对照。",
    }
    sources = {
        1: "评测协议\"成绩报告\"一节的参照值表",
        2: "各遍训练段的记录 segment.json 的 segment_steps、network_decisions（记下了这两个数的训练段；被杀、没留下收场记录的不算）",
        3: "spire-mentor 作者的自述",
        4: "评测组结果的 checkpoint；评测协议\"打法\"一节",
        5: "ADR 0002（信息边界）",
        6: "评测组结果里每局的 crystal_sphere_encounters",
        7: "评测组结果里每局的 overflow_frames 和 end_reason",
        8: "对拍的通过记录（neowmind.lockstep_all 写的），按各遍训练段记下的宿主构建的 commit 对上",
        9: "各遍的说明 run.json 的 void",
        10: "评测组结果的 qualification（放行它的通过记录的名字）",
        11: "各遍训练段的记录 segment.json 的 low_ascension_step_share（按 segment_steps 加权；被杀、没留下收场记录的训练段不算）",
        12: "最终那一遍的说明 run.json 的 forked_from；探索阶段各遍终点探索池的评测组结果；ADR 0021",
    }
    return [{"item": item, "title": NOTE_TITLES[item], "text": texts[item], "reading": readings[item], "source": sources[item]} for item in NOTE_TITLES]


# ---- 整份报告 ----


def build(manifest_path: Path) -> dict:
    """读清单和它列的各遍，生成报告的内容。缺任何一项说明的读数，或清单、文件对不上时抛 ReportError。"""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ReportError(f"读不了清单 {manifest_path}：{error}") from error
    base = manifest_path.parent
    labels = manifest.get("runs")
    if not isinstance(labels, list) or not labels:
        raise ReportError("清单里的 runs 要列出至少一遍训练的输出目录")
    runs = load_runs(base, labels)
    missing: list[str] = []
    final_runs = [run for run in runs if run.group == GROUP_FINAL]
    section = exploration(runs, manifest.get("candidate_trial"), manifest.get("control_line_choice"))
    if final_runs and section is not None and section["control_line"] is not None and section["control_line"]["choice"] == CHOICE_REPORT_NOW:
        raise ReportError("清单的 control_line_choice 是 report_now（就此报告），清单里却有最终那一遍")
    check_final_method(section, final_runs)
    final_start = check_final_source(section, runs, final_runs)
    report = {
        "format": REPORT_FORMAT,
        "results_table": results_table(runs, missing),
        "exploration": section,
        "sealed_pool_points": sealed_rows(final_runs, missing),
    }
    records = manifest.get("lockstep_records") or []
    if not isinstance(records, list):
        raise ReportError("清单里的 lockstep_records 要是一串对拍通过记录的路径")
    report["notes"] = notes(runs, [base / record for record in records], missing, final_start)
    if missing:
        items: dict[int, list[str]] = {}
        for entry in missing:
            item, why = entry.split(":", 1)
            items.setdefault(int(item), []).append(why)
        raise ReportError(
            "成绩旁的说明缺读数：" + "；".join(f"第 {item} 项（{NOTE_TITLES[item]}）：{'，'.join(dict.fromkeys(whys))}" for item, whys in sorted(items.items()))
        )
    return report


def _quantity_cells(quantities: dict | None) -> list[str]:
    """一个进阶的五个量；这个进阶还没评完时五格都是"—"。"""
    if quantities is None:
        return ["—"] * 5

    def share(key: str) -> str:
        return _percent(quantities[key])

    return [share("win_rate"), share("second_act_share"), share("third_act_share"), share("final_boss_share"), _number(quantities["mean_total_floor"], places=2)]


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _void_cell(void: dict | None) -> str:
    return "否" if not void else _cell(f"作废：{void['reason']}")


def markdown(report: dict) -> str:
    """要公开的中文文字。"""
    parts = [
        "# 成绩报告",
        "本报告只作描述：读数是本项目各遍在固定种子池上的观测值，参照值是对方作者自报的数字。报告不对总体胜率下结论；"
        "名义区间只作描述，不用来放行，也不用来挑报哪一点。成绩旁的说明见末尾。",
        "## 成绩表",
        "每遍一行，作废的遍也列。探索阶段的一遍取终点的探索池，最终那一遍取放行读数评完了的最后一段终点的封存池。"
        "五个量依次是通关（胜率）、进第二幕、进第三幕、打到最终 Boss 的占比和平均到达层数；按网络决策算的位置是模拟步除以这一遍"
        "实测的模拟步与网络决策数之比；累计训练时间不含评测。",
    ]
    quantity_header = ["通关", "进第二幕", "进第三幕", "打到最终 Boss", "平均到达层数"]
    rows = []
    for row in report["results_table"]:
        head = [GROUP_NAMES[row["group"]], f"第 {row['order']} 遍", row["stream"], _void_cell(row["void"])]
        steps = "—" if row["simulation_steps"] is None else _steps(row["simulation_steps"])
        if row["evaluated"]:
            pool = {EXPLORATION: "探索池", SEALED: "封存池"}[row["pool"]] + ("" if row["point_complete"] else "（这一点还有组没评完）")
            position = "—" if row["network_decision_position"] is None else f"约 {_steps(row['network_decision_position'])}"
            cells = [pool, steps, position, _hours(row["training_seconds"])]
            for ascension in ASCENSIONS:
                cells += _quantity_cells(row["ascensions"][f"ascension_{ascension}"])
        else:
            cells = ["还没有评完的终点读数", steps, "—", _hours(row["training_seconds"])] + ["—"] * 10
        rows.append(head + cells)
    parts.append(
        _table(
            [
                "组", "第几遍", "流名", "作废", "池", "模拟步", "按网络决策算的位置", "累计训练时间（小时）",
                *(f"进阶 10 {name}" for name in quantity_header), *(f"进阶 0 {name}" for name in quantity_header),
            ],
            rows,
        )
    )
    section = report["exploration"]
    if section is not None:
        parts.append("## 探索阶段的判定")
        lines = [f"- 结论：{section['statement']}"]
        if section.get("note"):
            lines.append(f"- 注：{section['note']}")
        result = section["judgment"]
        if result is not None:
            unit = "点" if result["metric"] == METRIC_WIN_RATE else "层"
            metric = "探索池上进阶 10 的胜率" if result["metric"] == METRIC_WIN_RATE else "探索池上进阶 10 的平均到达层数"

            def value(number: float) -> str:
                return _percent(number) if result["metric"] == METRIC_WIN_RATE else _number(number, places=2)

            lines += [
                f"- 主指标：{metric}（6 遍合并的进阶 10 胜率 {_percent(result['combined_win_rate'])}）",
                f"- 对照组 3 遍：{'、'.join(value(x) for x in result['control'])}；候选做法组 3 遍：{'、'.join(value(x) for x in result['candidate'])}",
                "- 判定只看有效的 3 遍对 3 遍：候选做法 3 遍全都严格高过对照组 3 遍是有效，全都严格低于是更差，交叠或相接是没量出差别；组内同分不妨碍判定。",
                f"- 两组平均的差（候选做法组减对照组）{_signed(result['mean_difference'], 2)} {unit}，区间 {_interval(tuple(result['mean_difference_interval']), 2)}：只作说明，不参与判定",
                f"- 带不带进最终那一遍：{'带' if result['carried_into_final_run'] else '不带'}",
            ]
        for voided in section["voided_runs"]:
            reading = voided.get("primary_readings")
            detail = "" if reading is None else f"，终点探索池进阶 10 胜率 {_percent(reading['win_rate'])}、平均到达层数 {_number(reading['mean_total_floor'], places=2)}"
            lines.append(
                f"- 作废的遍另列：{GROUP_NAMES[voided['group']]}第 {voided['order']} 遍（流名 {voided['stream']}），原因：{_one_line(voided['void']['reason'])}{detail}；不进判定"
            )
        reads = section["exploration_pool_reads"]
        if reads["runs"]:
            voided = f"，其中 {reads['voided']} 遍已作废" if reads["voided"] else ""
            again = "；作废的遍读过的探索池，没作废的遍也读过，探索池被重读过" if reads["reread"] else ""
            lines.append(f"- 探索池被 {reads['runs']} 遍训练读过{voided}{again}")
        if section["control_line"] is not None:
            lines.append(f"- 对照组的 8% 线：{section['control_line']['statement']}")
        parts.append("\n".join(lines))
    points = report["sealed_pool_points"]
    if points:
        parts.append("## 读过封存池的点")
        parts.append(
            "每个读过封存池的点一行：各段的放行评测、7.5 亿步那次只报告的评测、作废那一遍的各段，开了评还没评完的点也列。本项目的读数是"
            "封存池上进阶 10 的胜率；差值是本项目减参照值；名义区间只作描述。前三段过了放行线只说明可以跑下一段，放行线比参照值低 10 或 3 点；"
            "第 4 段之后没有下一段，它的线只说明读数落在哪一侧。"
        )
        rows = []
        for row in points:
            reference = row["reference_curve"]
            position = "—" if row["network_decision_position"] is None else f"约 {_steps(row['network_decision_position'])}"
            stage = "只报告" if row["report_only"] else f"第 {row['stage']} 段"
            head = [f"第 {row['order']} 遍", _void_cell(row["void"]), stage, _steps(row["simulation_steps"]), position, f"{row['checkpoint']}（滑动平均权重）"]
            reference_cell = f"{reference['source']} {_steps(reference['decisions'])}决策处 {_percent(reference['win_rate'])}（{reference['games']:,} 局）"
            if row["sealed_complete"]:
                release = row["release"]
                if release is None:
                    release_cell = "—"
                elif release["decides_next_stage"]:
                    release_cell = f"{_percent(release['line'])}，{'过了' if release['passed'] else '没过'}"
                else:
                    release_cell = f"{_percent(release['line'])}，读数落在线的{'上' if release['passed'] else '下'}侧（第 4 段之后没有下一段）"
                cells = [
                    f"{_percent(Fraction(row['victories'], row['runs']))}（{row['victories']:,}/{row['runs']:,}）",
                    reference_cell,
                    _number(row["difference_points"]),
                    _interval(tuple(row["nominal_interval_points"])),
                    release_cell,
                ]
            else:
                cells = [f"没评完（{row['groups_done']}/{row['groups']} 组）", reference_cell, "—", "—", "—"]
            rows.append(head + cells)
        parts.append(
            _table(["第几遍", "作废", "段", "模拟步", "按网络决策算的位置", "评的权重", "本项目", "参照值", "差值（点）", "名义区间（点，只作描述）", "放行线"], rows)
        )
        for row in points:
            label = f"第 {row['order']} 遍{'只报告的那次' if row['report_only'] else f'第 {row["stage"]} 段'}（{_steps(row['simulation_steps'])}）"
            ratio = "" if row["steps_per_network_decision"] is None else f"实测的模拟步与网络决策数之比 {_number(row['steps_per_network_decision'])}。"
            parts.append(f"**{label}**：{row['sentence']}。{ratio}\n\n" + "\n".join(f"- {line}" for line in row["history"]))
    parts.append("## 成绩旁的说明")
    parts.append("\n".join(f"{note['item']}. **{note['title']}**：{note['text']}读数：{note['reading']}。来源：{note['source']}。" for note in report["notes"]))
    return "\n\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从各遍正式训练的评测结果生成成绩报告：report.json 和 report.md")
    parser.add_argument("--manifest", required=True, type=Path, help="清单（JSON）：runs 列各遍的输出目录，candidate_trial、lockstep_records 见评测协议")
    parser.add_argument("--out", required=True, type=Path, help="写报告的目录")
    arguments = parser.parse_args(argv)
    try:
        report = build(arguments.manifest)
        text = markdown(report)
    except ReportError as error:
        print(f"报告生成失败：{error}", file=sys.stderr)
        return 1
    arguments.out.mkdir(parents=True, exist_ok=True)
    write_json(arguments.out / REPORT_JSON, report)
    write_atomically(arguments.out / REPORT_MARKDOWN, text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
