"""正式训练的启动条件：每个训练段起进程之前逐条核对八条，任一条不满足就拒绝启动，说出是哪几条、为什么；都满足时各条的
核对结果记进这个训练段的记录和这一遍的说明。试跑不查。

这里只把已有的各项检查接到一个入口上，不改它们各自的判定：对拍重比的通过记录由 neowmind.lockstep_all 写，置换测试的
由宿主的 check-permutation 写，评测资格的准入在 neowmind/qualification.py，盘占用的估算和备份在 neowmind/retention.py。
规矩写在 docs/training-design.md 的"正式训练的启动条件"一节；改这里要同时改那里。
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from neowmind.evaluation import EVALUATION_INTERVAL, evaluation_pools, run_end
from neowmind.evaluation_pools import DEVELOPMENT, EXPLORATION, SEALED, PoolError
from neowmind.lockstep_all import SourceError, build_source
from neowmind.policy_network import SIZES
from neowmind.qualification import QualificationError, admit, check_kept_round, check_round_kept, main_assembly_sha256
from neowmind.retention import (
    ARCHIVE_VARIABLE,
    BACKUP_VARIABLE,
    DRIVE_RECEIPT_VARIABLE,
    BackupError,
    DriveReceipt,
    RetentionError,
    Storage,
    estimate_run,
    probe_backup,
    read_drive_receipt,
    space_shortfalls,
)

CONDITIONS = {
    1: "代码没有未提交的改动，启动用的 commit 在 origin/main 的历史里",
    2: "评测协议、训练栈设计、实验设计和定数清单的各数已推送到 main",
    3: "启动用的 commit 对存下的全部对拍记录重比通过，且覆盖面达到硬下限",
    4: "启动用的 commit 通过置换测试",
    5: "有与当前环境钥匙对应、完好的双跑检查通过记录，重走核对通过",
    6: "配置里的定数清单各数和取法各数与已公开的、以及检查点里记下的一致",
    7: "按训练速率和网络大小估算的盘占用放得下",
    8: "Google Drive 上那一份已配通",
}
# 只看本机记下的远端分支位置，不联网。
REMOTE_MAIN = "refs/remotes/origin/main"
PUBLISHED_DOCUMENTS = ("docs/evaluation-protocol.md", "docs/training-design.md", "docs/experiment-design.md")
# 评测协议含三个池的种子文件。
SEED_FILES = tuple(f"evaluation/seeds/{pool}.txt" for pool in (DEVELOPMENT, EXPLORATION, SEALED))
# 公开的定数清单：定数清单各数、定数试跑量到的训练速率、各组别的取法各数（格式见 docs/training-design.md）。
FIXING_LIST_FILE = "docs/fixing-list.json"
FIXING_LIST_NAMES = ("network_size", "hosts", "gather_wait", "step_limit", "common_length", "group_size", "entity_limit", "candidate_limit")
# 固定档案全套文件清单的 SHA-256 和清单里路径的前缀，和 host/NeowMind.Host/Game/FixedProfile.cs 里的 ManifestSha256、
# AccountDir 一样（docs/host-design.md 的"固定档案"）。
FIXED_PROFILE_MANIFEST_SHA256 = "070e8b5e0245666961fa3192f594da84b0d928400fddb817871183fe4ee4252c"
PROFILE_ACCOUNT_DIRECTORY = "SlayTheSpire2/default/1"


class Unmet(Exception):
    """一条启动条件不满足。stop 为真的是评测资格那一关要停下找作者的（坏件、资格检查点换了等）。"""

    def __init__(self, detail: str, *, stop: bool = False) -> None:
        super().__init__(detail)
        self.detail = detail
        self.stop = stop


@dataclass(frozen=True)
class Launch:
    """一次正式训练的训练段要核对的东西：主控读的环境、命令行上给的，和按配置、检查点算出来的。"""

    repository: Path  # 训练程序所在的检出
    out: Path
    host: Path  # 宿主的可执行文件
    environment: dict  # 主控读的环境各项（train.read_environment）
    key: Callable[[], dict]  # 这次启动的环境钥匙；凑不齐时抛 NoRecord
    first_segment: bool  # 输出目录里还没有训练段
    lockstep_pass: Path | None
    permutation_pass: Path | None
    qualification_records: Path | None
    qualification_checkpoint: Path | None
    run_kind: str
    method: str
    fixing_list: dict  # 配置里的定数清单各数，键同 FIXING_LIST_NAMES
    method_settings: dict  # 配置里的取法各数
    checkpoint: str | None  # 要接着训的那份检查点的文件名；从零起是 None
    checkpoint_written: dict | None  # 那份检查点身份项里"写入时的取法和环境"一组；从零起是 None
    stream: str
    start_steps: int
    target_steps: int
    storage: Storage


@dataclass
class Checked:
    """八条各自的核对结果，按条的顺序；第 5 条过了时另有放行的通过记录（路径、记录、环境钥匙）。"""

    outcomes: list[dict] = field(default_factory=list)
    admitted: tuple[Path, dict, dict] | None = None

    @property
    def unmet(self) -> list[dict]:
        return [outcome for outcome in self.outcomes if not outcome["passed"]]

    def recorded(self) -> list[dict]:
        """记进训练段记录的那一份：每条的序号和核对结果。"""
        return [{"condition": outcome["condition"], "detail": outcome["detail"]} for outcome in self.outcomes]


class StartRefused(Exception):
    """正式训练有启动条件不满足：消息里逐条列出是哪几条、为什么。stop 为真时其中有评测资格那一关要停下找作者的。"""

    def __init__(self, checked: Checked) -> None:
        self.checked = checked
        self.stop = any(outcome["stop"] for outcome in checked.unmet)
        lines = [f"第 {outcome['condition']} 条（{CONDITIONS[outcome['condition']]}）不满足：{outcome['detail']}" for outcome in checked.unmet]
        super().__init__(f"正式训练的启动条件有 {len(lines)} 条不满足\n" + "\n".join(lines))


def check_start_conditions(launch: Launch) -> Checked:
    """逐条核对八条启动条件。每条都查，不在第一条不满足时停下；只读，什么都不写（第 8 条往备份目录试写的那个文件当场
    删掉）。"""
    checked = Checked()
    commit = launch.environment["commit"]

    def qualification() -> str:
        detail, checked.admitted = _qualified(launch)
        return detail

    checks: dict[int, Callable[[], str]] = {
        1: lambda: committed(launch.repository, launch.environment, launch.host),
        2: lambda: published(launch.repository, commit),
        3: lambda: lockstep_passed(launch.lockstep_pass, commit, main_assembly_sha256()),
        4: lambda: permutation_passed(launch.permutation_pass, commit, main_assembly_sha256()),
        5: qualification,
        6: lambda: consistent(launch),
        7: lambda: space(launch),
        8: lambda: backup_ready(launch.storage, launch.stream),
    }
    for number, check in checks.items():
        try:
            checked.outcomes.append({"condition": number, "passed": True, "detail": check(), "stop": False})
        except Unmet as unmet:
            checked.outcomes.append({"condition": number, "passed": False, "detail": unmet.detail, "stop": unmet.stop})
    return checked


# ---- git ----


def _git(repository: Path, *arguments: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", "-C", str(repository), *arguments], capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None


def _git_text(repository: Path, *arguments: str) -> str | None:
    done = _git(repository, *arguments)
    return done.stdout.decode("utf-8").strip() if done is not None and done.returncode == 0 else None


def _is_ancestor(repository: Path, commit: str, descendant: str) -> bool:
    done = _git(repository, "merge-base", "--is-ancestor", commit, descendant)
    return done is not None and done.returncode == 0


def _remote_main(repository: Path) -> str | None:
    return _git_text(repository, "rev-parse", "--verify", "--quiet", f"{REMOTE_MAIN}^{{commit}}")


# ---- 第 1 条 ----


def committed(repository: Path, environment: dict, host: Path) -> str:
    """工作区没有没提交的改动（含没跟踪的文件），启动用的 commit 在本机记下的 origin/main 的历史里；宿主也是在这个
    commit 上、工作区没有改动时构建的（构建时写在程序集旁边的 build-source.txt）。"""
    commit, dirty = environment["commit"], environment["commit_dirty"]
    if commit is None or dirty is None:
        raise Unmet("读不出启动用的 commit 或者工作区有没有改动：训练程序要在一份 git 检出里")
    problems = []
    if dirty:
        problems.append("工作区有没提交的改动（含没跟踪的文件）")
    remote = _remote_main(repository)
    if remote is None:
        problems.append("本机没有记下 origin/main 的位置")
    elif not _is_ancestor(repository, commit, remote):
        problems.append(f"commit {commit} 不在本机记下的 origin/main（{remote}）的历史里")
    if not host.is_absolute():
        # 命令行上只给了文件名、PATH 上又找不到（找到的都换成了绝对路径）：起进程时会再到 PATH 上找，查哪一份都不作数。
        problems.append(f"宿主构建绑不上源码：PATH 上找不到宿主 {host}")
    else:
        try:
            built, built_dirty = build_source(host)
        except (SourceError, OSError, ValueError) as error:
            problems.append(f"宿主构建绑不上源码：{error}")
        else:
            if built != commit:
                problems.append(f"宿主是在 commit {built} 上构建的，启动用的是 {commit}")
            elif built_dirty:
                problems.append("宿主构建时工作区有改动")
    if problems:
        raise Unmet("；".join(problems))
    return f"commit {commit}，工作区没有改动，在本机记下的 origin/main（{remote}）的历史里；宿主在这个 commit 上构建，构建时工作区没有改动"


# ---- 第 2 条 ----


def published(repository: Path, commit: str | None) -> str:
    """三份设计文档、评测协议的三个种子文件和公开的定数清单都在启动用的 commit 里、是普通文件（不是链接），各自在这个
    commit 里的那一版已经在本机记下的 origin/main 的历史里；定数清单各数都已定成数字。"""
    if commit is None:
        raise Unmet("读不出启动用的 commit")
    remote = _remote_main(repository)
    if remote is None:
        raise Unmet("本机没有记下 origin/main 的位置")
    files = (*PUBLISHED_DOCUMENTS, *SEED_FILES, FIXING_LIST_FILE)
    missing, unpushed = [], []
    for path in files:
        last = _git_text(repository, "log", "-1", "--format=%H", commit, "--", path)
        # ls-tree 一行是"<模式> <类型> <对象>\t<路径>"：普通文件的模式是 100644 或 100755，链接是 120000。
        entry = _git_text(repository, "ls-tree", commit, "--", path) or ""
        if not last or entry.split(" ", 1)[0] not in ("100644", "100755"):
            missing.append(path)
        elif not _is_ancestor(repository, last, remote):
            unpushed.append(path)
    problems = []
    if missing:
        problems.append(f"commit {commit} 里没有 {'、'.join(missing)}（或者不是普通文件）")
    if unpushed:
        problems.append(f"{'、'.join(unpushed)} 在 commit {commit} 里的那一版还没推送到 main（不在本机记下的 origin/main 的历史里）")
    if problems:
        raise Unmet("；".join(problems))
    read_published(repository, commit)
    return f"commit {commit} 里的 {'、'.join(files)} 都已推送到 main；定数清单各数都已定成数字"


def read_published(repository: Path, commit: str | None) -> dict:
    """启动用的 commit 里公开的定数清单。读不出、缺项或者有数还没定成数字时抛 Unmet。"""
    if commit is None:
        raise Unmet("读不出启动用的 commit")
    done = _git(repository, "show", f"{commit}:{FIXING_LIST_FILE}")
    if done is None or done.returncode != 0:
        raise Unmet(f"commit {commit} 里没有 {FIXING_LIST_FILE}")
    try:
        found = json.loads(done.stdout)
    except ValueError as error:
        raise Unmet(f"{FIXING_LIST_FILE} 读不出：{error}") from error
    fixing = found.get("fixing_list") if isinstance(found, dict) else None
    if not isinstance(fixing, dict) or set(fixing) != set(FIXING_LIST_NAMES):
        raise Unmet(f"{FIXING_LIST_FILE} 的 fixing_list 要正好有 {', '.join(FIXING_LIST_NAMES)}")
    undecided = [name for name in FIXING_LIST_NAMES if not (isinstance(fixing[name], str) and fixing[name] in SIZES if name == "network_size" else _number(fixing[name]))]
    if undecided:
        raise Unmet(f"定数清单里这几个数还没定成数字（网络档位要是 {', '.join(SIZES)} 之一）：{', '.join(undecided)}")
    if not _number(found.get("training_rate")) or found["training_rate"] <= 0:
        raise Unmet(f"{FIXING_LIST_FILE} 里没有定数试跑量到的训练速率 training_rate（模拟步/秒，正数）")
    methods = found.get("method_settings")
    if not isinstance(methods, dict) or not methods or not all(isinstance(values, dict) for values in methods.values()):
        raise Unmet(f"{FIXING_LIST_FILE} 里没有各组别的取法各数 method_settings")
    return found


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ---- 第 3、4 条 ----


def profile_manifest_sha256(files: dict[str, str]) -> str:
    """档案各文件的 SHA-256（键是账号目录下的相对路径）排成的清单的 SHA-256，算法同宿主的 FixedProfile.BuildManifest。"""
    manifest = "".join(f"{digest}  {PROFILE_ACCOUNT_DIRECTORY}/{path}\n" for path, digest in sorted(files.items()))
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def _pass_record(path: Path | None, check: str, option: str, label: str) -> dict:
    if path is None:
        raise Unmet(f"没有{label}的通过记录：用 {option} 给出")
    try:
        record = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise Unmet(f"{label}的通过记录读不出：{error}") from error
    if not isinstance(record, dict) or record.get("check") != check or record.get("passed") is not True:
        raise Unmet(f"{path.name} 不是{label}的通过记录")
    return record


def _binding(record: dict, commit: str | None, main: str | None, sources: dict[str, str]) -> list[str]:
    """通过记录绑的 commit（sources：键的前缀到它是哪一份源码）、工作区和主程序集哈希，和这次启动的对不对得上。"""
    problems = []
    for prefix, what in sources.items():
        if commit is None:
            problems.append("读不出启动用的 commit")
            break
        if record[f"{prefix}_commit"] != commit:
            problems.append(f"{what}是 commit {record[f'{prefix}_commit']} 的，启动用的是 {commit}")
        elif record[f"{prefix}_dirty"] is not False:
            problems.append(f"{what}的工作区当时有改动")
    if main is None:
        problems.append("读不出当前主程序集的哈希：把环境变量 NEOWMIND_GAME_DIR 设成固定版本副本的游戏目录")
    elif record["main_assembly_sha256"] != main:
        problems.append(f"绑的主程序集是 {record['main_assembly_sha256']}，当前的是 {main}")
    return problems


def lockstep_passed(path: Path | None, commit: str | None, main: str | None) -> str:
    """对拍重比的通过记录（neowmind.lockstep_all 写的）：宿主构建和比对程序都是启动用的 commit、工作区没有改动，主程序集
    哈希是当前的，每份记录开局时的档案都是固定档案，正式记录的覆盖面达到了硬下限。"""
    record = _pass_record(path, "lockstep", "--lockstep-pass", "对拍重比")
    try:
        problems = _binding(record, commit, main, {"source": "重比用的宿主构建", "comparer": "重比用的比对程序"})
        records = record["records"]
        if not isinstance(records, list) or not records:
            problems.append("没有列出比了哪些记录")
        others = [str(entry.get("seed")) for entry in records if profile_manifest_sha256(entry["profile_sha256"]) != FIXED_PROFILE_MANIFEST_SHA256]
        if others:
            problems.append(f"这几份记录开局时的档案不是固定档案：{'、'.join(others)}")
        if record["hard_floor"]["met"] is not True:
            problems.append("正式记录的覆盖面没达到硬下限")
    except (KeyError, TypeError, AttributeError) as error:
        raise Unmet(f"对拍重比的通过记录 {path.name} 缺项或者格式不对：{error!r}") from error
    if problems:
        raise Unmet(f"对拍重比的通过记录 {path.name}：{'；'.join(problems)}")
    return f"通过记录 {path.name}：commit {commit}，主程序集 {main}，{len(records)} 份记录开局时都是固定档案，硬下限达到"


def permutation_passed(path: Path | None, commit: str | None, main: str | None) -> str:
    """置换测试的通过记录（宿主的 check-permutation 写的）：宿主构建是启动用的 commit、工作区没有改动，主程序集哈希是
    当前的。"""
    record = _pass_record(path, "permutation", "--permutation-pass", "置换测试")
    try:
        problems = _binding(record, commit, main, {"source": "做置换测试的宿主构建"})
    except (KeyError, TypeError) as error:
        raise Unmet(f"置换测试的通过记录 {path.name} 缺项或者格式不对：{error!r}") from error
    if problems:
        raise Unmet(f"置换测试的通过记录 {path.name}：{'；'.join(problems)}")
    return f"通过记录 {path.name}：commit {commit}，主程序集 {main}，{record.get('decision_points')} 个决策点"


# ---- 第 5 条 ----


def _qualified(launch: Launch) -> tuple[str, tuple[Path, dict, dict]]:
    """评测资格的准入（neowmind.qualification），次序和规矩照旧：已经开训过却没记下那一轮资格的先停下；再读环境钥匙找
    通过记录（完好才放行，重走核对没过的记录不算完好）；这一遍记下过那一轮资格时，放行的记录要是同一轮的。"""
    try:
        check_round_kept(launch.out, first=launch.first_segment)
        key = launch.key()
        path, record = admit(launch.qualification_records, launch.qualification_checkpoint, key)
        check_kept_round(launch.out, record)
    except QualificationError as error:
        raise Unmet(str(error), stop=error.stop) from error
    except (OSError, PoolError) as error:
        # 准入要读的种子文件、资格检查点之类读不出或者不成样子：一样算没满足，不让核对中途崩掉。
        raise Unmet(f"准入读不出要读的东西：{error}") from error
    detail = (
        f"通过记录 {path.name}：资格检查点 SHA-256 {record['qualification_checkpoint']['sha256']}，"
        f"双跑检查 {len(record['runs'])} 局相同，重走核对 {len(record['replay']['runs'])} 局相同"
    )
    return detail, (path, record, key)


# ---- 第 6 条 ----


def _differences(group: str, before: dict, now: dict) -> list[str]:
    """两份同名的数里不一样的那些，一边没有的键也算。"""
    missing = "（没有）"
    return [
        f"{group}.{name} 从 {before.get(name, missing)!r} 变成 {now.get(name, missing)!r}"
        for name in sorted(before.keys() | now.keys())
        if name not in before or name not in now or before[name] != now[name]
    ]


def consistent(launch: Launch) -> str:
    """配置里的定数清单各数、这个组别的取法各数和公开的一样，和要接着训的检查点里记下的也一样（帧的两个上限按这次
    实际给宿主的比，一边有一边没有的键也算不一样）。"""
    problems = []
    if launch.checkpoint_written is not None:
        # 检查点里的定数清单不含网络档位（记在结构那一组，起进程前已经比过）。
        configured = {name: value for name, value in launch.fixing_list.items() if name != "network_size"}
        changed = _differences("fixing_list", launch.checkpoint_written["fixing_list"], configured)
        changed += _differences("method_settings", launch.checkpoint_written["method_settings"], launch.method_settings)
        if changed:
            problems.append(f"正式训练里定数清单各数和取法各数要和检查点里记下的一样：{'；'.join(changed)}")
    try:
        found = read_published(launch.repository, launch.environment["commit"])
    except Unmet as unmet:
        problems.append(f"公开的定数清单读不出，比不了：{unmet.detail}")
    else:
        public = found["fixing_list"]
        differs = [
            f"fixing_list.{name} 公开的是 {public[name]!r}，配置里是 {launch.fixing_list[name]!r}"
            for name in FIXING_LIST_NAMES
            if public[name] != launch.fixing_list[name]
        ]
        methods = found["method_settings"]
        if launch.method not in methods:
            differs.append(f"公开的取法各数里没有组别 {launch.method}")
        else:
            settings, missing = methods[launch.method], "（没有）"
            differs += [
                f"method_settings.{name} 公开的是 {settings.get(name, missing)!r}，配置里是 {launch.method_settings.get(name, missing)!r}"
                for name in sorted(settings.keys() | launch.method_settings.keys())
                if name not in settings or name not in launch.method_settings or settings[name] != launch.method_settings[name]
            ]
        if differs:
            problems.append(f"和公开的不一样：{'；'.join(differs)}")
    if problems:
        raise Unmet("；".join(problems))
    against = "从零起，没有检查点要比" if launch.checkpoint is None else f"和检查点 {launch.checkpoint} 里记下的一样"
    return f"定数清单各数和组别 {launch.method} 的取法各数与公开的一样；{against}"


# ---- 第 7 条 ----


def end_pool_seeds(kind: str, start: int, target: int) -> int:
    """从累计模拟步 start（不含）走到 target（含）经过的评测点上，开发池之外另读的池的种子数合计。"""
    points = set(range((start // EVALUATION_INTERVAL + 1) * EVALUATION_INTERVAL, target + 1, EVALUATION_INTERVAL))
    end = run_end(kind)
    if end is not None and start < end <= target:
        points.add(end)
    return sum(count for point in points for pool, count in evaluation_pools(kind, point) if pool != DEVELOPMENT)


def session_target(receipt: DriveReceipt, rate: float, start: int, target: int, now: float) -> int:
    """Colab 运行时上这个会话剩下的时长里按训练速率能走到的累计模拟步，不超过目标。"""
    return min(target, start + math.floor(receipt.remaining_hours(now) * 3600 * rate))


def space(launch: Launch) -> str:
    """按公开的训练速率和配置里的网络档位估这一遍从这里走到目标要占多少盘（neowmind.retention 的估算），和训练目录、
    另一块盘的余量比；两处在同一块盘上时合起来比。

    Colab 运行时上（设了服务器的凭证）存档目录只积这一个会话的：运行时每个会话销毁一次。存档按这个会话剩下的时长估，
    已经归进存档的在余量里扣掉了，不再算。"""
    try:
        rate = read_published(launch.repository, launch.environment["commit"])["training_rate"]
    except Unmet as unmet:
        raise Unmet(f"估不了：{unmet.detail}") from unmet
    network = launch.fixing_list["network_size"]
    start, target = launch.start_steps, launch.target_steps
    hours = None
    try:
        estimate = estimate_run(rate=rate, network_size=network, target_steps=target, start_steps=start, end_pool_seeds=end_pool_seeds(launch.run_kind, start, target))
        if launch.storage.drive_receipt is not None:
            try:
                receipt = read_drive_receipt(launch.storage.drive_receipt)
            except BackupError as error:
                raise Unmet(f"算不出这个会话还剩多久：{error}") from error
            now = time.time()
            hours = receipt.remaining_hours(now)
            reach = session_target(receipt, rate, start, target, now)
            archive = 0
            if reach > start:
                archive = estimate_run(rate=rate, network_size=network, target_steps=reach, start_steps=start, end_pool_seeds=end_pool_seeds(launch.run_kind, start, reach))["archive_bytes"]
            estimate = {**estimate, "archive_bytes": archive}
        short = space_shortfalls(estimate, launch.out, launch.storage)
    except (RetentionError, OSError) as error:
        raise Unmet(f"估不了：{error}") from error
    if short:
        raise Unmet("；".join(short))
    gib = {name: estimate[f"{name}_bytes"] / 2**30 for name in ("archive", "backup", "working")}
    if hours is None:
        needs = f"存档 {gib['archive']:.1f} GiB、备份 {gib['backup']:.1f} GiB、训练目录 {gib['working']:.1f} GiB"
    else:
        needs = f"这个会话还剩 {hours:.1f} 小时，存档 {gib['archive']:.1f} GiB、训练目录 {gib['working']:.1f} GiB"
    return f"按训练速率 {rate:g} 模拟步/秒、网络档位 {network} 估累计模拟步 {start} 到 {target}：{needs}，放得下"


# ---- 第 8 条 ----


def backup_ready(storage: Storage, stream: str) -> str:
    """本机：设了另一块盘和备份目录（备份从另一块盘上的存档里挑出来放），备份目录是绝对路径、和存档不是同一处；往这一遍
    备份真正写的 runs/<流名>/ 下试写一个文件、再删掉都成了。Colab 运行时上（设了服务器的凭证）：Drive 上那一份是服务器
    从存档目录拉走转存的完整存档，看凭证是不是这一遍、这个存档目录的。"""
    if storage.drive_receipt is not None:
        return _relayed(storage, stream)
    missing = [name for name, value in ((ARCHIVE_VARIABLE, storage.archive), (BACKUP_VARIABLE, storage.backup)) if value is None]
    if missing:
        raise Unmet(f"没设 {'、'.join(missing)}：备份从另一块盘上的存档里挑出来放，两处都要设")
    try:
        probe_backup(storage, stream)
    except (BackupError, OSError) as error:
        raise Unmet(f"往备份目录试写没成：{error}") from error
    return f"设了另一块盘和备份目录；往备份目录的 runs/{stream}/ 下试写一个文件、再删掉都成了"


def _relayed(storage: Storage, stream: str) -> str:
    if storage.backup is not None:
        raise Unmet(f"{DRIVE_RECEIPT_VARIABLE} 和 {BACKUP_VARIABLE} 只能设一个：Drive 上那一份要么由服务器转存存档，要么由这里放备份")
    if storage.archive is None:
        raise Unmet(f"没设 {ARCHIVE_VARIABLE}：Drive 上那一份是服务器从存档目录拉走转存的")
    try:
        receipt = read_drive_receipt(storage.drive_receipt)
    except BackupError as error:
        raise Unmet(str(error)) from error
    if receipt.stream != stream:
        raise Unmet(f"凭证是流名 {receipt.stream} 的，这一遍是 {stream}")
    if receipt.archive != storage.archive:
        raise Unmet(f"服务器从 {receipt.archive} 拉存档，训练程序却归档到 {storage.archive}")
    return f"服务器在这个会话起训练命令之前认定 Drive 上的 {receipt.drive} 是这一遍的，往那里试写、删掉都成了；存档由服务器从存档目录拉走转存"
