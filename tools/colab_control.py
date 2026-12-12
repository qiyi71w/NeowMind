#!/usr/bin/env python3
"""从一台常开的服务器管 Colab 上的训练：一个控制端管一个任务队列，同一个会话上按顺序一件件做训练类任务。

抢运行时，传宿主包和游戏包，按 commit 取代码，起训练或从检查点接着训；训练中定时把训练目录和训练程序自己归档出的
存档拉到服务器，存档再用 rclone 传到 Google Drive；会话开到配置的时长时按正常停下的方式换一台。一件任务做完，同一个
会话上接着做下一件；队列空了按策略放卡（release）或留着卡等下一件（hold）。Colab 上不放任何凭据：Colab 的令牌、
Drive 的授权和通知地址都只在服务器上。只用标准库。做法和配置见 docs/colab-runs.md。

    python3 tools/colab_control.py run --config <配置文件>
    python3 tools/colab_control.py status|stop|resume --config <配置文件>
    python3 tools/colab_control.py submit <任务描述> --config <控制端配置>
    python3 tools/colab_control.py cancel <任务名> --config <控制端配置>
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import hashlib
import json
import os
import queue
import random
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path

SSH_HOST = "root@colab-runtime"
CHECKPOINT_NAME = re.compile(r"checkpoint-(\d{6})-([a-z]+)\.pt")
SEGMENT_NAME = re.compile(r"segment-(\d{4})")
AUTH_ERROR = re.compile(r"HTTP 40[13]|Enter the authorization code")
TOO_MANY_ASSIGNMENTS = re.compile(r"HTTP 412|TooManyAssignments")
SESSION_LINE = re.compile(r"^\[([^\]\s]+)\]", re.MULTILINE)
BALANCE = re.compile(r"Current balance\D*([0-9.]+)")
COMMIT = re.compile(r"[0-9a-f]{40}")
# 流名、任务名、控制端的名字里不能有的字符：除了不能当目录名的，还有 rsync 在远端源路径里当通配符的方括号（* 和 ? 已在内）。
STREAM_FORBIDDEN = set('/\\:*?"<>|\n[]')
# 训练目录里不拉的：一局一个文件的对局记录、状态摘要和决策细节（训练段收场后由训练程序打进存档），写到一半的临时文件。
UNMIRRORED = ("records", "states", "decisions")
MIRROR_EXCLUDES = (*(f"{name}/" for name in UNMIRRORED), "*.tmp", "*.partial")
# 从运行时拉东西时只收普通文件和目录：运行时上的文件别人也动得了，链接和特殊文件不进服务器。
PULL_OPTIONS = ("--no-links", "--no-D")
HOST_BUILDS = "host-builds"
# 运行时上这一遍存档目录根下的保留文件，照 neowmind/retention.py 的 PULLED_PACKS（控制端只用标准库，不引用 neowmind）：
# 换会话放回训练目录时写下这一遍已经拉到服务器的包名（JSON 列表），归档不再用这些名字打新包。它不拉回服务器、不上 Drive。
PULLED_PACKS = "pulled-packs.json"
# 连续丢掉这么多个会话、拉到的最新检查点一直没往前走时停下等作者。
LOSS_LIMIT = 3
# 评测结果的布局和评测端写每局文件的规则，照 neowmind/evaluation.py、neowmind/evaluator.py（控制端只用标准库，不引用
# neowmind）：<训练目录>/evaluations/<评测检查点>/groups/<组>.json 是一组的结果，同一目录下的 summary.json 是这个评测点
# 的汇总；开评之前的复评在 <评测检查点>/rechecks/recheck-<序号>/ 下，布局相同、没有汇总；宿主崩溃的局计为输。
EVALUATION_GROUPS = ("evaluations/*/groups/*.json", "evaluations/*/rechecks/recheck-*/groups/*.json")
EVALUATION_SUMMARY = "summary.json"
END_HOST_CRASH = "host_crash"
# 信号检查和预查正常收场时训练段记录的结果，照 neowmind/sampler.py 的 RESULT_PROBE。
RESULT_PROBE = "probe_finished"

# 运行时上：装 rsync，建根目录。
TOOLS_SCRIPT = r"""
set -euo pipefail
root=$1
command -v rsync >/dev/null || { apt-get update -qq >/dev/null && apt-get install -y -qq rsync >/dev/null; }
mkdir -p "$root"
echo TOOLS_OK
"""

# 运行时上：显卡型号、驱动、CUDA、Colab 的镜像标签，一行一项 key=value。
ENVIRONMENT_SCRIPT = r"""
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1 | awk -F', ' '{print "gpu=" $1; print "gpu_driver=" $2}'
  echo "cuda=$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | awk '{print $3}')"
fi
echo "image=$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n 's/^COLAB_RELEASE_TAG=//p')"
"""

# 运行时上：按 commit 从公开仓库取代码（训练段记录里的 commit 才是真的）到这个 commit 自己的目录。先把仓库的 main 连同
# 全部历史取下来，记成 refs/remotes/origin/main：正式训练的启动条件第 1、2 条按它核对 commit 和公开的那几个文件已经推到
# main。再取这个 commit（在 main 上的已经取到了；不在 main 上的试跑 commit 也取得到，只是过不了第 1 条），检出成游离的
# HEAD，工作区干净。只重做这一个目录。
CODE_SCRIPT = r"""
set -euo pipefail
repository=$1 commit=$2 code=$3
rm -rf "$code"
mkdir -p "$(dirname "$code")"
git init -q "$code"
git -C "$code" fetch -q "$repository" "+refs/heads/main:refs/remotes/origin/main"
git -C "$code" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$code" fetch -q "$repository" "$commit"
git -C "$code" checkout -q --detach "$commit"
test "$(git -C "$code" rev-parse HEAD)" = "$commit"
"""

# 运行时上：取代码（CODE_SCRIPT），装 uv 和依赖，核对 torch 能用显卡。每个 commit 一个目录、各装各的依赖；别的任务准备
# 好的不动。
SETUP_SCRIPT = CODE_SCRIPT + r"""
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
export PATH=$HOME/.local/bin:$PATH
cd "$code"
uv sync --no-dev --frozen -q
.venv/bin/python - <<'PY'
import importlib.metadata
import torch
print("torch=" + torch.__version__)
try:
    print("triton=" + importlib.metadata.version("triton"))
except importlib.metadata.PackageNotFoundError:
    print("triton=")
print("cuda_available=" + str(torch.cuda.is_available()))
PY
echo SETUP_OK
"""

# 运行时上：解开传上来、比过 SHA-256 的程序包。游戏包解到 <根目录>/game；宿主包解到它自己的目录（按包的 SHA-256 分），
# 再核对宿主能载入游戏（游戏包先解）。只重做这一个目录，别的任务准备好的不动。
PACKAGE_SCRIPT = r"""
set -euo pipefail
root=$1 package=$2 target=$3 kind=$4
rm -rf "$target"
mkdir -p "$target"
if [ "$kind" = host ]; then
  tar -xzf "$package" -C "$target"
  rm -f "$package"
  chmod +x "$target/neowmind-host"
  NEOWMIND_GAME_DIR="$root/game" "$target/neowmind-host" list-interventions | tail -2
else
  tar -xf "$package" -C "$target"
  rm -f "$package"
fi
echo PACKAGE_OK
"""

# 运行时上：后台起训练命令，脱离这条 SSH；记下外层脚本和训练程序的进程号，训练程序退出时把退出码写进 train.exit。
# train.task 记着这一次起的是哪件任务的哪一次（控制端给的记号）：认回会话时只认当前任务这一次起的，上一件留下的退出码
# 不算到它头上。存档目录是暂存区（NEOWMIND_ARCHIVE_STAGING=1）：包由服务器拉走，换会话后新运行时上没有，归档不核对
# 它们都在。
LAUNCH_SCRIPT = r"""
set -euo pipefail
root=$1 code=$2 log=$3 task=$4
shift 4
rm -f "$root/train.exit" "$root/train.pid" "$root/train.runner"
printf '%s' "$task" > "$root/train.task.tmp"
mv "$root/train.task.tmp" "$root/train.task"
mkdir -p "$(dirname "$log")"
cat > "$root/run-train.sh" <<'EOF'
echo $$ > "$NWM_ROOT/train.runner"
cd "$NWM_CODE"
.venv/bin/python -m neowmind.train "$@" > "$NWM_LOG" 2>&1 &
echo $! > "$NWM_ROOT/train.pid"
wait $!
echo $? > "$NWM_ROOT/train.exit.tmp"
mv "$NWM_ROOT/train.exit.tmp" "$NWM_ROOT/train.exit"
EOF
NWM_ROOT=$root NWM_CODE=$code NWM_LOG=$log NEOWMIND_GAME_DIR=$root/game NEOWMIND_ARCHIVE_DIR=$root/archive NEOWMIND_ARCHIVE_STAGING=1 \
  NEOWMIND_DRIVE_RECEIPT=$root/drive-check.json \
  setsid nohup bash "$root/run-train.sh" "$@" </dev/null >/dev/null 2>&1 &
for _ in $(seq 300); do [ -s "$root/train.pid" ] && break; sleep 0.1; done
cat "$root/train.pid"
"""

# 运行时上：写凭证（正式训练的启动条件第 8 条，docs/training-design.md）。服务器这个会话起训练命令之前认定了 Drive 上的
# runs/<流名>/ 是这一遍的、往那里试写删掉都成了才写；会话开始的时刻按运行时的时钟算（现在减去会话已经开了的秒数）。
# 放在训练目录和存档目录之外：不随镜像带进下一个会话。
RECEIPT_SCRIPT = r"""
set -euo pipefail
python3 - "$@" <<'PY'
import json, os, sys, time
from datetime import datetime, timezone
root, stream, drive, elapsed, hours = sys.argv[1:]
started = datetime.fromtimestamp(time.time() - float(elapsed), timezone.utc).isoformat(timespec="seconds")
receipt = {"stream": stream, "archive": f"{root}/archive", "drive": drive, "session_started": started, "session_hours": float(hours)}
path = f"{root}/drive-check.json"
with open(path + ".tmp", "w") as file:
    json.dump(receipt, file)
os.replace(path + ".tmp", path)
PY
"""

# 运行时上：一个目录下每个文件（相对这个目录的路径）的 SHA-256，写成一个 JSON 对象；不跟链接，链接和别的不是普通文件的
# 记成 null。
DIGESTS_SCRIPT = r"""
set -euo pipefail
python3 - "$1" <<'PY'
import hashlib, json, os, sys
top = sys.argv[1]
found = {}
for directory, _, names in os.walk(top):
    for name in names:
        path = os.path.join(directory, name)
        relative = os.path.relpath(path, top).replace(os.sep, "/")
        if os.path.islink(path) or not os.path.isfile(path):
            found[relative] = None
            continue
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            while chunk := file.read(1 << 22):
                digest.update(chunk)
        found[relative] = digest.hexdigest()
print(json.dumps(found))
PY
"""

# 运行时上：第一行是当前任务训练命令的状态：exit <退出码>、running、vanished（进程没了也没留下退出码）、absent（这件
# 任务的这一次没起过）。train.task 记的不是给的记号时，那些文件是别的任务（或者这件任务之前那一次）留下的，算 absent；
# 没有 train.task 的是更新之前的控制端起的，只在记号是空的（状态里还没记过记号）时认。训练程序刚退出、外层脚本还没写下
# 退出码的那一刻也算 running。第二行是已经写下记录的最新训练段（没有就空着）。
POLL_SCRIPT = r"""
root=$1 out=$2 task=$3
alive() { [ -s "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }
if [ -f "$root/train.task" ]; then [ "$(cat "$root/train.task")" = "$task" ] && mine=1 || mine=
else [ -z "$task" ] && mine=1 || mine=
fi
if [ -z "$mine" ]; then echo absent
elif [ -f "$root/train.exit" ]; then echo "exit $(cat "$root/train.exit")"
elif alive "$root/train.pid" || alive "$root/train.runner"; then echo running
# 外层脚本可能刚在上面两次查看之间写下退出码、退出了：再看一次退出码，才算不见了。
elif [ -f "$root/train.exit" ]; then echo "exit $(cat "$root/train.exit")"
elif [ -s "$root/train.pid" ]; then echo vanished
else echo absent
fi
newest=$(ls -d "$out"/segment-*/segment.json 2>/dev/null | tail -1)
[ -n "$newest" ] && basename "$(dirname "$newest")" || echo
"""

# 运行时上：训练目录里还在的一局一个文件的那几种目录（records、states、decisions，它们不进镜像），各自的文件数和字节数，
# NUL 分隔：<相对路径>\0<文件数> <字节数>\0。数不出来（find 出错）时整个脚本失败，不当成空目录。
UNARCHIVED_SCRIPT = r"""
set -o pipefail
out=$1
[ -d "$out" ] || exit 0
cd "$out"
find . -type d \( -name records -o -name states -o -name decisions \) -prune -print0 |
while IFS= read -r -d '' directory; do
  counts=$(find "$directory" -type f -printf '%s\n' | awk '{n++; s+=$1} END {printf "%d %d", n, s}') || exit 1
  printf '%s\0%s\0' "${directory#./}" "$counts"
done
"""

# 运行时上：补做训练程序收场时没做成的归档，用这件任务的 commit 的代码目录（更新之前的控制端准备的会话里代码在
# <根目录>/src）。运行时上的存档目录是暂存区（包由服务器拉走），和起训练时一样标明，归档不核对归档索引列着的包都在那里。
ARCHIVE_SCRIPT = r"""
set -euo pipefail
root=$1 out=$2 code=$3
[ -x "$code/.venv/bin/python" ] || code=$root/src
cd "$code"
NEOWMIND_ARCHIVE_DIR="$root/archive" NEOWMIND_ARCHIVE_STAGING=1 .venv/bin/python -m neowmind.retention archive --out "$out" >/dev/null
"""


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


class ControlError(Exception):
    """接着做下去会丢数据或者白花钱，要停下等作者。"""


class RemoteError(Exception):
    """在运行时上执行的命令失败了，或者连接断了。"""


class AuthError(ControlError):
    """Colab 授权出错：不再列会话、不再发请求、不停会话（停了也确认不了），停下等作者。"""


class TaskHalt(ControlError):
    """当前这件任务做不下去（不是整个控制端的事）：策略为 hold 时只停住队列，release 时停下等作者。"""


def check_name(value: object, what: str = "流名") -> str:
    """流名、任务名、控制端的名字都要能当一层目录的名字。"""
    if not isinstance(value, str) or not value or value in (".", "..") or STREAM_FORBIDDEN & set(value):
        raise ControlError(f"{what}要能当一层目录的名字：{value!r}")
    return value


def _arguments(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not all(isinstance(argument, str) for argument in value):
        raise ControlError("train_arguments 要写成字符串的列表")
    return tuple(value)


def safe_relative(name: str) -> bool:
    """运行时上来的相对路径能不能在服务器上用：不是绝对路径，没有空段、. 和 ..，没有控制字符。"""
    return (
        bool(name)
        and not name.startswith("/")
        and all(part not in ("", ".", "..") for part in name.split("/"))
        and not any(ord(character) < 32 or character == "\x7f" for character in name)
    )


def checkpoints(names: list[str]) -> list[tuple[int, str, str]]:
    """这些文件名里的检查点，按序号从小到大：（序号，种类，文件名）。"""
    found = []
    for name in names:
        match = CHECKPOINT_NAME.fullmatch(name)
        if match:
            found.append((int(match.group(1)), match.group(2), name))
    return sorted(found)


def newest_checkpoint(directory: Path) -> str | None:
    found = checkpoints(os.listdir(directory)) if directory.is_dir() else []
    return found[-1][2] if found else None


def rolled_away(relative: str, floor: int | None) -> bool:
    """按控制端的轮换规则 Drive 上已经删了的文件：比训练目录里还有的续训检查点（最旧的序号是 floor）都旧的续训检查点。
    训练目录里一份续训检查点都没有（floor 是 None）时不删。"""
    folder, _, name = relative.partition("/")
    found = checkpoints([name]) if folder == "checkpoints" and floor is not None else []
    return bool(found) and found[0][1] == "resume" and found[0][0] < floor


def run_files(result: dict) -> list[str]:
    """一组评完时评测端写下的每局文件，相对评测结果的目录。照 neowmind/evaluator.py：宿主打完一局写对局记录和状态摘要，
    宿主崩溃（计为输）的局不写；评测端在这局有网络决策时写决策细节，没有时不写。"""
    files = []
    for run in result["runs"]:
        name = f"run-{run['run_id']:016x}"
        if run["end_reason"] != END_HOST_CRASH:
            files += [f"records/{name}.record", f"states/{name}.states"]
        if run["client_decisions"]:
            files.append(f"decisions/{name}.decisions")
    return files


def newest_record(out: Path) -> dict | None:
    """训练命令最后收场的那一份记录：训练段的记录和评测模式每次启动的记录（含开评之前的复评）里，收场时刻最晚的那一份。"""
    paths = [path for path in out.glob("segment-*/segment.json") if SEGMENT_NAME.fullmatch(path.parent.name)]
    paths += out.glob("evaluations/*/session-*.json")
    paths += out.glob("evaluations/*/rechecks/recheck-*/session-*.json")
    newest = None
    for path in paths:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if newest is None or (record.get("ended_at") or 0) >= (newest.get("ended_at") or 0):
            newest = record
    return newest


def reached_steps(out: Path) -> int:
    """训练目录的检查点索引（archive.json，训练程序每轮和收场时更新）里最多的累计模拟步。"""
    try:
        index = json.loads((out / "archive.json").read_text(encoding="utf-8")).get("checkpoints", {})
    except (OSError, ValueError):
        return 0
    return max((entry.get("simulation_steps") or 0 for entry in index.values()), default=0)


def judge_exit(code: int, record: dict | None, requested: str | None, reached: int, target: int) -> tuple[str, str]:
    """训练命令退出之后怎么办：complete 走完了，continue 换一台接着训，halt 停下等作者；连同说明。看的是最后收场的那份
    记录和检查点走到的步数，不看有没有要它停：停下的信号和走到目标撞在一起时，走到了目标就是走完了；撞在半路的评测点上
    （那一段以走到目标收场，目标只是评测点）还没走完。"""
    result = record.get("result") if record else None
    if record and "segment" in record:
        where = f"训练段 {record['segment']}"
    elif record:
        where = f"评测 {Path(str(record.get('checkpoint'))).name}"
    else:
        where = "训练命令"
    if code != 0:
        detail = record.get("detail") if record else None
        return "halt", f"训练命令退出码 {code}，{where} 以 {result} 收场" + (f"：{detail}" if detail else "")
    reserve = record.get("stop_reason") if record else None
    if reserve:
        return "halt", f"{where} 因留存余量停下：{reserve}"
    if result == "stopped":
        if requested:
            return "continue", f"{where} 按要求停下"
        return "continue", f"{where} 没人要它停却停下了（运行时可能在收回），换一台接着训"
    if result == RESULT_PROBE:
        return "complete", f"{where} 以 {result} 收场，信号检查或预查走完了"
    if reached < target:
        if requested:
            return "continue", f"{where} 以 {result} 收场时按要求停下，检查点走到 {reached}，目标 {target}，换一台接着训"
        return "halt", f"训练命令自己退出了，{where} 以 {result} 收场，检查点却只走到 {reached}，目标 {target}"
    return "complete", f"{where} 以 {result} 收场，检查点走到 {reached}，训练命令走完了"


# 任务描述里能写的项；不写 host_package 用控制端配置里的。
TASK_FIELDS = (
    "name", "stream", "commit", "train_arguments", "fork_from", "host_package",
    "lockstep_pass", "permutation_pass", "qualification_checkpoint", "qualification_records",
)  # fmt: skip
# 正式训练的启动条件要的几样输入：任务描述（单流配置是配置）里的项 → 训练命令的参数、是不是目录。服务器上的文件（记录
# 目录连同它下面各轮的子目录）由控制端每次起训练之前传到运行时上这件任务的 inputs 目录（见 Controller.remote_inputs），
# 在训练目录和存档目录之外：不进镜像、存档和 Drive。
LAUNCH_INPUTS = {
    "lockstep_pass": ("--lockstep-pass", False),
    "permutation_pass": ("--permutation-pass", False),
    "qualification_checkpoint": ("--qualification-checkpoint", False),
    "qualification_records": ("--qualification-records", True),
}
POLICIES = ("release", "hold")


@dataclass(frozen=True)
class Config:
    """服务器上的配置，路径是相对配置文件所在目录的。有两种：

    - 控制端配置（写了 name）：管一个任务队列。账号、抢卡、会话、连接、Drive、通知、程序包、仓库、运行时根目录和策略写在
      这里；每件任务的流名、commit、训练命令的参数、fork_from、正式训练的几样输入（LAUNCH_INPUTS）和可选的宿主包写在
      任务描述里，用 submit 投进队列。
    - 单流配置（写了 stream、没写 name）：更新之前的写法，当成只有一件训练任务、策略为 release 的队列。

    控制端给每件任务用的是控制端配置换上任务描述那几项之后的一份（for_task），和单流配置一样有流名。"""

    home: Path  # 服务器上控制端的目录：packages/、runs/<流名>/、controllers/<名字>/、ssh/
    drive: str  # rclone 的目标，例如 neowmind-drive:NeowMind；每条流放在它下面的 runs/<流名>/
    identity: Path  # 给 colab ssh 的私钥
    stream: str = ""
    commit: str = ""
    train_arguments: tuple[str, ...] = ()
    fork_from: Path | None = None  # 分出的试跑的来源：服务器上另一条运行的一份检查点；控制端传到运行时上、给 --fork-from
    # 正式训练的几样输入（见 LAUNCH_INPUTS）：服务器上的文件或目录，控制端每次起训练之前传到运行时上、给对应的参数。
    lockstep_pass: Path | None = None
    permutation_pass: Path | None = None
    qualification_checkpoint: Path | None = None
    qualification_records: Path | None = None
    name: str | None = None  # 控制端的名字：会话层的状态和队列在 <home>/controllers/<名字>/ 下；单流配置不写
    policy: str = "release"  # 队列空了：release 放卡、控制端结束；hold 留着卡等下一件
    idle_alert_minutes: float = 20.0  # hold 时卡空着，每隔这么久通知一次
    idle_release_minutes: float = 60.0  # hold 时卡空了这么久就放掉
    push_url_file: Path | None = None  # 放 Uptime Kuma push 地址的文件；没有就不推
    info_push_url_file: Path | None = None  # 放播报用的另一个 Uptime Kuma push 地址的文件；没有就不播报
    host_package: str = "neowmind-host.tar.gz"
    game_package: str = "sts2-v0.111.1.tar"
    gpu: str = "G4"
    lanes: int = 8
    grab_period_seconds: float = 55.0
    grab_alert_hours: float = 2.0
    session_prefix: str = "neowmind"
    session_hours: float = 23.0
    sync_minutes: float = 10.0
    stop_timeout_minutes: float = 45.0
    backlog_alert_gb: float = 20.0  # 服务器上拉来了还没传到 Drive 的超过这么多 GiB 时通知
    reconnect_seconds: float = 120.0
    poll_seconds: float = 30.0
    heartbeat_seconds: float = 60.0
    repository: str = "https://github.com/qiyi71w/NeowMind"
    remote_root: str = "/content"
    colab: str = "colab"
    ssh: str = "ssh"
    rsync: str = "rsync"
    rclone: str = "rclone"

    @classmethod
    def load(cls, path: Path) -> Config:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ControlError("配置要写成一个 JSON 对象")
        base = path.resolve().parent
        known = set(cls.__dataclass_fields__)
        unknown = set(raw) - known
        if unknown:
            raise ControlError(f"配置里有不认识的项：{', '.join(sorted(unknown))}")
        for name in ("home", "identity", "push_url_file", "info_push_url_file", "fork_from", *LAUNCH_INPUTS):
            if raw.get(name) is not None:
                raw[name] = base / Path(raw[name]).expanduser()
        raw["train_arguments"] = _arguments(raw.get("train_arguments", ()))
        config = cls(**raw)
        config.check()
        return config

    @property
    def legacy(self) -> bool:
        """单流配置：没写控制端的名字。"""
        return self.name is None

    def check(self) -> None:
        """控制端配置或单流配置合不合格；不合格抛 ControlError。"""
        # 仓库地址会原样送到运行时上，运行时别人也看得见：地址里不能带凭据。
        repository = urllib.parse.urlsplit(self.repository)
        if repository.scheme != "https" or repository.username is not None or repository.password is not None or repository.query:
            raise ControlError(f"repository 要写不带凭据的 https 地址：{repository.scheme}://{repository.hostname}{repository.path}")
        # Drive 上的位置会写进运行时上的凭证：rclone 的连接串（:后端,参数:路径、remote,参数:路径）能带授权参数，只收配好的 remote。
        remote, separator, _ = self.drive.partition(":")
        if separator and (not remote or "," in remote):
            raise ControlError("drive 要写 rclone 配好的 remote（<remote>:<路径>），不能写带参数的连接串")
        if self.policy not in POLICIES:
            raise ControlError(f"policy 只能是 {' 或 '.join(POLICIES)}：{self.policy!r}")
        if not (self.idle_alert_minutes > 0 and self.idle_release_minutes > 0):
            raise ControlError("idle_alert_minutes、idle_release_minutes 要大于 0")
        if self.legacy:
            if self.policy != "release":
                raise ControlError("单流配置的策略只能是 release：要留着卡，写一份控制端配置（name），把这一遍作为任务投进去")
            self.check_task()
            return
        check_name(self.name, "控制端的名字")
        given = [field for field in ("stream", "commit", "train_arguments", "fork_from", *LAUNCH_INPUTS) if getattr(self, field)]
        if given:
            raise ControlError(f"控制端配置里不写 {', '.join(given)}：它们写在任务描述里，用 submit 投进队列")
        self._check_packages()

    def check_task(self) -> None:
        """一件任务（单流配置，或者换上任务描述之后的那一份）合不合格；不合格抛 ControlError。"""
        check_name(self.stream)
        if not isinstance(self.commit, str) or not COMMIT.fullmatch(self.commit):
            raise ControlError(f"commit 要写完整的 40 位 SHA：{self.commit}")
        given = {argument.split("=", 1)[0] for argument in self.train_arguments}
        if "--fork-from" in given:
            raise ControlError("--fork-from 由控制端给，train_arguments 里不能写：分出的来源写在配置的 fork_from 里")
        for field, (flag, _) in LAUNCH_INPUTS.items():
            # 更新之前的单流配置和已经投进队列的任务把运行时上的路径直接写在参数里，照旧能用；和对应的项一起写时不知道用
            # 哪一份，拒绝。新投的任务只认那几项（见 load_task）。
            if flag in given and getattr(self, field) is not None:
                raise ControlError(f"{flag} 和 {field} 只能写一处：{field} 由控制端传上去、给 {flag}")
        reserved = {"--host", "--out", "--stream"} & given
        if reserved:
            raise ControlError(f"{', '.join(sorted(reserved))} 由控制端给，train_arguments 里不能写")
        if self.target_steps <= 0:
            raise ControlError("--target-steps 要大于 0")
        self._check_packages()

    def _check_packages(self) -> None:
        # 程序包会原样送到运行时上：只能是 packages/ 里的文件名，不能指到服务器上别的文件。
        for name in (self.host_package, self.game_package):
            if not isinstance(name, str) or not name or name in (".", "..") or "/" in name or "\\" in name:
                raise ControlError(f"程序包只能写 packages/ 里的文件名：{name!r}")

    def for_task(self, task: dict) -> Config:
        """控制端配置换上一件任务的流名、commit、参数、fork_from、正式训练的几样输入和宿主包（任务描述没写宿主包时用控制端
        配置里的）；照单流配置的规则校验，不合格抛 ControlError。更新之前投的任务没有那几样输入，当成没给。"""
        paths = {field: Path(task[field]) if task.get(field) is not None else None for field in ("fork_from", *LAUNCH_INPUTS)}
        config = dataclasses.replace(
            self,
            stream=task["stream"],
            commit=task["commit"],
            train_arguments=_arguments(task["train_arguments"]),
            host_package=task.get("host_package") or self.host_package,
            **paths,
        )
        config.check_task()
        return config

    @property
    def target_steps(self) -> int:
        """这一遍的目标累计模拟步，取自 train_arguments 里的 --target-steps。"""
        arguments = list(self.train_arguments)
        for index, argument in enumerate(arguments):
            name, separator, value = argument.partition("=")
            if name == "--target-steps":
                try:
                    return int(value if separator else arguments[index + 1])
                except (IndexError, ValueError):
                    break
        raise ControlError("train_arguments 里要写 --target-steps <目标>")

    @property
    def run_directory(self) -> Path:
        return self.home / "runs" / self.stream

    @property
    def mirror(self) -> Path:
        """运行时训练目录的镜像（不含一局一个文件的那几种目录）：新会话从它接着训。"""
        return self.run_directory / "out"

    @property
    def stage(self) -> Path:
        """从运行时存档目录拉来、还没传到 Drive 的文件；传完只留宿主构建的包（新会话要放回去）。"""
        return self.run_directory / "archive"

    @property
    def dropped(self) -> Path:
        """拉镜像时从镜像里删掉、改掉的旧文件先挪到这里；之后从存档目录拉成功了才清掉（那时它们要么在存档里，要么不再
        需要）。拉存档前运行时没了，新会话把它们连同镜像一起放回去。"""
        return self.run_directory / "dropped"

    @property
    def remote_out(self) -> str:
        return f"{self.remote_root}/out/{self.stream}"

    @property
    def remote_archive(self) -> str:
        return f"{self.remote_root}/archive/runs/{self.stream}"

    @property
    def drive_run(self) -> str:
        return f"{self.drive.rstrip('/')}/runs/{self.stream}"

    @property
    def control_directory(self) -> Path:
        """会话层的状态（control.json、锁、停下和 resume 的标记、队列、会话的 SSH 日志）放在这里：控制端配置是
        <home>/controllers/<名字>/；单流配置就是这条流的目录，和更新之前一样。"""
        return self.home / "controllers" / self.name if self.name else self.run_directory

    @property
    def remote_code(self) -> str:
        """运行时上这件任务的 commit 的代码目录：每个 commit 一个，各装各的依赖。"""
        return f"{self.remote_root}/code/{self.commit}"

    @property
    def remote_logs(self) -> str:
        """运行时上这条流的训练命令日志的目录。"""
        return f"{self.remote_root}/logs/{self.stream}"

    @property
    def remote_restored(self) -> str:
        """运行时上的标记：这个会话里这条流的训练目录放回完了（放在训练目录外，不进镜像）。有它，运行时上的训练目录才算
        权威的那份（见 prepare）。"""
        return f"{self.remote_root}/restored/{self.stream}"


def load_task(path: Path, controller: Config) -> dict:
    """读一份任务描述，照单流配置的规则校验（流名、40 位 commit、--target-steps、控制端给的参数不能写、fork_from 和正式
    训练的几样输入写在任务描述里），再看那几样输入在不在、读不读得了（见 launch_inputs），返回投进队列的那一份：fork_from
    和那几样输入换成绝对路径（相对任务描述所在的目录）。不合格抛 ControlError。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ControlError("任务描述要写成一个 JSON 对象")
    unknown = set(raw) - set(TASK_FIELDS)
    if unknown:
        raise ControlError(f"任务描述里有不认识的项：{', '.join(sorted(unknown))}（只认 {', '.join(TASK_FIELDS)}）")
    missing = [field for field in ("name", "stream", "commit", "train_arguments") if field not in raw]
    if missing:
        raise ControlError(f"任务描述里要写 {', '.join(missing)}")
    paths = {}
    for field in ("fork_from", *LAUNCH_INPUTS):
        value = raw.get(field)
        if value is not None and not isinstance(value, str):
            raise ControlError(f"{field} 要写成路径：{value!r}")
        paths[field] = str(path.resolve().parent / Path(value).expanduser()) if value is not None else None
    task = {
        "name": check_name(raw["name"], "任务名"),
        "stream": raw["stream"],
        "commit": raw["commit"],
        "train_arguments": list(_arguments(raw["train_arguments"])),
        **paths,
        "host_package": raw.get("host_package"),
    }
    given = {argument.split("=", 1)[0] for argument in task["train_arguments"]}
    written = [flag for flag, _ in LAUNCH_INPUTS.values() if flag in given]
    if written:
        raise ControlError(f"{'、'.join(written)} 由控制端给，train_arguments 里不能写：写在任务描述的 {'、'.join(f for f, (flag, _) in LAUNCH_INPUTS.items() if flag in written)} 里")
    launch_inputs(controller.for_task(task))
    return task


def launch_inputs(config: Config) -> list[tuple[str, str, Path, list[tuple[Path, str]]]]:
    """一件任务给训练命令的输入（见 LAUNCH_INPUTS），没给的不算：每样是参数、它在运行时上这件任务的 inputs 目录下的位置
    （文件是 <参数名>/<文件名>，目录是 <参数名>）、服务器上的那一份（链接跟到指向的那一份），以及要传的普通文件和它们在
    inputs 目录下的位置。文件用指向的那份的文件名。不在、读不了、不是普通文件（目录里有不是普通文件的东西）时抛
    ControlError。"""
    found = []
    for field, (flag, directory) in LAUNCH_INPUTS.items():
        given = getattr(config, field)
        if given is None:
            continue
        place = flag.removeprefix("--")
        try:
            local = given.resolve(strict=True)
            if directory:
                files = _tree_files(local, place)
            elif local.is_file():
                place = f"{place}/{local.name}"
                files = [(local, place)]
            else:
                raise OSError("不是普通文件")
            unreadable = [str(file) for file, _ in files if not os.access(file, os.R_OK)]
            if unreadable:
                raise OSError(f"读不了 {'、'.join(unreadable[:3])}")
            _check_input_content(field, local, files)
        except (OSError, RuntimeError) as error:  # Python 3.12 遇到成环的链接抛 RuntimeError
            raise ControlError(f"{field} 在服务器上不在或读不了：{given}（{error}）") from error
        except ValueError as error:
            raise ControlError(f"{field} 不是它该是的那种文件，不传：{given}（{error}）") from error
        found.append((flag, place, local, files))
    return found


# 正式训练的输入在传到运行时之前先看内容：运行时上的文件这个 Colab 账号的共用者也看得到，配错了路径（比如指到私钥或通知
# 地址）不能把服务器上的东西送上去。两份通过记录是 JSON，check 一项分别是 lockstep（neowmind.lockstep_all 写的）和
# permutation（宿主的 check-permutation 写的）；资格检查点是 torch.save 写的 zip（条目都在同一个顶层目录下，里面有
# data.pkl 和 version）；记录目录里只有 <16 位十六进制>-<16 位十六进制>/<钥匙的 SHA-256>.json，每份是 key_name 等于
# 文件名的 JSON（照 neowmind/qualification.py）。
PASS_CHECKS = {"lockstep_pass": "lockstep", "permutation_pass": "permutation"}
QUALIFICATION_RECORD = re.compile(r"[0-9a-f]{16}-[0-9a-f]{16}/([0-9a-f]{64})\.json")


def _json_object(path: Path) -> dict:
    try:
        found = json.loads(path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path.name} 读不成 JSON") from error
    if not isinstance(found, dict):
        raise ValueError(f"{path.name} 不是一个 JSON 对象")
    return found


def _check_input_content(field: str, local: Path, files: list[tuple[Path, str]]) -> None:
    """一样输入的内容像不像它该是的那种文件（见上）；不像时抛 ValueError。"""
    if field in PASS_CHECKS:
        if _json_object(local).get("check") != PASS_CHECKS[field]:
            raise ValueError(f"不是 check 为 {PASS_CHECKS[field]} 的通过记录")
    elif field == "qualification_checkpoint":
        if not _is_torch_archive(local):
            raise ValueError("不是 torch.save 写的检查点")
    else:
        for path, _ in files:
            relative = path.relative_to(local).as_posix()
            matched = QUALIFICATION_RECORD.fullmatch(relative)
            if matched is None:
                raise ValueError(f"{relative} 不是通过记录（记录目录里只能有 <资格检查点>-<种子文件>/<钥匙>.json）")
            if _json_object(path).get("key_name") != matched.group(1):
                raise ValueError(f"{relative} 不是通过记录：key_name 和文件名对不上")


def _is_torch_archive(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
    except zipfile.BadZipFile:
        return False
    tops = {name.split("/", 1)[0] for name in names}
    return len(tops) == 1 and {f"{top}/{member}" for top in tops for member in ("data.pkl", "version")} <= names


def _tree_files(top: Path, place: str) -> list[tuple[Path, str]]:
    """目录 top 下的普通文件（跟着链接走）和它们在 place 下的位置。不是目录、有读不了的目录、有不是普通文件的东西、目录
    链接成环时抛 OSError。"""
    if not top.is_dir():
        raise OSError("不是目录")

    def fail(error: OSError) -> None:
        raise error

    files, seen = [], set()
    for directory, _, names in os.walk(top, onerror=fail, followlinks=True):
        real = os.path.realpath(directory)
        if real in seen:
            raise OSError(f"{directory} 是链接成环或者重复的目录")
        seen.add(real)
        for name in sorted(names):
            path = Path(directory, name)
            if not path.is_file():
                raise OSError(f"{path} 不是普通文件")
            files.append((path, f"{place}/{path.relative_to(top).as_posix()}"))
    return files


def _session_layer() -> dict:
    return {
        "halted": None,
        "session": None,
        "grabbing": None,
        "sessions": [],
        "losses": {"count": 0, "checkpoint": None},
        "current": None,
        "held": None,
        "idle_since": None,
        "tasks": [],
    }


def _stream_layer() -> dict:
    return {"completed": None, "finishing": None}


class State:
    """控制端的一份状态，整份替换着写；文件里没有的项按默认补上，别的项原样留着。

    - 会话层（控制端目录下的 control.json）：停下等作者、抢卡的前缀、当前会话、各会话的记录、连续丢失的次数（连同按的
      是哪条流）、当前任务（连同这一次起训练给的记号）、队列停住的原因、空闲的起点、做过的任务。
    - 流层（runs/<流名>/control.json）：走完了、走完了等最终索引核对。

    单流配置两层在同一份文件里（runs/<流名>/control.json），和更新之前一样。"""

    def __init__(self, path: Path, defaults: dict) -> None:
        self.path = path
        self.data = defaults
        if path.exists():
            self.data.update(json.loads(path.read_text(encoding="utf-8")))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_name(self.path.name + ".tmp")
        partial.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(partial, self.path)


def session_state(config: Config) -> State:
    """会话层的状态；单流配置连同流层在同一份文件里。"""
    defaults = {**_session_layer(), **_stream_layer()} if config.legacy else _session_layer()
    return State(config.control_directory / "control.json", defaults)


class Queue:
    """一个控制端的任务队列：控制端目录下 queue/ 里每件任务一份 JSON，文件名是投的时刻（纳秒）加任务名，按文件名排就是
    投的顺序。正在做的那件做完才删。投、撤和控制端取下一件都锁着 queue.lock，写入先写临时文件再换名。"""

    def __init__(self, directory: Path) -> None:
        self.directory = directory / "queue"
        self.lock_path = directory / "queue.lock"

    @contextlib.contextmanager
    def locked(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def entries(self) -> dict[str, dict | None]:
        """排着的任务（含正在做的那件）：记号（文件名去掉 .json）→ 任务，按投的顺序。一时读不了的那份照样列着、值是
        None：读不了不等于撤掉了。"""
        found: dict[str, dict | None] = {}
        for path in sorted(self.directory.glob("*.json")) if self.directory.is_dir() else []:
            try:
                found[path.stem] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                log(f"队列里的 {path.name} 这一次读不了，下一轮再读：{error}")
                found[path.stem] = None
        return found

    def add(self, task: dict) -> str:
        identifier = f"{time.time_ns():020d}-{task['name']}"
        partial = self.directory / f".{identifier}.tmp"
        partial.write_text(json.dumps(task, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(partial, self.directory / f"{identifier}.json")
        return identifier

    def remove(self, identifier: str) -> None:
        (self.directory / f"{identifier}.json").unlink(missing_ok=True)


class Notifier:
    """Uptime Kuma 的 push 监控：正常时定时推 up，出事推 down 带说明；控制端死了推送停了，Kuma 超时判 DOWN。"""

    def __init__(self, url: str | None, interval: float) -> None:
        self.url = url
        self.interval = interval
        self.status = "启动"
        self.alerts: list[str] = []
        self._quiet_until = 0.0
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None

    def push(self, status: str, message: str) -> None:
        if not self.url:
            return
        kuma_push(self.url, status, message)

    def start(self) -> None:
        def beat() -> None:
            while not self._stopped.wait(self.interval):
                if time.monotonic() >= self._quiet_until:
                    self.push("up", self.status)

        self._thread = threading.Thread(target=beat, daemon=True)
        self._thread.start()

    def alert(self, message: str) -> None:
        """出事：推一次 down；之后两分钟不推 up，让 Kuma 记下这次 DOWN。"""
        log(f"通知：{message}")
        self.alerts.append(message)
        self.push("down", message)
        self._quiet_until = time.monotonic() + 120

    def halt(self, message: str) -> None:
        """停下等作者：推 down，之后不再推 up。"""
        self._stopped.set()
        self.alert(message)


def kuma_push(url: str, status: str, message: str, *, timeout: float = 15) -> None:
    """推一次 Uptime Kuma push 监控；说明截到 250 字以内。推不出去只记日志。"""
    query = urllib.parse.urlencode({"status": status, "msg": message[:250], "ping": ""})
    try:
        # 状态页前面的 Cloudflare 拒绝 Python-urllib 的默认 User-Agent（403）。
        request = urllib.request.Request(f"{url}?{query}", headers={"User-Agent": "neowmind-colab-control/1"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
    except OSError as error:
        log(f"推送通知失败：{error}")


class Broadcaster:
    """播报：抢到卡、任务结束、放卡推到另一个 Uptime Kuma push 监控（info_push_url_file），和主监控分开。每条先推一次 up，
    再推 down 带说明，过 gap 秒推回 up：监控很久没收到推送、自己判了 DOWN 时，先推的 up 把它拉回 UP，这条 down 仍是一次
    状态变化，Kuma 会通知（已经是 UP 时这次 up 不是状态变化，不通知）。挨着来的排队依次推，不丢。在后台线程里推：推送
    失败、挂住都只影响播报，不挡控制端。"""

    gap = 120.0
    # 一次推送最多等这么久。
    timeout = 15.0

    def __init__(self, url: str | None, inbox: Path | None = None) -> None:
        self.url = url
        # 控制端之外的进程（cancel）留给这个控制端推的播报，一条一个文件（见 announce）。
        self.inbox = inbox
        self.sent: list[str] = []
        self._pending: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def post(self, message: str | Callable[[], str]) -> None:
        """排一条播报。message 可以是推的时候才生成说明的函数：查余额这类慢的事放到后台做。没配地址时什么都不做。"""
        if not self.url:
            return
        with self._lock:
            self._pending.put(message)
            self._start()

    def watch(self) -> None:
        """控制端运行期间看着 inbox：别的进程留下的播报也由这个线程和自己的按顺序推，一条的 down、up 不会被拆开。"""
        if not self.url or self.inbox is None:
            return
        with self._lock:
            self._start()

    def _start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while True:
            try:
                message = self._pending.get(timeout=1.0)
            except queue.Empty:
                self._drain_inbox()
                continue
            if message is None:
                self._drain_inbox()
                return
            self._push(message)

    def _drain_inbox(self) -> None:
        """按留下的先后推 inbox 里的播报：一次只取最早的一条，读出、删掉、推完再取下一条，还没推的一直留在盘上（close
        按盘上剩下的算要等多久）。读不了的那条记下、跳过。"""
        if self.inbox is None:
            return
        skipped: set[str] = set()
        while True:
            waiting = sorted(path for path in self.inbox.glob("*.txt") if path.name not in skipped)
            if not waiting:
                return
            path = waiting[0]
            try:
                text = path.read_text(encoding="utf-8")
                path.unlink()
            except OSError as error:
                log(f"读不了留下的播报 {path.name}：{error}")
                skipped.add(path.name)
                continue
            self._push(text)

    def _push(self, message: str | Callable[[], str]) -> None:
        try:
            text = message() if callable(message) else message
            log(f"播报：{text}")
            self.sent.append(text)
            kuma_push(self.url, "up", "准备播报", timeout=self.timeout)
            kuma_push(self.url, "down", text, timeout=self.timeout)
            time.sleep(self.gap)
            kuma_push(self.url, "up", "播报完", timeout=self.timeout)
        except Exception as error:  # 播报出错只记日志
            log(f"播报出错：{type(error).__name__}: {error}")

    def close(self) -> None:
        """控制端结束前：排着的播报（连同 inbox 里留下的）推完再走（等的时间有上限，推送挂住时不等下去）。"""
        with self._lock:
            thread, self._thread = self._thread, None
            if thread is None:
                return
            left = len(list(self.inbox.glob("*.txt"))) if self.inbox is not None and self.inbox.is_dir() else 0
            waiting = self._pending.qsize() + left + 1
            self._pending.put(None)
        thread.join(waiting * (self.gap + 3 * self.timeout))


def _read_url(path: Path | None) -> str | None:
    return path.read_text(encoding="utf-8").strip() if path else None


def announce(config: Config, message: str) -> None:
    """控制端之外（cancel）的一条播报。控制端在运行时留进它的 announcements/，由它的播报线程按顺序推（两个进程同时推会把
    一条的 down、up 拆开）；没在运行就在这里推完（要等约 gap 秒）。没配播报地址时什么都不做。"""
    url = _read_url(config.info_push_url_file)
    if not url:
        return
    directory = config.control_directory
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "control.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            inbox = directory / "announcements"
            inbox.mkdir(exist_ok=True)
            stamp = time.time_ns()
            partial = inbox / f".{stamp}.tmp"
            partial.write_text(message, encoding="utf-8")
            os.replace(partial, inbox / f"{stamp}.txt")
            return
    broadcaster = Broadcaster(url)
    broadcaster.post(message)
    broadcaster.close()


class Colab:
    """colab CLI：抢运行时、列会话、停会话、看余额。"""

    # 一次分配请求最多等这么久；服务器约 30 秒回 503。
    request_seconds = 120.0

    def __init__(self, binary: str) -> None:
        self.binary = binary

    def _run(self, *arguments: str, timeout: float = 120) -> subprocess.CompletedProcess:
        environment = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0"}
        return subprocess.run([self.binary, *arguments], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, env=environment)

    def new(self, name: str, gpu: str) -> tuple[str, str]:
        """抢一台：ok、auth（授权出错）、too_many（账号同时持有的运行时到上限了）、busy（没容量或超时）。"""
        try:
            done = self._run("new", "-s", name, "--gpu", gpu, timeout=self.request_seconds)
        except subprocess.TimeoutExpired:
            return "busy", "timeout"
        output = done.stdout + done.stderr
        if done.returncode == 0:
            return "ok", output
        if AUTH_ERROR.search(output):
            return "auth", output
        if TOO_MANY_ASSIGNMENTS.search(output):
            return "too_many", output
        return "busy", output

    def sessions(self) -> list[str] | None:
        """账号现有的会话；没列出来（超时、出错）返回 None，不当成一个都没有。授权出错抛 AuthError。"""
        try:
            done = self._run("sessions")
        except subprocess.TimeoutExpired:
            return None
        if done.returncode != 0:
            output = (done.stderr + done.stdout).strip()[-300:]
            if AUTH_ERROR.search(output):
                raise AuthError(f"Colab 授权出错：{output}")
            log(f"列会话失败（{done.returncode}）：{output}")
            return None
        return SESSION_LINE.findall(done.stdout)

    def stop(self, name: str) -> None:
        """发一次停；停没停掉由列会话确认。"""
        try:
            done = self._run("stop", "-s", name)
        except subprocess.TimeoutExpired:
            log(f"停会话 {name} 超时")
            return
        if done.returncode != 0:
            log(f"停会话 {name} 失败（{done.returncode}）：{(done.stderr or done.stdout).strip()[-300:]}")

    def balance(self) -> str | None:
        try:
            match = BALANCE.search(self._run("usage").stdout)
        except subprocess.TimeoutExpired:
            return None
        return match.group(1) if match else None


class Connection:
    """服务器到一台运行时的唯一一条 SSH 连接：OpenSSH 的连接复用，ProxyCommand 是 colab ssh --proxy-mode。主连接挂着就是
    运行时的存活信号；执行命令、rsync 都走它，不另开第二条（一台运行时同一时刻只允许一条）。"""

    def __init__(self, config: Config, session: str, log_path: Path) -> None:
        self.config = config
        self.session = session
        self.socket = config.home / "ssh" / f"{session}.sock"
        self.log_path = log_path
        self.master: subprocess.Popen | None = None

    def _base(self) -> list[str]:
        # 不转发 agent、X11 和端口：运行时上的 root 别人也拿得到。
        return [
            self.config.ssh,
            "-o", f"ControlPath={self.socket}",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR",
            "-o", "ForwardAgent=no",
            "-o", "ForwardX11=no",
            "-o", "ClearAllForwardings=yes",
            "-o", "IdentitiesOnly=yes",
            "-i", str(self.config.identity),
        ]  # fmt: skip

    def client(self) -> list[str]:
        """走主连接执行命令的 ssh：主连接不在时直接失败，不自己再连（ProxyCommand 换成 false，用户配置里的也不用）。"""
        return [*self._base(), "-o", "ControlMaster=no", "-o", "BatchMode=yes", "-o", "ProxyCommand=false"]

    def rsh(self) -> str:
        """给 rsync -e 的：走主连接，不另开。"""
        return shlex.join(self.client())

    def open(self, within: float, force: bool = False) -> bool:
        """起主连接，within 秒内连不上算失败。force 时 colab ssh 带 --force：先断掉运行时上已有的 SSH 会话再连。断线后
        Colab 那边可能还当旧连接活着，按名字重连会被拒（HTTP 429，同一时刻只允许一条）；运行时上 setsid 起的训练命令不受影响。"""
        self.close()
        self.socket.parent.mkdir(parents=True, exist_ok=True)
        self.socket.unlink(missing_ok=True)
        proxy = shlex.join([self.config.colab, "ssh", "--proxy-mode", *(["--force"] if force else []), "-s", self.session, "-i", str(self.config.identity)])
        command = [
            *self._base(),
            "-o", f"ProxyCommand={proxy}",
            "-o", "ControlMaster=yes",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4",
            "-N", SSH_HOST,
        ]  # fmt: skip
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "ab") as errors:
            self.master = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors)
        deadline = time.monotonic() + within
        while time.monotonic() < deadline:
            if self.master.poll() is not None:
                return False
            if self._check():
                return True
            time.sleep(0.5)
        self.close()
        return False

    def _check(self) -> bool:
        done = subprocess.run([*self._base(), "-O", "check", SSH_HOST], stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
        return done.returncode == 0

    def alive(self) -> bool:
        return self.master is not None and self.master.poll() is None and self._check()

    def close(self) -> None:
        if self.master is None:
            return
        if self.master.poll() is None:
            subprocess.run([*self._base(), "-O", "exit", SSH_HOST], stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
            try:
                self.master.wait(10)
            except subprocess.TimeoutExpired:
                self.master.kill()
                self.master.wait()
        self.master = None

    def run(self, command: str, *, input: str | None = None, timeout: float = 600) -> str:
        """在运行时上执行一条 shell 命令，返回标准输出；失败抛 RemoteError。"""
        try:
            done = subprocess.run(
                [*self.client(), "-T", SSH_HOST, command],
                input=input,
                capture_output=True,
                text=True,
                timeout=timeout,
                stdin=None if input is not None else subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as error:
            raise RemoteError(f"运行时上的命令超时：{command[:80]}") from error
        if done.returncode != 0:
            raise RemoteError(f"运行时上的命令失败（{done.returncode}）：{command[:80]}：{(done.stderr or done.stdout).strip()[-500:]}")
        return done.stdout

    def script(self, body: str, *arguments: str, timeout: float = 600) -> str:
        return self.run("bash -s -- " + shlex.join(arguments), input=body, timeout=timeout)

    def rsync(self, *arguments: str, timeout: float = 3600) -> None:
        # --timeout：连接卡住 5 分钟没动静就算失败，下一轮再拉，不一直挂着。
        # --modify-window=-1：修改时刻比到纳秒。默认只比到秒，大小一样、同一秒里改过的文件会被当成没变。
        command = [self.config.rsync, "-a", "--modify-window=-1", "--timeout=300", "-e", self.rsh(), *arguments]
        try:
            done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise RemoteError("rsync 超时") from error
        if done.returncode != 0:
            raise RemoteError(f"rsync 失败（{done.returncode}）：{done.stderr.strip()[-500:]}")

    def remote(self, path: str) -> str:
        return f"{SSH_HOST}:{path}"


# rclone 传 Drive 的参数：每个 client_id 默认每秒 10 次请求，限在 8 次以内；大文件按 64 MiB 分块传；连接卡住 5 分钟没
# 动静就重试，整次失败了下一轮再传。
RCLONE_FLAGS = (
    "--transfers", "4",
    "--checkers", "8",
    "--tpslimit", "8",
    "--drive-chunk-size", "64M",
    "--contimeout", "60s",
    "--timeout", "5m",
    "--retries", "5",
    "--low-level-retries", "20",
)  # fmt: skip

# 控制端往 Drive 试写的空文件名的前缀（Drive.probe）。删不掉留在那里时，认领目录（_drive_owned）不把它当成那里已有的东西。
DRIVE_PROBE_PREFIX = ".neowmind-probe-"


class Drive:
    """rclone 写 Google Drive（也可以是 rclone 认的任何目标）。"""

    def __init__(self, binary: str, target: str) -> None:
        self.binary = binary
        self.target = target

    def _run(self, *arguments: str, timeout: float = 12 * 3600) -> subprocess.CompletedProcess:
        """超时抛 RemoteError：Drive 不回话和出错一样，只是这一次查不了、传不了。"""
        command = [self.binary, *arguments[:1], *RCLONE_FLAGS, *arguments[1:]]
        try:
            return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise RemoteError(f"rclone {arguments[0]} 超时（{timeout:g} 秒）") from error

    def upload(self, source: Path, relatives: list[str]) -> None:
        """把 source 下的这几个文件传到目标下同样的位置，再按哈希核对；失败抛 RemoteError。"""
        listing = source.parent / f".{source.name}-upload.txt"
        listing.write_text("".join(f"{relative}\n" for relative in relatives), encoding="utf-8")
        try:
            for command in ("copy", "check"):
                extra = ["--one-way"] if command == "check" else []
                done = self._run(command, *extra, "--files-from-raw", str(listing), str(source), self.target)
                if done.returncode != 0:
                    raise RemoteError(f"rclone {command} 失败（{done.returncode}）：{done.stderr.strip()[-500:]}")
        finally:
            listing.unlink(missing_ok=True)

    def entries(self) -> list[str]:
        """目标目录下第一层的名字；目录还没有时是空的。查不了抛 RemoteError。"""
        done = self._run("lsf", "--max-depth", "1", self.target, timeout=600)
        if done.returncode == 3:  # rclone：目录不存在
            return []
        if done.returncode != 0:
            raise RemoteError(f"rclone lsf 失败（{done.returncode}）：{done.stderr.strip()[-300:]}")
        return done.stdout.split()

    def read(self, relative: str) -> str | None:
        """目标下一个文件的内容；没有是 None，读不了抛 RemoteError。"""
        done = self._run("cat", f"{self.target}/{relative}", timeout=600)
        if done.returncode in (3, 4):  # rclone：目录不存在、文件不存在
            return None
        if done.returncode != 0:
            raise RemoteError(f"rclone cat {relative} 失败（{done.returncode}）：{done.stderr.strip()[-300:]}")
        return done.stdout

    def names(self, relative: str) -> list[str]:
        done = self._run("lsf", "--files-only", f"{self.target}/{relative}", timeout=600)
        return done.stdout.split() if done.returncode == 0 else []

    def sizes(self) -> dict[str, int]:
        """目标下每个文件（相对路径）的大小；目录还没有时是空的。查不了抛 RemoteError。"""
        done = self._run("lsjson", "--recursive", "--files-only", self.target, timeout=3600)
        if done.returncode == 3:  # rclone：目录不存在
            return {}
        if done.returncode != 0:
            raise RemoteError(f"rclone lsjson 失败（{done.returncode}）：{done.stderr.strip()[-300:]}")
        try:
            return {item["Path"]: int(item["Size"]) for item in json.loads(done.stdout)}
        except (ValueError, KeyError, TypeError) as error:
            raise RemoteError(f"rclone lsjson 的输出读不了：{error}") from error

    def delete(self, relative: str) -> None:
        done = self._run("deletefile", f"{self.target}/{relative}", timeout=600)
        if done.returncode != 0:
            raise RemoteError(f"rclone deletefile {relative} 失败：{done.stderr.strip()[-300:]}")

    def probe(self) -> None:
        """往目标下试写一个空文件、再删掉；不成抛 RemoteError。"""
        name = f"{DRIVE_PROBE_PREFIX}{secrets.token_hex(8)}"
        done = self._run("touch", f"{self.target}/{name}", timeout=600)
        if done.returncode != 0:
            raise RemoteError(f"rclone touch 失败（{done.returncode}）：{done.stderr.strip()[-300:]}")
        self.delete(name)


def _digest(path: Path) -> str:
    """程序包的 SHA-256，按大小和修改时刻缓存在旁边的 .sha256 文件里。"""
    status = path.stat()
    cache = path.with_name(path.name + ".sha256")
    key = f"{status.st_size} {status.st_mtime_ns}"
    if cache.exists():
        stored_key, _, stored = cache.read_text(encoding="utf-8").strip().rpartition(" ")
        if stored_key == key:
            return stored
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(1 << 22):
            digest.update(chunk)
    cache.write_text(f"{key} {digest.hexdigest()}\n", encoding="utf-8")
    return digest.hexdigest()


def _key_values(text: str) -> dict[str, str]:
    values = {}
    for line in text.splitlines():
        key, separator, value = line.partition("=")
        if separator and re.fullmatch(r"[a-z_]+", key):
            values[key] = value.strip()
    return values


def _rate(size: int, seconds: float) -> str:
    return f"{size / 2**20:.1f} MiB，{size / 2**20 / max(seconds, 0.001):.1f} MiB/s"


def _duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours} 小时 {minutes} 分"
    if minutes:
        return f"{minutes} 分 {seconds} 秒"
    return f"{seconds} 秒"


def _balance_text(balance: str | None) -> str:
    return f"余额 {balance} 单元" if balance else "余额查不到"


# 播报里任务结束的三种结果。
TASK_ENDINGS = {"complete": "走完", "error": "出错", "cancelled": "撤掉"}


def task_steps(mirror: Path) -> int:
    """一件任务那条流走到的累计模拟步：按检查点索引（reached_steps）。信号检查、预查这类以 probe_finished 收场、不写检查点
    的短跑，按最后那个训练段记录的 simulation_steps。"""
    segments = sorted(mirror.glob("segment-*/segment.json"))
    if segments:
        try:
            record = json.loads(segments[-1].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
        if isinstance(record, dict) and record.get("result") == "probe_finished":
            steps = record.get("simulation_steps")
            if isinstance(steps, int) and not isinstance(steps, bool):
                return steps
    return reached_steps(mirror)


def _task_head(record: dict, outcome: str, home: Path) -> str:
    """任务结束播报的前半：任务名、结果、那条流走到的模拟步、这件从开始准备到现在用了多久。"""
    stream = record.get("stream")
    steps = task_steps(home / "runs" / stream / "out") if isinstance(stream, str) and stream else 0
    started = record.get("started_at")
    spent = f"用了 {_duration(time.time() - started)}" if started else "没起过训练"
    return f"任务 {record.get('name')} {TASK_ENDINGS[outcome]}：走到 {steps} 模拟步，{spent}"


class Controller:
    """控制端。一个实例有两层身份：

    - 会话层（run() 的那个实例）：抢卡、认回会话、当前会话、丢会话的计数、策略、空闲计时、任务队列；状态在控制端目录下的
      control.json（session_state）。
    - 流层：一条流的镜像、上传账本、drive-owned、Drive 上的 runs/<流名>/、走完和最终索引核对；状态在
      runs/<流名>/control.json。当前任务那条流由一个流层的实例（worker）管：单流配置就是控制端自己；控制端配置每件任务
      另起一个（parent 指回控制端，共用通知、colab CLI 和会话层的状态）。走完的流由它的 worker 在后台核对最终索引
      （finishers），不挡下一件；同一条流接着训的一件接手那个 worker 的流锁和上传，不等它。"""

    def __init__(self, config: Config, *, parent: Controller | None = None, task: dict | None = None) -> None:
        self.config = config
        self.parent = parent
        if parent is None:
            self.state = session_state(config)
            url = config.push_url_file.read_text(encoding="utf-8").strip() if config.push_url_file else None
            self.notifier = Notifier(url, config.heartbeat_seconds)
            self.broadcaster = Broadcaster(_read_url(config.info_push_url_file), config.control_directory / "announcements")
            self.colab = Colab(config.colab)
            self.queue = None if config.legacy else Queue(config.control_directory)
            # 走完的流在后台核对最终索引、撤掉的任务那条流在后台传完：流名 → 线程，以及那个线程的 worker 和它核对的目标
            # （只传不核对的是 None）。同一条流再轮到时，目标更大（或者那边只在传）就接手，不然等它做完。
            self.finishers: dict[str, threading.Thread] = {}
            self.handed: dict[str, tuple[Controller, int | None]] = {}
            # 后台线程放开流锁、写核对结果，和接手的一方拿走流锁、把它记成被接手（superseded），在这把锁里做。
            self.finish_lock = threading.Lock()
            self.idle_alerts = 0
        else:
            self.state = parent.state
            self.notifier = parent.notifier
            self.broadcaster = parent.broadcaster
            self.colab = parent.colab
            self.queue = parent.queue
        self.stop_flag = config.control_directory / "stop-requested"
        self.resume_flag = config.control_directory / "resume-requested"
        # 当前任务那条流的流层实例；控制端配置的那个实例没有任务时是 None。
        self.worker: Controller | None = None
        if not config.stream:
            return
        # ---- 流层 ----
        self.task = task if task is not None else self._legacy_task()
        self.stream_state = self.state if parent is None else State(config.run_directory / "control.json", _stream_layer())
        self.stream_lock = None
        self.drive = Drive(config.rclone, config.drive_run)
        # 认定过 Drive 上的 runs/<流名>/ 是这一遍的就记下：第一次上传传到一半失败、重启之后也照样认得。
        self.drive_owned_flag = config.run_directory / "drive-owned"
        self.transfers_path = config.run_directory / "transfers.json"
        self.upload_failed = False
        self.backlog_alerted = False
        # Drive 上的 runs/<流名>/ 查过是这一遍的；查出是别的一遍时记下说明，不写。
        self.drive_owner_checked = False
        self.drive_conflict: str | None = None
        # 拉取在管运行时的循环里，传 Drive 在后台线程里：Drive 慢下来不耽误查状态、按时换会话和发现断线。
        self.transfers_lock = threading.Lock()
        self.upload_lock = threading.Lock()
        self.pulling: set[str] = set()
        self.upload_now = threading.Event()
        self.uploader_stopped = threading.Event()
        self.uploader: threading.Thread | None = None
        # 这件任务这一次的训练命令可能还在运行时上跑：起了、或者认回时看到在跑；看到退出码、不见了、没起过时是 False。
        self.running = False
        # 这条流已经由接着做的一件接手：后台的核对、传完不再写这条流的状态，结果不算数。
        self.superseded = False
        if parent is None:
            self.worker = self

    def _legacy_task(self) -> dict:
        """单流配置的那一件任务，记在会话层状态的 current 里（连同起训练给的记号）。"""
        current = self.state.data.get("current")
        if not current:
            stream = self.config.stream
            current = self.state.data["current"] = {"id": stream, "name": stream, "stream": stream, "launch": None}
        return current

    # ---- 主循环 ----

    def run(self) -> int:
        """一台服务器上同一个控制端只许起一个：锁住控制端的目录（单流配置就是这一遍的目录，和别的控制端锁这条流用的是同一个
        文件），锁不住就不起。"""
        directory = self.config.control_directory
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "control.lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log(f"另一个控制端正管着 {self.config.stream if self.config.legacy else self.config.name}，这个不起")
                return 1
            # 锁住之后再读状态：之前读到的可能是另一个控制端还在改的。
            self.state = session_state(self.config)
            if self.config.legacy:
                self.stream_state = self.state
                self.task = self._legacy_task()
            self.broadcaster.watch()
            try:
                return self._run_locked()
            finally:
                self.broadcaster.close()

    def _run_locked(self) -> int:
        state = self.state.data
        self._take_resume()
        if state["halted"]:
            message = f"停着等作者：{state['halted']['reason']}（处理完执行 resume）"
            log(message)
            self.notifier.halt(message)
            return 0
        if self.config.legacy:
            verdict, detail = self._begin(self)
            if verdict == "halt":
                return self._halt(detail, upload=False)
            if verdict == "finished":
                self.notifier.halt(f"这一遍走完了：{detail}")
                return 0
            if verdict == "done":
                return 0
            # 要抢卡时先查 Drive：那里是别的一遍时一台都不抢。有会话要认回时先认回，Drive 卡着也不耽误重连，交给传 Drive 的线程去查。
            if state["session"] is None:
                self._drive_owned()
                if self.drive_conflict:
                    return self._halt(self.drive_conflict, upload=False)
        self.notifier.start()
        if self.worker is not None:
            self.worker.start_uploads()
        else:
            self._resume_finishing()
        try:
            return self._loop()
        except Exception as error:
            self.notifier.alert(f"控制端出错：{type(error).__name__}: {error}")
            raise
        finally:
            # 单流配置走完之后当前任务没了，它自己（流层）的上传线程照样要停。
            if self.config.legacy:
                self.stop_uploads()
            elif self.worker is not None:
                self.worker.stop_uploads()
                self.worker.release_claim()

    def _begin(self, worker: Controller) -> tuple[str, str]:
        """一件任务开始之前看它那条流：ready 可以做；finished 最终索引这时才核对过，这件就算走完了；done 早就走完了（目标没变
        或者调小了）；busy 这条流在后台的收尾还没做完，这一轮先不做它（不等它）；halt 做不下去，连同原因。控制端配置的任务
        先锁住那条流（锁不住说明另一个控制端正管着它），再读它的状态：别的控制端还占着它（流层记着的 owner，那个控制端
        停着、会话还在时也算）就不碰；占下之后记上自己的名字，这件任务结束时放开。

        走完了却停在最终索引的核对上（finishing）时，照更新之前的规矩只重新核对、不再起训练（训练程序会拒绝已到目标的
        启动）；之后同一个流名只把目标调大时清掉走完的标记，从镜像接着训。"""
        config = worker.config
        if worker is not self and not self._take_over(worker):
            finisher = self.finishers.get(config.stream)
            if finisher is not None and finisher.is_alive():
                return "busy", f"{config.stream} 在后台的收尾还没做完"
            self._drop_finisher(config.stream)
            if not worker.claim():
                return "halt", f"另一个控制端正管着 {config.stream}，这里不碰它：等那边做完、或者把它停下再 resume"
        if worker is not self:
            left = [key for key in ("session", "grabbing", "halted") if worker.stream_state.data.get(key)]
            if left:
                return "halt", f"{config.stream} 的 control.json 里还记着单流配置的控制端的 {', '.join(left)}：先用那份单流配置处理完，再 resume"
        state = worker.stream_state.data
        owner = state.get("owner")
        if owner is not None and owner != self.config.name:
            return "halt", f"控制端 {owner} 还占着 {config.stream}（它停着时会话和训练可能还在）：先在那边处理完这件任务，再 resume"
        if worker is not self and owner is None:
            state["owner"] = self.config.name
            worker.stream_state.save()
        finishing = state.get("finishing")
        if finishing and worker is not self and config.target_steps > finishing["target_steps"]:
            # 前一件走完了、最终索引还没核对过，这件接着训：finishing 留着（这件没走完时照它在后台核对，走完了由这件自己的
            # 核对顶替），这时不核对、不等。
            log(f"{config.stream} 上目标 {finishing['target_steps']} 的最终索引还没核对过：接着训到 {config.target_steps}，不等这次核对")
        elif finishing:
            config.stage.mkdir(parents=True, exist_ok=True)
            problem = worker._finish_upload()
            if problem:
                return "halt", problem
            if worker._complete(finishing["detail"], finishing["target_steps"]):
                return "finished", finishing["detail"]
        if state["completed"]:
            finished = worker._finished_target(state["completed"])
            if config.target_steps <= finished:
                log(f"{'这一遍' if worker is self else config.stream}已经走完：{state['completed']['detail']}")
                return "done", state["completed"]["detail"]
            log(f"{config.stream} 的目标从 {finished} 调高到 {config.target_steps}：清掉走完的标记，从镜像接着训，Drive 上的存档接着往后加")
            state["completed"] = None
            worker.stream_state.save()
        config.mirror.mkdir(parents=True, exist_ok=True)
        config.stage.mkdir(parents=True, exist_ok=True)
        return "ready", ""

    def _disown(self, worker: Controller) -> None:
        """这件任务结束了：放开这条流的归属（流层的 owner），别的控制端之后可以管它。"""
        if worker is not self and worker.stream_state.data.get("owner") == self.config.name:
            worker.stream_state.data["owner"] = None
            worker.stream_state.save()

    def _take_over(self, worker: Controller) -> bool:
        """这条流在后台收尾（核对最终索引、或者只在传完）时，接着做的这一件接手它：核对的目标比这件小、或者那边只在传，
        就拿走那个 worker 的流锁，和它共用这条流的状态、上传账本的锁，那边记成被接手（之后的结果不算数，见
        _finish_in_background）。最终索引的核对责任留在这条流的 finishing 里（见 _begin）。接手不了（那边核对的目标不比
        这件小、或者已经做完）返回 False。"""
        stream = worker.config.stream
        finisher = self.finishers.get(stream)
        handed = self.handed.get(stream)
        if finisher is None or handed is None or not finisher.is_alive():
            return False
        previous, target = handed
        if target is not None and worker.config.target_steps <= target:
            return False
        with self.finish_lock:
            lock, previous.stream_lock = previous.stream_lock, None
            if lock is not None:
                previous.superseded = True
        if lock is None:
            # 那边刚做完、流锁已经放开（线程只差返回）：等它返回，照常锁这条流。
            finisher.join()
            return False
        self._drop_finisher(stream)
        # 那边的上传线程只是通知它停：在途的一次传完再停，会话循环不等它。
        previous.uploader_stopped.set()
        previous.upload_now.set()
        worker.stream_lock = lock
        worker.stream_state = previous.stream_state
        worker.transfers_lock, worker.upload_lock, worker.pulling = previous.transfers_lock, previous.upload_lock, previous.pulling
        log(f"{stream} 在后台的收尾由任务 {worker.task['name']} 接手，不等它")
        return True

    def _drop_finisher(self, stream: str) -> None:
        self.finishers.pop(stream, None)
        self.handed.pop(stream, None)

    def claim(self) -> bool:
        """锁住这条流的目录（单流配置的控制端锁的是同一个文件）：一条流同一时刻只归一个控制端。锁住之后再读这条流的状态。"""
        self.config.run_directory.mkdir(parents=True, exist_ok=True)
        lock = open(self.config.run_directory / "control.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            return False
        self.stream_lock = lock
        self.stream_state = State(self.config.run_directory / "control.json", _stream_layer())
        return True

    def release_claim(self) -> None:
        if self.stream_lock is not None:
            self.stream_lock.close()
            self.stream_lock = None

    def start_uploads(self) -> None:
        if self.uploader is None:
            self.uploader_stopped.clear()
            self.uploader = threading.Thread(target=self._upload_in_background, daemon=True)
            self.uploader.start()

    def stop_uploads(self) -> None:
        if self.uploader is not None:
            self.uploader_stopped.set()
            self.upload_now.set()
            self.uploader.join()
            self.uploader = None

    def _current_task(self) -> Controller | None:
        """这一轮要做的任务（它那条流的 worker）；队列空了、停住了、排在最前的一时读不了、或者当前那件的流在后台收尾还没
        做完时是 None。单流配置就是那一件，走完了是 None。

        控制端配置按投的顺序取：当前那件撤掉了就先结算（见 _settle_cancelled），换下一件；文件在、只是一时读不了，照样是
        它（当前任务的描述记在状态里）。新取的一件先过 _begin，早就走完的记成做完、接着取下一件；做不下去抛 TaskHalt，
        这时它仍是当前任务。"""
        if self.config.legacy:
            return self.worker
        state = self.state.data
        while True:
            with self.queue.locked():
                entries = self.queue.entries()
                self._settle_cancelled(entries)
                current = state.get("current")
                if state.get("held"):
                    return None
                if current is None:
                    if not entries:
                        return None
                    identifier, task = next(iter(entries.items()))
                    if task is None:
                        # 排在最前的这一件一时读不了：不跳过它（顺序就是投的顺序），下一轮再读。
                        return None
                    current = {"id": identifier, "name": task.get("name"), "stream": task.get("stream"), "launch": None, "task": task}
                    state["current"] = current
                    self.state.save()
            if self.worker is not None and self.worker.task["id"] == current["id"]:
                self.worker.task = current
                return self.worker
            try:
                config = self.config.for_task(current["task"])
            except (ControlError, KeyError, TypeError) as error:
                raise TaskHalt(f"任务 {current['name']} 的描述不合格：{error}") from error
            worker = Controller(config, parent=self, task=current)
            verdict, detail = self._begin(worker)
            if verdict == "busy":
                log(f"任务 {current['name']} 先等一等：{detail}")
                return None
            if verdict == "halt":
                worker.release_claim()
                raise TaskHalt(f"任务 {current['name']}（{config.stream}）：{detail}")
            if verdict != "ready":
                self._disown(worker)
                worker.release_claim()
                log(f"任务 {current['name']} 不用再做：{config.stream} 已经走完")
                self._task_done("complete", detail)
                continue
            self.worker = worker
            return worker

    def _settle_cancelled(self, entries: dict) -> None:
        """当前那件的队列文件不在了（只在它没在跑时撤得掉，见 cancel）：记成 cancelled，它那条流照规矩收尾（见
        _close_stream）。撤掉之后队列照样停着，等作者 resume（改过的那件投在后面）。在队列锁里调。"""
        current = self.state.data.get("current")
        if current is None or current["id"] in entries:
            return
        log(f"任务 {current['name']} 撤掉了")
        worker = self.worker if self.worker is not None and self.worker.task["id"] == current["id"] else self._worker_for(current)
        self.worker = None
        if worker is not None:
            self._disown(worker)
            self._close_stream(worker)
        self._announce_task("cancelled", "作者撤掉了")
        self._record_task("cancelled", "作者撤掉了")

    def _worker_for(self, record: dict) -> Controller | None:
        """按一件任务的记录（当前任务或做过的任务）给它那条流一个 worker、锁住这条流；描述不合格、锁不住、或者这条流归
        别的控制端（流层的 owner）时是 None：那样的流这里什么都不做。"""
        try:
            worker = Controller(self.config.for_task(record["task"]), parent=self, task=record)
        except (ControlError, KeyError, TypeError):
            return None
        if not worker.claim():
            return None
        if worker.stream_state.data.get("owner") not in (None, self.config.name):
            log(f"控制端 {worker.stream_state.data['owner']} 占着 {worker.config.stream}，它的收尾这里不做")
            worker.release_claim()
            return None
        return worker

    def _record_task(self, outcome: str, detail: str) -> None:
        """当前任务记进做过的任务（连同它的描述：重启之后还要按它管那条流的收尾），不再是当前任务。在队列锁里调。"""
        state = self.state.data
        current = state["current"]
        state["tasks"].append({**current, "outcome": outcome, "detail": detail, "at": time.time()})
        state["current"] = None
        self.state.save()
        self.queue.remove(current["id"])

    def _task_done(self, outcome: str, detail: str) -> None:
        """当前任务做完了：播报、记下、从队列里删掉（先记再删：任务名在任何时候都查得到）。单流配置只是不再有当前任务。它
        那条流的 worker 由调用的地方收尾。"""
        self._announce_task(outcome, detail)
        self.worker = None
        if self.config.legacy:
            return
        with self.queue.locked():
            self._record_task(outcome, detail)

    def _announce_task(self, outcome: str, detail: str) -> None:
        """播报当前任务结束（走完、出错、撤掉）：任务名、结果、那条流走到的模拟步、这件从开始准备到现在用了多久、余额
        （推的时候再查）。"""
        current = self.state.data.get("current")
        if current is None or not self.broadcaster.url:
            return
        head = _task_head(current, outcome, self.config.home)
        colab = self.colab
        self.broadcaster.post(lambda: f"{head}，{_balance_text(colab.balance())}；{detail}")

    def _close_stream(self, worker: Controller) -> None:
        """不再做的任务（撤掉了，或者重启前做过的）那条流的收尾：还记着 finishing（走完了、最终索引没核对过）的在后台
        核对它记着的那个目标，不然在后台把拉来还没传的传完。"""
        finishing = worker.stream_state.data.get("finishing")
        if finishing:
            log(f"{worker.config.stream} 还记着 finishing：在后台核对目标 {finishing['target_steps']} 的最终索引")
            self._finish_in_background(worker, finishing["detail"], finishing["target_steps"])
        else:
            self._wind_down(worker)

    def _wind_down(self, worker: Controller) -> None:
        """拉来还没传的在后台传完，再放开这条流；同一条流上接着做的一件接手时就此停下（见 _take_over）。"""
        stream = worker.config.stream

        def wind_down() -> None:
            try:
                while not worker.superseded and not worker.upload() and not worker.drive_conflict:
                    time.sleep(worker.config.sync_minutes * 60)
            except Exception as error:  # 后台线程不能悄悄死掉
                self.notifier.alert(f"{stream} 在后台传 Drive 时出错：{type(error).__name__}: {error}")
            finally:
                worker.stop_uploads()
                with self.finish_lock:
                    worker.release_claim()

        thread = threading.Thread(target=wind_down, daemon=True)
        thread.start()
        self.finishers[stream] = thread
        self.handed[stream] = (worker, None)

    def _hand_off(self, worker: Controller, detail: str) -> None:
        """走完了的一件（会话还接着用）：先记下那条流"走完了、等最终索引核对"，这件任务算做完；都传到 Drive、核对最终索引
        交给它的 worker 在后台做，不等它就做下一件。下一件接着训同一条流、目标更大时，它接手这个 worker（见 _take_over），
        核对的责任留在 finishing 里。"""
        target = worker.config.target_steps
        worker.stream_state.data["finishing"] = {"detail": detail, "target_steps": target}
        worker.stream_state.data["owner"] = None
        worker.stream_state.save()
        log(f"任务 {worker.task['name']} 走完了：{detail}；{worker.config.stream} 的最终索引在后台核对")
        self._task_done("complete", detail)
        self._finish_in_background(worker, detail, target)

    def _finish_in_background(self, worker: Controller, detail: str, target: int) -> None:
        """后台：都传到 Drive、核对目标 target 的最终索引，过了记成走完（走完的就是这个目标）；没过只通知，那条流记着
        finishing（控制端重启后再核对，同一条流再轮到时照现有规矩处理）。同一条流上接着训的一件接手之后，这边的结果不算数。"""
        stream = worker.config.stream

        def finish() -> None:
            try:
                problem = worker._finish_upload()
                with self.finish_lock:
                    if worker.superseded:
                        log(f"{stream} 由接着训的一件接手，目标 {target} 的最终索引核对留在 finishing 里")
                        return
                    if problem:
                        self.notifier.alert(f"{stream} 走完了，最终索引核对没过，这条流记着 finishing（不挡队列）：{problem}")
                    else:
                        worker._record_completed(detail, target)
                        log(f"{stream} 走完了，Drive 上的最终索引核对过了：{detail}")
            except Exception as error:  # 后台线程不能悄悄死掉
                self.notifier.alert(f"{stream} 在后台核对最终索引时出错，这条流记着 finishing：{type(error).__name__}: {error}")
            finally:
                worker.stop_uploads()
                with self.finish_lock:
                    worker.release_claim()

        worker.start_uploads()
        thread = threading.Thread(target=finish, daemon=True)
        thread.start()
        self.finishers[stream] = thread
        self.handed[stream] = (worker, target)

    def _resume_finishing(self) -> None:
        """控制端重启之后：做过的任务那些流里，还记着 finishing 的在后台重新核对最终索引，拉来还没传完的在后台传完；都
        不挡队列。当前任务那条流不在这里管：轮到它时 _begin 照现有规矩处理。已经归别的控制端的流不碰。"""
        state = self.state.data
        seen = {state["current"]["stream"]} if state.get("current") else set()
        for record in reversed(state["tasks"]):
            stream = record.get("stream")
            if stream in seen:
                continue
            seen.add(stream)
            try:
                worker = Controller(self.config.for_task(record["task"]), parent=self, task=record)
            except (ControlError, KeyError, TypeError):
                continue
            if not (worker.stream_state.data.get("finishing") or worker._transfers()["pulled"]):
                continue
            if not worker.claim() or worker.stream_state.data.get("owner") not in (None, self.config.name):
                worker.release_claim()
                log(f"另一个控制端正管着 {stream}，它的收尾这里不做")
                continue
            self._close_stream(worker)

    def _take_resume(self) -> None:
        """作者在控制端运行时执行了 resume（留下 resume-requested）：队列停住的接着排。停住之前查出的 Drive 问题作者可能已经
        处理了，当前任务那条流重新查。"""
        if not self.resume_flag.exists():
            return
        self.resume_flag.unlink(missing_ok=True)
        held = self.state.data.get("held")
        if not held:
            return
        log(f"作者 resume 了，队列接着排（停住的原因：{held['reason']}）")
        self.state.data["held"] = None
        self.state.save()
        if self.worker is not None and self.worker is not self:
            self.worker.drive_owner_checked = False
            self.worker.drive_conflict = None

    def _pause(self, reason: str) -> None:
        """hold：当前任务做不下去，只停住队列；卡留着、按空闲计时，后面排着的不接着做，等作者 resume（或者撤掉它、投一件
        改过的）。当前任务仍是当前任务，resume 之后再做一次：训练确认退出了的，记号已经清掉（见 _task_exited），再做时重新
        起；没确认退出的（停住时还可能在跑），记号留着，再做时先看它这一次的训练。停住时记下训练是不是确认退出了
        （exited）：只有退出了的才撤得掉（见 cancel）。"""
        state = self.state.data
        current = state.get("current") or {}
        name = current.get("name", "")
        exited = state.get("session") is None or not current.get("launch")
        state["held"] = {"at": time.time(), "reason": reason, "task": name, "exited": exited}
        self.state.save()
        self.notifier.alert(f"队列停住了：{reason}（处理完执行 resume 接着排，或者 cancel {name} 再投一件改过的）")

    def _task_exited(self, worker: Controller) -> None:
        """当前任务出错、它这一次的训练确认已经不在了：清掉这一次的记号，再做时重新起一次（不认回出错那次的退出码）。"""
        if not worker.running and worker.task.get("launch"):
            worker.task["launch"] = None
            self.state.save()

    def _task_failed(self, reason: str, *, upload: bool = True) -> int | None:
        """当前任务做不下去：播报；hold 只停住队列，控制端接着等；release 停下等作者。"""
        self._announce_task("error", reason)
        if self.config.policy == "hold":
            self._pause(reason)
            return None
        return self._halt(reason, upload=upload)

    def _blocked(self) -> bool:
        """当前任务那条流在后台的收尾还没做完，这件也接手不了它（见 _begin 的 busy）。"""
        current = self.state.data.get("current")
        if current is None or (self.worker is not None and self.worker.task["id"] == current["id"]):
            return False
        finisher = self.finishers.get(current["stream"])
        if finisher is None or not finisher.is_alive():
            return False
        target = self.handed.get(current["stream"], (None, None))[1]
        if target is None:
            return False
        try:
            return self.config.for_task(current["task"]).target_steps <= target
        except (ControlError, KeyError, TypeError):
            return False

    def _has_work(self) -> bool:
        """有现在就能做的任务：单流配置那一件还没走完；控制端配置队列里有当前那件、或者排在最前的读得了，队列没停住，
        当前那件的流也不在后台收尾。"""
        if self.config.legacy:
            return self.worker is not None
        state = self.state.data
        if state.get("held") or self._blocked():
            return False
        with self.queue.locked():
            entries = self.queue.entries()
        current = state.get("current")
        if current is not None and current["id"] in entries:
            return True
        return bool(entries) and next(iter(entries.values())) is not None

    def _more_work(self) -> bool:
        """当前任务之外还有排着的、队列没停住。"""
        if self.config.legacy or self.state.data.get("held"):
            return False
        current = (self.state.data.get("current") or {}).get("id")
        with self.queue.locked():
            return any(identifier != current for identifier in self.queue.entries())

    def _finish_queue(self, message: str) -> int | None:
        """release：队列空了，控制端以退出码 0 结束；还在后台收尾的流先等它们做完。等完了有能做的（同一条流在等收尾的那件）
        就接着来；队列里只剩一时读不了的，隔一会儿再看，不当成空了。"""
        for stream, thread in list(self.finishers.items()):
            if thread.is_alive():
                log(f"等 {stream} 在后台的收尾做完")
                thread.join()
        self.finishers.clear()
        self.handed.clear()
        if self._has_work():
            return None
        if not self.config.legacy:
            with self.queue.locked():
                left = self.queue.entries()
            if left:
                log(f"队列里还有 {len(left)} 件一时读不了，下一轮再读")
                time.sleep(self.config.poll_seconds)
                return None
        log(message)
        self.notifier.halt(message)
        return 0

    def _finished_target(self, record: dict) -> int:
        """走完时（完成记录）或者收场时（会话的 ending）的目标。旧格式不记目标：按镜像里检查点已经走到的步数算；一份
        检查点都没有（信号检查、预查走完了，不写检查点）时当作目标没变。"""
        if record.get("target_steps") is not None:
            return record["target_steps"]
        return reached_steps(self.config.mirror) or self.config.target_steps

    def _complete(self, detail: str, target: int) -> bool:
        """最终索引核对过了：记下走完（连同走完时的目标）。这件任务的目标比 target 大时不记走完，返回 False，接着训。"""
        if self.config.target_steps > target:
            log(f"走完的是目标 {target}，配置里的目标已经调高到 {self.config.target_steps}：从镜像接着训")
            self.stream_state.data["finishing"] = None
            self.stream_state.data["completed"] = None
            self.stream_state.save()
            return False
        self._record_completed(detail, target)
        return True

    def _record_completed(self, detail: str, target: int) -> None:
        state = self.stream_state.data
        state["finishing"] = None
        state["completed"] = {"at": time.time(), "detail": detail, "target_steps": target}
        self.stream_state.save()

    def _drive_owned(self) -> bool:
        """这一遍能不能往 Drive 上的 runs/<流名>/ 写：写 Drive、删 Drive 的每条路都先过这一关。

        那里只放这一遍。归属标记（drive-owned）和上传账本（transfers.json）记着认定过、传过的是哪个目标：归属标记记的是
        配置里的目标，账本记的也是它（或者账本还没传过东西）时直接认，不查 Drive。别的情形（没记过、记的是别的目标、旧格式
        不记目标）都重做首段核对：那里要么没有东西（试写没删掉的空文件不算），要么第一个训练段的开始时刻和这一遍的对得上，不然记下冲突
        （drive_conflict），不写不删，同一个流名在别处起过的另一遍不会被覆盖。首段核对过了，再看上传账本记的已传文件
        算不算在这个目标上（见 _adopt_ledger）。查过之后这个进程里不再查。查不了（出错、超时、一时读不了记录）时这一次
        不写，下次再查；拉取和管运行时照常。"""
        if self.drive_owner_checked:
            return True
        target = self.config.drive_run
        with self.transfers_lock:
            transfers = self._transfers()
        bound = transfers.get("drive")
        if self._owned_target() == target and (bound == target or (bound is None and not transfers["uploaded"])):
            self.drive_owner_checked = True
            return True
        try:
            found = [name for name in self.drive.entries() if not name.startswith(DRIVE_PROBE_PREFIX)]
            theirs = self.drive.read("segment-0001/segment.json") if found else None
        except RemoteError as error:
            self._report_drive_error(error)
            return False
        ours = self.config.mirror / "segment-0001" / "segment.json"
        try:
            same = theirs is not None and ours.exists() and json.loads(theirs)["started_at"] == json.loads(ours.read_text(encoding="utf-8"))["started_at"]
        except (ValueError, KeyError, TypeError):
            same = False
        if found and not same:
            self._conflict(f"Drive 上 {target} 已经有东西（{'、'.join(found[:3])}），不是这一遍的：一个流名只给一遍用，换个流名，或者把那里的东西挪走再 resume")
            return False
        try:
            problem = self._adopt_ledger()
        except RemoteError as error:
            self._report_drive_error(error)
            return False
        if problem:
            self._conflict(problem)
            return False
        self.drive_owner_checked = True
        return True

    def _conflict(self, message: str) -> None:
        """Drive 上的目录不能写：记下说明，通知一次；管这一遍的循环看到它就停下等作者。"""
        if self.drive_conflict is None:
            self.drive_conflict = message
            self.notifier.alert(message)

    def _adopt_ledger(self) -> str | None:
        """首段核对过了之后，上传账本记的已传文件算不算已经在当前目标上。算得上（账本记的就是这个目标，或者还没传过
        东西）时把账本绑定到这个目标；有算不上又补不了的，返回停下的原因，不写不删，账本不动。查不了 Drive 抛 RemoteError。

        - 旧格式（账本不记目标）：账本记为已传、按轮换规则此刻仍应在 Drive 上的文件，逐个核对在这个目标上、大小一样，
          都在才补写目标；已经按规则轮换删掉的续训检查点不核对，也不留在账本里：没核对过的条目不能在之后授权删除这个
          目标上的同名文件。
        - 账本记的是别的目标（配置里的 drive 换了）：在那里传过的不算在这里。服务器上还在的（宿主构建的包，以及训练目录
          镜像里还留着同一版的单个文件）改记为待传，传到这里；服务器上一份都没有的补不到这里，停下。"""
        target = self.config.drive_run
        with self.transfers_lock:
            transfers = self._transfers()
        bound, uploaded, pulled = transfers.get("drive"), transfers["uploaded"], transfers["pulled"]
        if bound == target or not uploaded:
            self._bind_ledger()
            return None
        floor = self._resume_floor()
        expected = {relative: signature for relative, signature in uploaded.items() if not rolled_away(relative, floor)}
        if bound is None:
            sizes = self.drive.sizes()
            missing = sorted(relative for relative, signature in expected.items() if sizes.get(relative) != int(signature.split()[0]))
            if missing:
                return (
                    f"上传账本是旧格式（不记 Drive 目标），记着已传、此刻应在 Drive 上的 {len(missing)} 个文件不在 {target} 上"
                    f"（{'、'.join(missing[:3])}）：drive 换过的话改回原来的目标再 resume，不然换个流名"
                )
            with self.transfers_lock:
                transfers = self._transfers()
                transfers["uploaded"] = {relative: transfers["uploaded"][relative] for relative in expected}
                transfers["drive"] = target
                self._save_transfers(transfers)
            self._mark_owned()
            log(
                f"旧格式的上传账本核对过了：此刻应在 Drive 上的 {len(expected)} 个文件都在 {target} 上，补写了目标"
                f"（已经轮换删掉的 {len(uploaded) - len(expected)} 个不核对，从账本里去掉）"
            )
            return None

        def on_server(relative: str) -> Path | None:
            """服务器上这个文件和传过的那一版一样的一份：存档的暂存，或者训练目录的镜像。"""
            for base in (self.config.stage, self.config.mirror):
                for signature in (expected[relative], pulled.get(relative)):
                    if signature is not None and self._landed(relative, signature, base):
                        return base
            return None

        found = {relative: on_server(relative) for relative in expected}
        gone = sorted(relative for relative, base in found.items() if base is None)
        if gone:
            return (
                f"drive 从 {bound} 换成了 {target}：传到 {bound} 的 {len(gone)} 个文件服务器上已经删了，补不到新目标"
                f"（{'、'.join(gone[:3])}）：改回原来的目标再 resume，或者换个流名"
            )
        for relative, base in found.items():
            if base != self.config.stage:
                staged = self.config.stage / relative
                staged.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(base / relative, staged)
        with self.transfers_lock:
            transfers = self._transfers()
            for relative in expected:
                status = (self.config.stage / relative).stat()
                transfers["pulled"][relative] = f"{status.st_size} {status.st_mtime_ns}"
            transfers["uploaded"] = {}
            transfers["drive"] = target
            self._save_transfers(transfers)
        log(f"drive 从 {bound} 换成了 {target}：服务器上还在的 {len(expected)} 个文件重新传到新目标")
        return None

    def _owned_target(self) -> str | None:
        """归属标记里记的目标；没有这个文件，或者是旧格式（空文件，不记目标）时是 None。"""
        try:
            return json.loads(self.drive_owned_flag.read_text(encoding="utf-8")).get("drive")
        except (OSError, ValueError, AttributeError):
            return None

    def _mark_owned(self) -> None:
        """归属标记记下这一遍往哪个目标传。只在目标绑定判定（_drive_owned）过了之后调。"""
        target = self.config.drive_run
        if self._owned_target() != target:
            partial = self.drive_owned_flag.with_name(self.drive_owned_flag.name + ".tmp")
            partial.write_text(json.dumps({"drive": target, "at": time.time()}, ensure_ascii=False), encoding="utf-8")
            os.replace(partial, self.drive_owned_flag)

    def _bind_ledger(self) -> None:
        """上传账本记下它记的已传是传到当前目标的。只在目标绑定判定（_drive_owned）过了之后调。"""
        with self.transfers_lock:
            transfers = self._transfers()
            if transfers.get("drive") != self.config.drive_run:
                transfers["drive"] = self.config.drive_run
                self._save_transfers(transfers)

    def _uploaded_here(self, transfers: dict) -> dict:
        """上传账本里传到当前目标的文件：账本记的是别的目标，或者是旧格式（不记目标）时一个都不算。"""
        return transfers["uploaded"] if transfers.get("drive") == self.config.drive_run else {}

    def _resume_floor(self) -> int | None:
        """训练目录的镜像里最旧的那份续训检查点的序号；一份都没有时是 None。"""
        directory = self.config.mirror / "checkpoints"
        kept = [sequence for sequence, kind, _ in checkpoints(os.listdir(directory)) if kind == "resume"] if directory.is_dir() else []
        return min(kept, default=None)

    def _report_drive_error(self, error: Exception) -> None:
        """Drive 出错只在这一阵第一次出错时通知；传成功一次之后重新计。"""
        if not self.upload_failed:
            # OAuth 应用停在 Testing 时授权约 7 天过期，rclone 报 invalid_grant。
            if "invalid_grant" in str(error):
                remote = self.config.drive.split(":", 1)[0]
                self.notifier.alert(f"Drive 授权过期了，要重新授权（rclone config reconnect {remote}:）；在那之前拉来的先积在服务器上")
            else:
                self.notifier.alert(f"传 Drive 失败，下一轮再传：{error}")
        self.upload_failed = True

    def _upload_in_background(self) -> None:
        while not self.uploader_stopped.is_set():
            self.upload_now.wait(self.config.sync_minutes * 60)
            self.upload_now.clear()
            if self.uploader_stopped.is_set():
                return
            try:
                self.upload()
            except Exception as error:  # 后台线程不能悄悄死掉：记下、通知，下一轮再传
                self.notifier.alert(f"传 Drive 的线程出错：{type(error).__name__}: {error}")

    def _loop(self) -> int:
        while True:
            try:
                result = self._turn()
            except ControlError as error:
                # 授权出错、列不出会话这类要作者处理的：当前会话（如果有）照样记在状态里，resume 之后认回来。
                return self._halt(str(error))
            if result is not None:
                return result

    def _turn(self) -> int | None:
        """抢或认回一个会话，在上面按顺序做任务，管到会话结束、确认停掉；hold 时没有要做的就不抢，等任务或 resume。控制端到此
        为止时返回退出码，接着来下一轮时返回 None。"""
        self._take_resume()
        if self.config.legacy:
            self.upload_now.set()
            if self.drive_conflict:
                return self._halt(self.drive_conflict, upload=False)
        state = self.state.data
        session = state["session"]
        adopted = session is not None
        if session is None:
            # 作者要求停下时有会话的先认回来，在会话里按正常停下的方式停训练、拉完再停会话；没有会话才直接停下。
            if self.stop_requested():
                return self._halt("作者要求停下")
            try:
                worker = self._current_task()
            except TaskHalt as error:
                return self._task_failed(str(error), upload=False)
            if worker is None:
                # 队列里没有要做的（或者停住了）：hold 不抢卡，等投任务或者 resume；release 到此为止。
                if self.config.policy == "hold":
                    self._wait()
                    return None
                return self._finish_queue("队列空了，控制端停下")
            if not self.config.legacy:
                # 要抢卡时先查 Drive：当前任务那条流在那里是别的一遍时一台都不抢。
                worker.upload_now.set()
                if not worker.drive_owner_checked and worker.drive_conflict is None:
                    worker._drive_owned()
                if worker.drive_conflict:
                    return self._task_failed(worker.drive_conflict, upload=False)
                worker.start_uploads()
            try:
                name = self.grab()
            except TaskHalt as error:
                # 分出的来源在服务器上不在或读不了：一台都不抢。
                return self._task_failed(str(error))
            if name is None:
                return self._halt("作者要求停下")
            session = {"name": name, "started_at": time.time(), "phase": "preparing", "balance_start": self.colab.balance()}
            state["session"] = session
            state["grabbing"] = None
            self.state.save()
        if session.get("ending") is None:
            outcome, detail = self.drive_session(session, adopted)
            # 收场时的目标跟着 ending 记下：停会话没确认、作者之后改了目标再恢复，走完的仍是那时的目标。收场结算也只认发起
            # 它的那件任务（task）。
            target = self.worker.config.target_steps if self.worker is not None else None
            task = self.worker.task["id"] if self.worker is not None else (state.get("current") or {}).get("id")
            session["ending"] = {"outcome": outcome, "detail": detail, "target_steps": target, "task": task}
            self.state.save()
        ending = session["ending"]
        outcome, detail = ending["outcome"], ending["detail"]
        if not self._release(session["name"]):
            return self._halt(f"会话 {session['name']} 没停掉，还在计费：去 Colab 停掉它再 resume")
        self._record_end(session, outcome, detail)
        self._end_idle()
        if outcome == "complete":
            return self._complete_last(ending)
        if outcome == "halt":
            return self._halt(detail)
        if outcome == "lost":
            return self._count_loss(session["name"], detail)
        state["losses"] = {"count": 0, "checkpoint": None}
        self.state.save()
        return None

    def _complete_last(self, ending: dict) -> int | None:
        """会话因为最后一件走完、队列空了而停掉（release）：照更新之前的规矩，先记下那条流"走完了、等最终索引核对"（核对
        停下之后作者 resume，只重新核对，见 _begin），都传到 Drive、核对过最终索引才记成走完；没过停下等作者。结算给 ending
        记着的那件任务（更新之前的 ending 不记，按当前任务）；它已经不是当前任务时不结算，停下等作者。"""
        settled = ending.get("task")
        worker = self.worker
        if worker is None or (settled is not None and worker.task["id"] != settled):
            current = self.state.data.get("current")
            if settled is not None and (current is None or current["id"] != settled):
                return self._halt(f"会话收场时做的那件任务（{settled}）已经不是当前任务，它的走完没有结算：查明之后再 resume", upload=False)
            # 控制端在记下 ending 之后重启了：当前任务那条流还没有 worker。
            try:
                worker = self._current_task()
            except TaskHalt as error:
                return self._task_failed(str(error), upload=False)
            if worker is None:
                return None
        detail = ending["detail"]
        target = worker._finished_target(ending)
        worker.stream_state.data["finishing"] = {"detail": detail, "target_steps": target}
        worker.stream_state.save()
        problem = worker._finish_upload()
        if problem:
            # 放卡之后最终索引核对没过：这件没走完，按出错播报。
            self._announce_task("error", problem)
            return self._halt(problem, upload=False)
        if not worker._complete(detail, target):
            return None
        name = worker.task["name"]
        self._task_done("complete", detail)
        if worker is not self:
            self._disown(worker)
            worker.stop_uploads()
            worker.release_claim()
        if self._has_work():
            log(f"任务 {name} 走完了：{detail}")
            return None
        if self.config.legacy:
            return self._finish_queue(f"这一遍走完了：{detail}")
        return self._finish_queue(f"队列做完了，最后一件 {name} 走完了：{detail}")

    def _count_loss(self, name: str, detail: str) -> int | None:
        """会话丢了。队列里有要做的才重新抢卡，下一台从当前任务那条流拉到的最新检查点接着训；连续丢了 LOSS_LIMIT 个会话、
        当前任务那条流拉到的最新检查点一直没往前走，就停下等作者。控制端重启时发现记着的会话已经没了，按状态里记着的当前
        任务那条流算；没有当前任务（真空闲）时不算、不抢。"""
        worker = self.worker
        if worker is None and self.state.data.get("current") and not self.state.data.get("held"):
            try:
                worker = self._current_task()
            except TaskHalt:
                worker = None
        if worker is None or self.state.data.get("held"):
            self.notifier.alert(f"会话 {name} 丢了，现在没有要做的任务，不另抢：{detail}")
            return None
        stream = worker.config.stream
        newest = newest_checkpoint(worker.config.mirror / "checkpoints")
        losses = self.state.data["losses"]
        # 更新之前记下的计数不记流名：那时只有这一条流。
        same = losses.get("stream", stream) == stream and losses["checkpoint"] == newest
        count = losses["count"] + 1 if same else 1
        self.state.data["losses"] = {"count": count, "checkpoint": newest, "stream": stream}
        self.state.save()
        if count >= LOSS_LIMIT:
            return self._halt(f"连续丢了 {count} 个会话，{stream} 拉到的最新检查点一直是 {newest}：{detail}")
        self.notifier.alert(f"会话 {name} 丢了，换一台从 {newest or '零'} 接着训：{detail}")
        return None

    def _wait(self) -> None:
        """hold 时没有会话、也没有要做的：不抢卡，隔一会儿再看队列、resume 和停下的标记。"""
        held = self.state.data.get("held")
        self.notifier.status = f"队列停住了，等作者：{held['reason']}" if held else "队列空着，等任务"
        time.sleep(self.config.poll_seconds)

    def _end_idle(self) -> None:
        if self.state.data.get("idle_since") is not None:
            self.state.data["idle_since"] = None
            self.state.save()
        self.idle_alerts = 0

    def _finish_upload(self) -> str | None:
        """走完时：拉来的都传到 Drive，再核对 Drive 上的最终索引（archive.json）和镜像里的一样；不一样就从镜像补传一次
        （照样先过目标绑定判定）再核对。补传那次传不上去、Drive 又读得到、上面的最终索引还是不对时，不再一轮轮重传。返回
        停下的原因：Drive 上的目录不能写，镜像里没有最终索引，或者补传之后最终索引还是不齐。"""
        repaired = False
        ours = self.config.mirror / "archive.json"
        incomplete = (
            f"存档不完整：Drive 上 {self.config.drive_run}/archive.json（最终索引）和服务器上镜像里的不一样，从镜像补传了"
            f"一次还是不齐；查明原因、把 {ours} 传到那里之后 resume：控制端只重新核对，不再起训练"
        )
        while True:
            if self.superseded:
                # 同一条流上接着训的一件接手了：这次核对不再做，责任留在 finishing 里。
                return None
            if not self.upload():
                if self.drive_conflict:
                    return self.drive_conflict
                if repaired:
                    try:
                        if not self._final_index_on_drive():
                            return incomplete
                    except RemoteError as error:
                        self._report_drive_error(error)
                time.sleep(self.config.sync_minutes * 60)
                continue
            try:
                complete = self._final_index_on_drive()
            except RemoteError as error:
                self._report_drive_error(error)
                time.sleep(self.config.sync_minutes * 60)
                continue
            if complete:
                return None
            if not ours.is_file():
                return (
                    f"存档不完整：镜像里没有最终索引 {ours}（训练程序收场时没把归档做完），Drive 上的存档没法核对；"
                    f"把最终索引补到 Drive 上的 {self.config.drive_run}/archive.json、镜像里放一份同样的，再 resume：控制端只重新核对，不再起训练"
                )
            if repaired:
                return incomplete
            log("Drive 上的最终索引 archive.json 和镜像里的不一样，从镜像补传一次")
            self._stage_final_index()
            repaired = True

    def _final_index_on_drive(self) -> bool:
        """Drive 上的 archive.json 和镜像里的那份内容一样。镜像里没有时核对不了，算不一样。读不了 Drive 抛 RemoteError。"""
        try:
            ours = (self.config.mirror / "archive.json").read_text(encoding="utf-8")
        except FileNotFoundError:
            return False
        theirs = self.drive.read("archive.json")
        try:
            return theirs is not None and json.loads(theirs) == json.loads(ours)
        except ValueError:
            return False

    def _stage_final_index(self) -> None:
        """镜像里的 archive.json 放进待传的存档：下一次上传把它传到 Drive。"""
        staged = self.config.stage / "archive.json"
        shutil.copy2(self.config.mirror / "archive.json", staged)
        status = staged.stat()
        with self.transfers_lock:
            transfers = self._transfers()
            transfers["pulled"]["archive.json"] = f"{status.st_size} {status.st_mtime_ns}"
            self._save_transfers(transfers)

    def _halt(self, reason: str, *, upload: bool = True) -> int:
        """整个控制端停下等作者：记在会话层的状态里，以退出码 0 结束；排着的任务留在队列里。"""
        if upload and self.worker is not None:
            self.worker.upload()
        self.state.data["halted"] = {"at": time.time(), "reason": reason}
        self.state.save()
        self.notifier.halt(f"停下等作者：{reason}")
        return 0

    def _sessions(self) -> list[str] | None:
        """列会话；没列出来隔一会儿再列，五次都不成返回 None。"""
        for attempt in range(5):
            listed = self.colab.sessions()
            if listed is not None:
                return listed
            if attempt < 4:
                time.sleep(self.config.poll_seconds)
        return None

    def _release(self, name: str) -> bool:
        """停掉一个会话，列会话确认它不在了才算停掉；确认不了返回 False。"""
        for attempt in range(3):
            self.colab.stop(name)
            listed = self._sessions()
            if listed is not None and name not in listed:
                return True
            if attempt < 2:
                time.sleep(self.config.poll_seconds)
        return False

    def _record_end(self, session: dict, outcome: str, detail: str) -> None:
        entry = {**session, "ended_at": time.time(), "outcome": outcome, "detail": detail, "balance_end": self.colab.balance()}
        entry.pop("phase", None)
        entry.pop("ending", None)
        self.state.data["sessions"].append(entry)
        self.state.data["session"] = None
        self.state.save()
        log(f"会话 {session['name']} 结束：{outcome}，{detail}")
        lasted = f"开了 {_duration(entry['ended_at'] - session['started_at'])}" if session.get("started_at") else "开了多久不明"
        try:
            spent = f"这个会话花了 {Decimal(session['balance_start']) - Decimal(entry['balance_end'])} 单元"
        except (KeyError, TypeError, ArithmeticError):
            spent = "这个会话花了多少查不到"
        self.broadcaster.post(f"放卡：会话 {session['name']} {lasted}，{spent}，{_balance_text(entry['balance_end'])}")

    def stop_requested(self) -> bool:
        return self.stop_flag.exists()

    # ---- 抢卡 ----

    def grab(self) -> str | None:
        """单账号多路错开重试：服务器把一个分配请求留约 30 秒才回 503，各路起步错开，任何时刻都有请求在等。先抢到的留下，
        多抢到的当场停掉。这次的会话名前缀抢之前就记进状态：控制端抢到一半被停了，重启后先认回那个前缀下已经分配到的。
        授权出错、列不出会话、多抢到的停不掉时抛 ControlError（授权出错是 AuthError）；作者要求停下时返回 None。"""
        config = self.config
        stale = self.state.data.get("grabbing")
        if stale:
            kept = self._settle(stale, take=True)
            # 上一个控制端停下时可能还有请求在路上，服务器稍后才分配：已经认到一台也等过那一阵，再清一遍，只留一台。
            time.sleep(self.colab.request_seconds / 3)
            kept = self._settle(stale, take=True, keep=kept)
            if kept is not None:
                log(f"认回上次抢到的 {kept}")
                return kept
        if self.worker is not None:
            try:
                self.worker._check_fork_source()
                self.worker._inputs()
            except ControlError as error:
                raise TaskHalt(str(error)) from error
        base = f"{config.session_prefix}-{secrets.token_hex(3)}"
        self.state.data["grabbing"] = base
        self.state.save()
        won = threading.Event()
        finished = threading.Event()
        single = threading.Event()
        failures: list[str] = []
        timeouts = threading.Event()
        auth: list[str] = []
        lock = threading.Lock()

        def ours_exists() -> bool:
            listed = self.colab.sessions()
            return bool(listed) and any(name.startswith(f"{base}-") for name in listed)

        def lane(number: int) -> None:
            attempt = 0
            if finished.wait((number - 1) * config.grab_period_seconds / config.lanes):
                return
            while not finished.is_set():
                if number > 1 and single.is_set():
                    return
                attempt += 1
                began = time.monotonic()
                result, output = self.colab.new(f"{base}-{number}-{attempt}", config.gpu)
                if result == "ok":
                    won.set()
                    finished.set()
                    return
                with lock:
                    failures.append(result)
                if output == "timeout":
                    timeouts.set()
                if result == "auth":
                    auth.append(output.strip()[-300:])
                    finished.set()
                    return
                # 别的路已经抢到、授权出错，或者作者要求停下：不再查前缀。超时的这一次上面已经记下，收尾时照样再清一遍。
                if finished.is_set():
                    return
                # 超时的请求可能其实分配到了；到了同时持有的上限也可能是自己这次占着：先看这次的前缀下有没有。
                if result == "too_many" or output == "timeout":
                    try:
                        mine = ours_exists()
                    except AuthError as error:
                        auth.append(str(error))
                        finished.set()
                        return
                    if mine:
                        won.set()
                        finished.set()
                        return
                if result == "too_many":
                    single.set()
                # 每路一个周期约 grab_period_seconds（请求本身约占 30 秒），另加一点抖动。
                rest = config.grab_period_seconds - (time.monotonic() - began) + random.uniform(0, config.grab_period_seconds / 5)
                if finished.wait(max(0.0, rest)):
                    return

        started = time.monotonic()
        alerted = False
        self.notifier.status = f"抢 {config.gpu}"
        lanes = [threading.Thread(target=lane, args=(number,), daemon=True) for number in range(1, config.lanes + 1)]
        for thread in lanes:
            thread.start()
        while any(thread.is_alive() for thread in lanes):
            if self.stop_requested():
                finished.set()
            if not alerted and time.monotonic() - started > config.grab_alert_hours * 3600:
                alerted = True
                self.notifier.alert(f"抢了 {config.grab_alert_hours:g} 小时还没抢到 {config.gpu}，接着抢")
            self.notifier.status = f"抢 {config.gpu}：已失败 {len(failures)} 次"
            time.sleep(1)
        if auth:
            # 授权出错：不再列会话、不再发请求。这次的前缀留在状态里，resume 之后先认回它下面分配到的，多的停掉。
            raise AuthError(f"Colab 授权出错，没再重试：{auth[0]}")
        # 各路都返回了，按这次的前缀列一遍，只留一台。超时被杀掉的请求可能稍后才分配成功：过一会儿再清一遍。
        keep = self._settle(base, take=won.is_set() and not self.stop_requested())
        if timeouts.is_set():
            time.sleep(self.colab.request_seconds / 3)
            self._settle(base, keep=keep)
        if keep is None:
            self.state.data["grabbing"] = None
            self.state.save()
            return None
        log(f"抢到 {config.gpu}：{keep}，之前失败 {len(failures)} 次")
        self.broadcaster.post(f"抢到 {config.gpu}：会话 {keep}，这一轮抢了 {_duration(time.monotonic() - started)}，失败 {len(failures)} 次")
        if alerted:
            self.notifier.alert(f"抢到了 {config.gpu}：{keep}")
        return keep

    def _settle(self, base: str, *, take: bool = False, keep: str | None = None) -> str | None:
        """这个前缀下的会话只留一台（take 时留 keep，keep 没给或已经不在了就留列出来的第一台；否则只留 keep），其余停掉；
        返回留下的那台。"""
        listed = self._sessions()
        if listed is None:
            raise ControlError(f"列不出会话，前缀 {base} 下抢到的运行时可能还在计费：去 Colab 看一眼再 resume")
        ours = [name for name in listed if name.startswith(f"{base}-")]
        if take and keep not in ours and ours:
            keep = ours[0]
        for name in ours:
            if name != keep:
                if not self._release(name):
                    raise ControlError(f"多抢到的 {name} 没停掉，还在计费：去 Colab 停掉它再 resume")
                log(f"多抢到的 {name} 已停")
        return keep

    # ---- 一个会话 ----

    def _connect(self, connection: Connection) -> bool:
        """连上运行时；确认会话在之后 reconnect_seconds 内一直连不上算失败。每次连之前先确认会话还在：colab CLI 列会话
        时会删掉本地记录里服务器上已经没有的会话，之后再按这个名字连，它会当成新会话另开一台。列不出会话时既不连也不算丢
        （算丢会把还在跑的那台停掉），一直列不出时通知一次，接着试；列会话恢复后重新给满 reconnect_seconds。第一次没连上
        之后都带 --force 连：只有控制端连这台运行时，挡着的只会是它自己断掉的那条旧连接。授权出错抛 AuthError。"""
        began = time.monotonic()
        deadline: float | None = None
        alerted = False
        tries = 0
        while True:
            listed = self.colab.sessions()
            if listed is None:
                deadline = None
                if not alerted and time.monotonic() - began >= self.config.reconnect_seconds:
                    alerted = True
                    self.notifier.alert(f"一直列不出会话，连不上 {connection.session}，接着试")
            elif connection.session not in listed:
                return False
            else:
                if deadline is None:
                    deadline = time.monotonic() + self.config.reconnect_seconds
                if connection.open(min(60.0, max(1.0, deadline - time.monotonic())), force=tries > 0):
                    return True
                tries += 1
                if time.monotonic() >= deadline:
                    return False
            time.sleep(5)

    def drive_session(self, session: dict, adopted: bool) -> tuple[str, str]:
        """管一个会话直到它结束，在上面按顺序一件件做任务：complete（release 时最后一件走完了）、continue（换一台接着训当前
        任务）、lost、halt、idle（队列空了：release 马上放卡；hold 空到上限、或者空着开到了时长）；连同说明。"""
        directory = self.config.control_directory / "sessions" / session["name"]
        connection = Connection(self.config, session["name"], directory / "ssh.log")
        if not self._connect(connection):
            return "lost", "连不上运行时，或者会话已经没了"
        try:
            return self._run_session(connection, session, adopted)
        except AuthError:
            # 授权出错：不停会话，会话记在状态里，resume 之后认回来。
            raise
        except ControlError as error:
            return "halt", str(error)
        finally:
            connection.close()

    def _run_session(self, connection: Connection, session: dict, adopted: bool) -> tuple[str, str]:
        """一个会话上一件接一件：同一时刻只做一件。一件走完了，会话还要用（hold，或者后面还排着）就做下一件，不停会话：这条流
        的最终索引核对交到后台；下一件接着训同一条流、目标更大时接手它，不等这次核对（见 _take_over）。任务出错时
        hold 只停住队列（卡留着、按空闲计时），release 停会话、停下等作者。作者要求停下是整个控制端的事：停当前任务、拉完、
        停会话，排着的留在队列里；起任何一件之前都先看这个要求（见 _drive）。"""
        while True:
            try:
                worker = self._current_task()
            except TaskHalt as error:
                self._announce_task("error", str(error))
                if self.config.policy != "hold":
                    return "halt", str(error)
                self._pause(str(error))
                worker = None
            if worker is None:
                # 当前那件的流在后台收尾（不等它，但也做不了它）时，release 也留着卡等一等。
                if self.config.policy != "hold" and not self._blocked():
                    if self.stop_requested():
                        return "halt", "作者要求停下：没有在做的任务，停会话"
                    return "idle", "队列空了"
                ended = self._idle(connection, session)
                if ended is not None:
                    return ended
                continue
            self._end_idle()
            worker.start_uploads()
            outcome, detail = self._run_task(connection, session, adopted, worker)
            adopted = False
            if outcome == "halt" and self.stop_requested():
                return outcome, detail
            if outcome == "halt":
                self._announce_task("error", detail)
            if outcome == "complete" and (self.config.policy == "hold" or self._more_work()):
                self._hand_off(worker, detail)
                continue
            if outcome == "halt" and self.config.policy == "hold":
                self._task_exited(worker)
                self._pause(detail)
                continue
            return outcome, detail

    def _idle(self, connection: Connection, session: dict) -> tuple[str, str] | None:
        """hold 时队列空了（或者停住了）：留着卡，连接照常挂着、照常查会话在不在。记下空闲的起点并通知，每
        idle_alert_minutes 通知一次"卡空着，计费中"，空到 idle_release_minutes 就结束这个会话（拉的都拉完了，之后队列再有
        任务才重新抢卡）；空着时会话开到 session_hours 也照常停掉，不另抢。有要做的了返回 None（空闲计时由做任务的那边
        清零）；会话该结束时返回结果和说明。"""
        config = self.config
        state = self.state.data
        if state.get("idle_since") is None:
            state["idle_since"] = time.time()
            session["phase"] = "idle"
            self.state.save()
            held = state.get("held")
            current = state.get("current")
            if held:
                why = f"队列停住了（{held['reason']}）"
            elif self._blocked():
                why = f"{current['name']} 等 {current['stream']} 在后台的收尾"
            else:
                why = "队列空了"
            self.notifier.alert(f"{why}，留着 {session['name']}：空到 {config.idle_release_minutes:g} 分钟放卡")
        while True:
            self._take_resume()
            # 停住时撤掉的当前任务在这里就结算，不等下一件开始。
            with self.queue.locked():
                self._settle_cancelled(self.queue.entries())
            if self.stop_requested():
                return "halt", "作者要求停下：没有在做的任务，停会话"
            if self._has_work():
                return None
            idle = time.time() - state["idle_since"]
            self.notifier.status = f"空闲：{session['name']}，空了 {idle / 60:.0f} 分钟"
            if idle >= config.idle_release_minutes * 60:
                self.notifier.alert(f"{session['name']} 空了 {idle / 60:.0f} 分钟，放卡")
                return "idle", f"空了 {idle / 60:.0f} 分钟，放卡"
            if time.time() - session["started_at"] >= config.session_hours * 3600:
                return "idle", f"空着开到了 {config.session_hours:g} 小时，停掉"
            alerts = int(idle // (config.idle_alert_minutes * 60))
            if alerts > self.idle_alerts:
                self.idle_alerts = alerts
                self.notifier.alert(f"卡空着，计费中：{session['name']} 空了 {idle / 60:.0f} 分钟")
            if not connection.alive():
                log(f"和 {session['name']} 的连接断了，重连")
                if not self._connect(connection):
                    return "lost", "连接断了，重连不上"
            time.sleep(config.poll_seconds)

    def _run_task(self, connection: Connection, session: dict, adopted: bool, worker: Controller) -> tuple[str, str]:
        """在会话上做当前这件任务，管到训练命令退出或者会话出事：complete、continue、lost、halt；连同说明。"""
        directory = worker.config.run_directory / "sessions" / session["name"]
        try:
            return self._drive(connection, session, adopted, directory, worker)
        except AuthError:
            raise
        except ControlError as error:
            return "halt", str(error)

    def _drive(self, connection: Connection, session: dict, adopted: bool, directory: Path, worker: Controller) -> tuple[str, str]:
        config = worker.config
        task = worker.task
        try:
            # 先看这件任务这一次的训练（记号对得上的才算，见 POLL_SCRIPT）：同一个会话上停住过又接着做的，可能还在跑。
            status = worker._poll(connection)[0]
            if adopted:
                log(f"认回会话 {session['name']}：任务 {task['name']} 的训练 {status}")
            worker.running = status == "running"
            if status == "absent":
                if self.stop_requested():
                    return "halt", f"作者要求停下：任务 {task['name']} 还没起训练，没起"
                # 这一次起训练的记号先记下再起：控制端在起之前没了，重启后认回时不会把上一次（或者上一件）留下的退出码
                # 算到这一次头上。
                task["launch"] = f"{task['id']}.{secrets.token_hex(4)}"
                # 播报里这件用了多久，从第一次起训练算起。
                task.setdefault("started_at", time.time())
                names = session.setdefault("tasks", [])
                if task["name"] not in names:
                    names.append(task["name"])
                self.state.save()
                self.prepare(connection, session, directory, worker)
                worker.running = True
            elif session["phase"] != "training":
                session["phase"] = "training"
                self.state.save()
        except RemoteError as error:
            return "lost", f"准备运行时失败：{error}"
        requested: str | None = None
        stop_deadline = 0.0
        last_sync = time.monotonic()
        failures = 0
        while True:
            time.sleep(config.poll_seconds)
            if not connection.alive():
                log(f"和 {session['name']} 的连接断了，重连")
                if not self._connect(connection):
                    return "lost", "连接断了，重连不上"
            try:
                status, newest_segment = worker._poll(connection)
                if status.startswith("exit "):
                    worker.running = False
                    code = int(status.split()[1])
                    worker.pull(connection, directory)
                    left = worker._unarchived(connection)
                    if left:
                        log(f"训练程序没把 {'、'.join(left[:3])} 归档进存档，补做一次")
                        try:
                            connection.script(ARCHIVE_SCRIPT, config.remote_root, config.remote_out, config.remote_code, timeout=3 * 3600)
                        except RemoteError as error:
                            log(f"补做归档没成：{error}")
                        worker.pull(connection, directory)
                        left = worker._unarchived(connection)
                    outcome, detail = judge_exit(code, newest_record(config.mirror), requested, reached_steps(config.mirror), config.target_steps)
                    if left:
                        # 这些只在运行时上：原样拉到服务器上再停会话。拉不成抛 RemoteError，下一轮连同上面再来一遍。
                        worker._pull_unarchived(connection, left)
                        more = f" 等 {len(left)} 个目录" if len(left) > 3 else ""
                        return "halt", f"{detail}；没归档的 {'、'.join(left[:3])}{more}（训练程序收场时和补做时都没归档成）原样拉到了服务器上的 unarchived/ 下，要补进存档"
                    if outcome == "continue" and requested is None:
                        self.notifier.alert(detail)
                    if requested == "author" and outcome == "continue":
                        return "halt", "作者要求停下：训练已按正常停下的方式停了，都拉回来了"
                    if requested == "conflict" and outcome == "continue":
                        return "halt", f"{worker.drive_conflict}（训练已按正常停下的方式停了，都拉回来了）"
                    return outcome, detail
                if status != "running":
                    worker.running = False
                    worker.pull(connection, directory)
                    return "halt", f"训练程序不见了（{status}），没有退出码；看 {directory.name} 的训练日志"
                age = time.time() - session["started_at"]
                if requested is None and self.stop_requested():
                    requested = "author"
                elif requested is None and worker.drive_conflict:
                    # 认回会话之后，传 Drive 的线程才查出 Drive 上的目录不是这一遍的：不写不删，按正常停下的方式停训练。
                    requested = "conflict"
                elif requested is None and age >= config.session_hours * 3600:
                    requested = "rotate"
                if requested and not stop_deadline:
                    log(f"按正常停下的方式停训练（{requested}）")
                    connection.run(f"kill -TERM $(cat {shlex.quote(config.remote_root)}/train.pid)")
                    stop_deadline = time.monotonic() + config.stop_timeout_minutes * 60
                    self.notifier.status = f"停训练：{session['name']}"
                elif stop_deadline and time.monotonic() > stop_deadline:
                    worker.pull(connection, directory)
                    return "lost", f"训练程序 {config.stop_timeout_minutes:g} 分钟内没停下，回到拉到的最后一份检查点"
                # 新的训练段一写下记录就拉一次：会话在第一次定时拉取之前没了，下一台也能把这一段记成意外中断。
                fresh = SEGMENT_NAME.fullmatch(newest_segment) and not (config.mirror / newest_segment / "segment.json").exists()
                if fresh or time.monotonic() - last_sync >= config.sync_minutes * 60:
                    worker.pull(connection, directory)
                    worker.upload_now.set()
                    last_sync = time.monotonic()
                    newest = newest_checkpoint(config.mirror / "checkpoints")
                    self.notifier.status = f"训练中：{session['name']}，{task['name']}，开了 {age / 3600:.1f} 小时，最新检查点 {newest}"
                failures = 0
            except RemoteError as error:
                failures += 1
                log(f"运行时上的操作失败（连续第 {failures} 次），下一轮再试：{error}")
                if failures == 3:
                    self.notifier.alert(f"会话 {session['name']} 上的操作连续失败 3 次：{error}")

    def _poll(self, connection: Connection) -> tuple[str, str]:
        """这件任务这一次起的训练命令的状态（见 POLL_SCRIPT），和运行时上这条流已经写下记录的最新训练段的目录名（没有是
        空串）。"""
        token = self.task.get("launch") or ""
        lines = connection.script(POLL_SCRIPT, self.config.remote_root, self.config.remote_out, token, timeout=60).splitlines()
        return (lines[0].strip() if lines else ""), (lines[1].strip() if len(lines) > 1 else "")

    # ---- 准备运行时 ----

    def prepare(self, connection: Connection, session: dict, directory: Path, worker: Controller) -> None:
        """为当前任务准备运行时：这个会话第一次准备时装工具、记环境；游戏包每个会话传一次，每份宿主包、每个 commit 的代码
        一个会话里只准备一次，准备下一件不清掉已经准备好的；放回训练目录（运行时上已经有这条流的训练目录时先拉、不放回）；
        写凭证；起训练。"""
        config = worker.config
        directory.mkdir(parents=True, exist_ok=True)
        self.notifier.status = f"准备运行时：{session['name']}，{worker.task['name']}"
        prepared = session.get("prepared")
        if prepared is None:
            connection.script(TOOLS_SCRIPT, config.remote_root)
            prepared = session["prepared"] = {"game": False, "hosts": [], "code": []}
            self.state.save()
        environment = None if "environment" in session else _key_values(connection.script(ENVIRONMENT_SCRIPT, timeout=120))
        self.upload_packages(connection, session, worker, directory)
        if config.commit not in prepared["code"]:
            values = worker.setup_runtime(connection, directory)
            prepared["code"].append(config.commit)
            self.state.save()
            if environment is not None:
                environment.update(values)
        if environment is not None:
            self.record_environment(session, environment)
        # 运行时上已经有这条流的训练目录、而且是放回完了的（同一个会话上做过它，或者控制端在放回之后没了）：它可能比服务器
        # 上的镜像新，先照正常的拉取拉到服务器，不拿镜像盖它；拉不下来就停下等作者，不放回。放回到一半就没了的（没有放回完的
        # 标记）不算，重新从镜像放回，绝不反向拉。
        check = f"test -d {shlex.quote(config.remote_out)} && test -f {shlex.quote(config.remote_restored)} && echo yes || echo no"
        if connection.run(check).strip() == "yes":
            log(f"运行时上已经有 {config.stream} 的训练目录：先拉到服务器，不放回镜像")
            try:
                worker.pull(connection, directory)
            except (RemoteError, ControlError) as error:
                raise ControlError(f"运行时上已经有 {config.stream} 的训练目录，拉到服务器时出错，没有放回镜像：{error}") from error
            worker.restore(connection, mirror=False)
        else:
            worker.restore(connection)
        # 凭证只给这件任务的流：上一件的那份先删掉，这一件没配通 Drive 时训练程序就看不到凭证。
        connection.run(f"rm -f {shlex.quote(config.remote_root)}/drive-check.json")
        worker.write_receipt(connection, session)
        worker.launch(connection, session)

    def write_receipt(self, connection: Connection, session: dict) -> None:
        """Drive 上那一份配通了才在运行时上写凭证：这一遍能往 Drive 的 runs/<流名>/ 写（_drive_owned），并且当场试写、
        删掉都成了。没配通不写，训练命令照常起：正式训练由启动条件第 8 条拒绝启动，试跑不查。会话中途 Drive 断了不再管凭证，
        拉来的先积在服务器上。"""
        config = self.config
        if not self._drive_owned():
            self.notifier.alert("Drive 上那一份没配通（查不了，或者那里不是这一遍的），这个会话不写凭证：正式训练会被启动条件第 8 条拒绝启动")
            return
        try:
            self.drive.probe()
        except RemoteError as error:
            self._report_drive_error(error)
            self.notifier.alert(f"往 Drive 试写没成，这个会话不写凭证：正式训练会被启动条件第 8 条拒绝启动（{error}）")
            return
        elapsed = max(0.0, time.time() - session["started_at"])
        connection.script(RECEIPT_SCRIPT, config.remote_root, config.stream, config.drive_run, f"{elapsed:.0f}", repr(config.session_hours))

    def upload_packages(self, connection: Connection, session: dict, worker: Controller, directory: Path) -> None:
        """游戏包每个会话传一次；每份不同的宿主包（按 SHA-256 分）一个会话里只传一次，各解到自己的目录。两端比 SHA-256。"""
        config = worker.config
        prepared = session["prepared"]
        if not prepared["game"]:
            self._send_package(connection, config.game_package, f"{config.remote_root}/game", "game", directory)
            prepared["game"] = True
            self.state.save()
        digest = worker.host_digest
        if digest not in prepared["hosts"]:
            self._send_package(connection, config.host_package, worker.remote_host, "host", directory)
            prepared["hosts"].append(digest)
            self.state.save()

    def _send_package(self, connection: Connection, name: str, target: str, kind: str, directory: Path) -> None:
        local = self.config.home / "packages" / name
        remote = f"{self.config.remote_root}/{name}"
        connection.rsync("--partial", str(local), connection.remote(remote), timeout=3 * 3600)
        found = connection.run(f"sha256sum {shlex.quote(remote)}", timeout=600).split()[0]
        if found != _digest(local):
            raise RemoteError(f"{name} 传到运行时上的 SHA-256 和服务器上的不一样")
        output = connection.script(PACKAGE_SCRIPT, self.config.remote_root, remote, target, kind, timeout=1800)
        with open(directory / "packages.log", "a", encoding="utf-8") as file:
            file.write(f"{name} → {target}\n{output}")
        if "PACKAGE_OK" not in output:
            raise RemoteError(f"解开 {name} 没过：{output.strip()[-300:]}")

    @property
    def host_digest(self) -> str:
        return _digest(self.config.home / "packages" / self.config.host_package)

    @property
    def remote_host(self) -> str:
        """运行时上这件任务的宿主包解开的目录：每份不同的宿主包一个。"""
        return f"{self.config.remote_root}/hosts/{self.host_digest[:16]}"

    def setup_runtime(self, connection: Connection, directory: Path) -> dict[str, str]:
        """在运行时上取这件任务的 commit 的代码、装依赖，核对 torch 能用显卡；返回 torch、triton 的版本。"""
        config = self.config
        try:
            output = connection.script(SETUP_SCRIPT, config.repository, config.commit, config.remote_code, timeout=1800)
        except RemoteError as error:
            (directory / "setup.log").write_text(str(error), encoding="utf-8")
            raise
        (directory / "setup.log").write_text(output, encoding="utf-8")
        values = _key_values(output)
        if "SETUP_OK" not in output or values.get("cuda_available") != "True":
            raise RemoteError(f"装环境没过：{output.strip()[-300:]}")
        return {key: values.get(key, "") for key in ("torch", "triton")}

    def record_environment(self, session: dict, environment: dict[str, str]) -> None:
        """记下这个会话的环境；和上一个记了环境的会话不同时标出并通知（ADR 0016：换了环境要重新取资格）。"""
        session["environment"] = environment
        previous = next((entry["environment"] for entry in reversed(self.state.data["sessions"]) if entry.get("environment")), None)
        if previous is not None:
            changed = {key: [previous.get(key), environment.get(key)] for key in sorted(set(previous) | set(environment)) if previous.get(key) != environment.get(key)}
            if changed:
                session["environment_changed"] = changed
                described = "，".join(f"{key} {old} → {new}" for key, (old, new) in changed.items())
                self.notifier.alert(f"会话 {session['name']} 的环境和上一个不同：{described}；评测前要在新环境下重新取资格")
        self.state.save()

    def restore(self, connection: Connection, *, mirror: bool = True) -> None:
        """把服务器上的训练目录镜像放回运行时，同一条训练命令就从最新的一份检查点接着训。放回之前先逐组核对评测结果（见
        _drop_groups_without_records）。上一台在拉存档之前没了时，镜像那次删掉、改掉的旧文件先放回去，再放镜像（同名的
        以镜像为准）：留存会把它们重新归档。宿主构建的包放回运行时的存档目录：训练目录里一直留着宿主构建，包在存档里时
        归档不会重打一份。上传账本里拉到过的包名都写进存档目录的 PULLED_PACKS：镜像可能是那些包打出来之前拉的，归档
        另起包名，不会以同名的包顶掉服务器上和 Drive 上的那一份。分出的试跑还没有自己的检查点时，把来源检查点传上去（见
        _fork_source）。运行时上已经有这条流的训练目录、刚拉到服务器上时（mirror 为 False），不放回镜像（也不用核对评测
        结果：每局文件还在运行时上），别的照做。"""
        config = self.config
        if mirror:
            self._drop_groups_without_records()
        connection.run(f"mkdir -p {shlex.quote(config.remote_out)} {shlex.quote(config.remote_archive)}")
        with self.transfers_lock:
            transfers = self._transfers()
        packs = sorted({relative for table in ("pulled", "uploaded") for relative in transfers[table] if relative.endswith(".tar.zst")})
        target, partial = shlex.quote(f"{config.remote_archive}/{PULLED_PACKS}"), shlex.quote(f"{config.remote_archive}/{PULLED_PACKS}.tmp")
        connection.run(f"cat > {partial} && mv {partial} {target}", input=json.dumps(packs, ensure_ascii=False))
        if mirror and config.dropped.is_dir() and any(config.dropped.iterdir()):
            connection.rsync(f"{config.dropped}/", connection.remote(f"{config.remote_out}/"))
        if mirror and any(config.mirror.iterdir()):
            connection.rsync(f"{config.mirror}/", connection.remote(f"{config.remote_out}/"))
        builds = config.stage / HOST_BUILDS
        if builds.is_dir():
            connection.rsync(f"{builds}", connection.remote(f"{config.remote_archive}/"))
        fork = self._fork_source()
        if fork is not None:
            self.upload_fork_source(connection, *fork)
        marker = config.remote_restored
        connection.run(f"mkdir -p {shlex.quote(marker.rsplit('/', 1)[0])} && touch {shlex.quote(marker)}")

    def _fork_source(self) -> tuple[Path, str] | None:
        """分出的来源在服务器上的文件和这个会话的训练命令带的 --fork-from：配置里声明了来源、镜像里还没有这条运行自己的
        检查点时，--fork-from 是来源传到运行时上的位置（remote_root 下的 fork-source/）；有了自己的检查点就从它接着训，
        不带（训练程序会拒绝），返回 None。来源是链接时传它指向的那份检查点，用那份的文件名：训练程序把来源的文件名记进
        训练段记录的 started_from。解析不了链接（成环、上级目录不让进）时停下等作者。"""
        config = self.config
        if config.fork_from is None or newest_checkpoint(config.mirror / "checkpoints"):
            return None
        try:
            local = config.fork_from.resolve()
        except (OSError, RuntimeError) as error:  # Python 3.12 遇到成环的链接抛 RuntimeError
            raise self._unreadable_fork_source(error) from error
        return local, f"{config.remote_root}/fork-source/{local.name}"

    def _unreadable_fork_source(self, error: BaseException | None = None) -> ControlError:
        detail = f"（{error}）" if error is not None else ""
        return ControlError(f"分出的来源检查点在服务器上不在或读不了：{self.config.fork_from}{detail}；放回这份文件或改配置里的 fork_from 再 resume")

    def _check_fork_source(self) -> None:
        """还要从来源分出（见 _fork_source）时，抢卡之前看来源能不能作为普通文件读到；不能就停下等作者，不白占一台运行时。"""
        fork = self._fork_source()
        if fork is None:
            return
        try:
            readable = fork[0].is_file() and os.access(fork[0], os.R_OK)
        except OSError as error:  # Python 3.12 的 is_file() 遇到不让进的上级目录抛 PermissionError
            raise self._unreadable_fork_source(error) from error
        if not readable:
            raise self._unreadable_fork_source()

    def upload_fork_source(self, connection: Connection, local: Path, remote: str) -> None:
        """把服务器上分出的来源检查点 local 传到运行时上的 remote，两端比 SHA-256。抢到运行时之后来源没了、读不了时停下等
        作者：换一台也传不上去。"""
        try:
            with local.open("rb") as file:
                expected = hashlib.file_digest(file, "sha256").hexdigest()
        except OSError as error:
            raise self._unreadable_fork_source(error) from error
        connection.run(f"mkdir -p {shlex.quote(remote.rsplit('/', 1)[0])}")
        connection.rsync("--partial", str(local), connection.remote(remote), timeout=3 * 3600)
        found = connection.run(f"sha256sum {shlex.quote(remote)}", timeout=600).split()[0]
        if found != expected:
            raise RemoteError(f"分出的来源 {local.name} 传到运行时上的 SHA-256 和服务器上的不一样")

    @property
    def remote_inputs(self) -> str:
        """运行时上这件任务的正式训练输入（见 LAUNCH_INPUTS）的目录：在训练目录和存档目录之外，不进镜像、存档和 Drive。"""
        return f"{self.config.remote_root}/inputs/{self.task['name']}"

    def _inputs(self) -> list[tuple[str, str, Path, list[tuple[Path, str]]]]:
        """这件任务给训练命令的输入（见 launch_inputs）；不在、读不了时抛 ControlError，停下等作者：换一台也传不上去。抢卡
        之前先看一次，不白占一台运行时。"""
        try:
            return launch_inputs(self.config)
        except ControlError as error:
            raise self._input_problem(str(error)) from error

    @staticmethod
    def _input_problem(message: str) -> ControlError:
        return ControlError(f"{message}；放回之后 resume，或者撤掉这件、改过任务描述（单流配置是配置）再起")

    def upload_inputs(self, connection: Connection) -> list[str]:
        """把这件任务的输入（见 LAUNCH_INPUTS）传到运行时上的 remote_inputs 下，返回训练命令要带的参数；没给就什么都不传，
        返回空的。每次起训练都重新传：先清掉运行时上这件任务原来那一份，传完逐个文件两端比 SHA-256，运行时上多了、少了、
        不一样的都不算传成了。"""
        inputs = self._inputs()
        if not inputs:
            return []
        expected = {}
        for _, _, _, files in inputs:
            for local, relative in files:
                try:
                    with local.open("rb") as file:
                        expected[relative] = hashlib.file_digest(file, "sha256").hexdigest()
                except OSError as error:
                    raise self._input_problem(f"正式训练的输入 {local} 在服务器上读不了（{error}）") from error
        remote = self.remote_inputs
        places = " ".join(shlex.quote(f"{remote}/{flag.removeprefix('--')}") for flag, _, _, _ in inputs)
        connection.run(f"rm -rf {shlex.quote(remote)} && mkdir -p {places}")
        arguments = []
        for flag, place, source, _ in inputs:
            if "/" not in place:
                # 记录目录连同各轮的子目录：-L 把链接换成它指向的那一份，运行时上只有普通文件和目录。
                connection.rsync("-L", f"{source}/", connection.remote(f"{remote}/{place}/"), timeout=3 * 3600)
            else:
                connection.rsync("--partial", str(source), connection.remote(f"{remote}/{place}"), timeout=3 * 3600)
            arguments += [flag, f"{remote}/{place}"]
        found = json.loads(connection.script(DIGESTS_SCRIPT, remote, timeout=1800))
        if found != expected:
            differing = sorted(relative for relative in found.keys() | expected.keys() if found.get(relative) != expected.get(relative))
            raise RemoteError(f"正式训练的输入 {'、'.join(differing[:3])} 传到运行时上的 SHA-256 和服务器上的不一样（或者多了、少了）")
        return arguments

    def _drop_groups_without_records(self) -> None:
        """逐组核对镜像（和 dropped/）里的评测结果：一组评完时评测端写下的每局文件（见 run_files），都要能在这一组的结果
        写下之后打的、已经拉到服务器或传到 Drive 的包里找到（见 _archive_evidence）。同一组重评时文件名不变，之前那次评测
        打的包里的同名文件是上一次的，不算。找不到的组（会话在归档之前没了，那些文件只在运行时上）删掉组的结果，下一会话
        按欠着的组重评；同一个评测点的汇总一起作废。镜像和 dropped/ 里的都删，放回时不会带回去。复评的组也这样核对：没有
        每局文件的旧复评组删掉（复评只由同一次评测拿来比，下一次复评写在新序号的目录里）。"""
        config = self.config
        bases = (config.mirror, config.dropped)
        groups = sorted({path.relative_to(base).as_posix() for base in bases for pattern in EVALUATION_GROUPS for path in base.glob(pattern)})
        if not groups:
            return
        evidence = self._archive_evidence()
        dropped: dict[str, list[str]] = {}
        for relative in groups:
            point = relative.rsplit("/", 2)[0]
            if all(self._group_archived(base / relative, point, *evidence) for base in bases if (base / relative).is_file()):
                continue
            for base in bases:
                (base / relative).unlink(missing_ok=True)
            dropped.setdefault(point, []).append(Path(relative).stem)
        for point, names in dropped.items():
            for base in bases:
                (base / point / EVALUATION_SUMMARY).unlink(missing_ok=True)
            log(f"{point} 的组 {'、'.join(names)} 的每局文件没进存档，删掉组的结果和这个评测点的汇总，下一会话重评")

    def _archive_evidence(self) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """按训练目录的归档索引，评测的每局文件进了哪些已经拉到服务器或传到 Drive 的包。这里只看文件在不在存档里，不写
        Drive。传过的只算账本记着传到当前目标、核对过的：旧格式账本还没采纳（Drive 一时查不了）、或者记的是别的目标时，
        它声称已传的包不算。

        - landed：每局文件（相对训练目录）→ 装着它的、拉到或传过的包里最晚的打包时刻。包里记了文件名和打包时刻
          （members）时用。
        - listed：同上，但不管包落没落地：哪些文件有记了名字的包装着。
        - directories：打过不记文件名的包（训练程序早于"包里记文件名"时打的）的目录 → 最近一次归档成功的开始时刻（秒）；
          这些包都拉到或传过了才算。每次归档都把目录里当时有的文件打进包，归档开始之前写下的每局文件，不在记了名字的包里，
          就在这些不记名字的包里。同一个目录先由旧训练程序、再由新的归档时，两种包都有。"""
        try:
            index = json.loads((self.config.mirror / "archive.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            index = {}
        last = index.get("last_archive") or {}
        try:
            archived_at = datetime.fromisoformat(last["at"]).timestamp() if last.get("archived") else None
        except (KeyError, TypeError, ValueError):
            archived_at = None
        with self.transfers_lock:
            transfers = self._transfers()
        landed_tars = transfers["pulled"].keys() | self._uploaded_here(transfers).keys()
        landed: dict[str, float] = {}
        listed: dict[str, float] = {}
        directories: dict[str, float] = {}
        for directory, entry in (index.get("packed") or {}).items():
            if not directory.startswith("evaluations/"):
                continue
            members = entry.get("members") or {}
            unnamed = set(entry.get("tars") or [entry.get("tar")]) - members.keys()
            if unnamed and archived_at is not None and unnamed <= landed_tars:
                directories[directory] = archived_at
            for tar, member in members.items():
                for name in member["files"]:
                    key = f"{directory}/{name}"
                    listed[key] = max(listed.get(key, member["packed_at"]), member["packed_at"])
                    if tar in landed_tars:
                        landed[key] = max(landed.get(key, member["packed_at"]), member["packed_at"])
        return landed, listed, directories

    @staticmethod
    def _group_archived(path: Path, point: str, landed: dict[str, float], listed: dict[str, float], directories: dict[str, float]) -> bool:
        """这一组的结果（path）写下之后，它的每局文件都打进了已经拉到或传过的包。记了名字的包里有这一版（打包时刻不早于
        结果）时就看那个包落没落地；没有时只能在不记名字的包里：那些包都落了地、结果写在最近一次归档开始的那一秒之前才算
        （索引只记到秒，同一秒里分不清先后）。"""
        try:
            written = path.stat().st_mtime
            names = run_files(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError):
            return False

        def archived(name: str) -> bool:
            key = f"{point}/{name}"
            if listed.get(key, -1.0) >= written:
                return landed.get(key, -1.0) >= written
            return directories.get(f"{point}/{name.split('/')[0]}", -1.0) > written

        return all(archived(name) for name in names)

    def launch(self, connection: Connection, session: dict) -> None:
        """在运行时上起这件任务的训练命令：用它的 commit 的代码目录和它的宿主包，带这一次的记号（见 POLL_SCRIPT）。给了
        正式训练的输入的，先传上去（见 upload_inputs），再带上指向它们的参数。"""
        config = self.config
        token = self.task["launch"]
        count = len(self.state.data["sessions"]) + 1
        own = newest_checkpoint(config.mirror / "checkpoints")
        fork = self._fork_source()
        source = fork[1] if fork else None
        inputs = self.upload_inputs(connection)
        arguments = [
            "--host", f"{self.remote_host}/neowmind-host",
            "--out", config.remote_out,
            "--stream", config.stream,
            *config.train_arguments,
            *(("--fork-from", source) if source else ()),
            *inputs,
        ]  # fmt: skip
        log_path = f"{config.remote_logs}/train-{count:03d}-{token.rsplit('.', 1)[-1]}.log"
        pid = connection.script(LAUNCH_SCRIPT, config.remote_root, config.remote_code, log_path, token, *arguments).strip()
        if not pid:
            raise RemoteError("训练命令没起来")
        session["phase"] = "training"
        self.state.save()
        self.notifier.status = f"训练中：{session['name']}，{self.task['name']}"
        log(f"在 {session['name']} 上起了任务 {self.task['name']} 的训练（进程 {pid}），从 {own or source or '零'} 起")

    # ---- 拉取和上传 ----

    def _transfers(self) -> dict:
        if self.transfers_path.exists():
            return json.loads(self.transfers_path.read_text(encoding="utf-8"))
        return {"pulled": {}, "uploaded": {}}

    def _save_transfers(self, transfers: dict) -> None:
        partial = self.transfers_path.with_name(self.transfers_path.name + ".tmp")
        partial.write_text(json.dumps(transfers, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(partial, self.transfers_path)

    def pull(self, connection: Connection, directory: Path) -> None:
        """先拉训练目录的镜像，再拉存档目录里新的和改过的文件：训练程序清训练目录之前已经把那些东西归进了存档，所以镜像
        这一轮少了的东西，随后从存档里一定拉得到。拉存档成功之前，镜像删掉、改掉的旧文件留在 dropped/ 里。"""
        config = self.config
        listing = connection.run(f"ls {shlex.quote(config.remote_out)}/checkpoints 2>/dev/null || true")
        remote = checkpoints(listing.split())
        local = newest_checkpoint(config.mirror / "checkpoints")
        exists = connection.run(f"test -d {shlex.quote(config.remote_out)} && echo yes || echo no").strip() == "yes"
        if exists:
            local_sequence = checkpoints([local])[0][0] if local else None
            if local_sequence is not None and (not remote or remote[-1][0] < local_sequence):
                raise ControlError(f"运行时上的训练目录比服务器上的旧（运行时最新 {remote[-1][2] if remote else '没有'}，服务器上 {local}），没拉")
            excludes = [f"--exclude={pattern}" for pattern in MIRROR_EXCLUDES]
            connection.rsync(
                "--delete", "--backup", f"--backup-dir={config.dropped}", *PULL_OPTIONS, *excludes,
                connection.remote(f"{config.remote_out}/"), f"{config.mirror}/",
            )  # fmt: skip
        self._pull_archive(connection)
        if config.dropped.exists():
            shutil.rmtree(config.dropped)
        directory.mkdir(parents=True, exist_ok=True)
        # 只拉训练命令的日志（train-*.log），和控制端自己在这个目录里写的日志（packages.log、setup.log、ssh.log）不会重名：
        # 运行时上的文件别人也动得了，不能盖掉服务器自己的。更新之前的单流控制端起的训练，日志在运行时根目录下。
        sources = [config.remote_logs] + ([config.remote_root] if config.legacy else [])
        for source in sources:
            try:
                connection.rsync(*PULL_OPTIONS, "--include=train-*.log", "--exclude=*", connection.remote(f"{source}/"), f"{directory}/", timeout=600)
            except RemoteError as error:
                log(f"训练日志没拉到：{error}")

    def _pull_archive(self, connection: Connection) -> None:
        config = self.config
        command = (
            f"d={shlex.quote(config.remote_archive)}; if [ -d \"$d\" ]; then "
            "find \"$d\" -type f ! -name '*.tmp' ! -name '.mtime-probe-*' -printf '%P\\0%s\\0%T@\\0'; fi"
        )
        fields = connection.run(command).split("\0")[:-1]
        if len(fields) % 3:
            raise RemoteError("存档目录的列表不完整")
        wanted: dict[str, str] = {}
        skipped: list[str] = []
        with self.transfers_lock:
            transfers = self._transfers()
            # 传到别的目标的（或者旧格式账本里的）不算已传：重新拉，传到当前目标。
            uploaded = self._uploaded_here(transfers)
            for index in range(0, len(fields), 3):
                relative, size, mtime = fields[index : index + 3]
                try:
                    signature = f"{int(size)} {int(Decimal(mtime) * 1_000_000_000)}"
                except (ValueError, ArithmeticError):
                    signature = None
                if signature is None or not safe_relative(relative):
                    skipped.append(relative)
                # 已经拉走的包名是服务器写给运行时上的归档的，不拉回来。
                elif relative != PULLED_PACKS and uploaded.get(relative) != signature and transfers["pulled"].get(relative) != signature:
                    wanted[relative] = signature
            # 正在拉的文件传 Drive 的线程先不碰：拉完之前，服务器上那一份可能还是旧的。
            self.pulling |= set(wanted)
        if skipped:
            log(f"存档目录里有 {len(skipped)} 个名字不对的文件，没拉：{skipped[:3]!r}")
        if not wanted:
            return
        files = config.run_directory / ".pull.txt"
        size = sum(int(signature.split()[0]) for signature in wanted.values())
        began = time.monotonic()
        try:
            files.write_text("".join(f"{relative}\0" for relative in sorted(wanted)), encoding="utf-8")
            try:
                connection.rsync(*PULL_OPTIONS, "--from0", f"--files-from={files}", connection.remote(f"{config.remote_archive}/"), f"{config.stage}/")
            finally:
                # 拉到一半失败时，已经落下来的照样记下：不然运行时没了，它们就一直躺在服务器上传不到 Drive。
                landed = {relative: signature for relative, signature in wanted.items() if self._landed(relative, signature)}
                with self.transfers_lock:
                    transfers = self._transfers()
                    transfers["pulled"].update(landed)
                    self._save_transfers(transfers)
        finally:
            with self.transfers_lock:
                self.pulling -= set(wanted)
            files.unlink(missing_ok=True)
        log(f"从存档目录拉了 {len(wanted)} 个文件，{_rate(size, time.monotonic() - began)}")
        with self.transfers_lock:
            waiting = [relative for relative in self._transfers()["pulled"] if (config.stage / relative).is_file()]
        self._check_backlog(sum((config.stage / relative).stat().st_size for relative in waiting))

    def _landed(self, relative: str, signature: str, base: Path | None = None) -> bool:
        """服务器上（base 下，默认存档的暂存）这个文件就是列表里那一版：大小和修改时刻（到纳秒，rsync 保留）都一样。"""
        size, mtime = (int(part) for part in signature.split())
        try:
            status = ((base or self.config.stage) / relative).lstat()
        except OSError:
            return False
        return stat.S_ISREG(status.st_mode) and status.st_size == size and status.st_mtime_ns == mtime

    def _unarchived(self, connection: Connection) -> list[str]:
        """运行时训练目录里还在、却没有对得上的包已经拉到服务器上（或传到 Drive）的那几种目录。对得上：训练目录的
        archive.json 里记的这个目录的文件数、字节数和现在一样，记的包在拉来或传过的文件里。"""
        config = self.config
        fields = connection.script(UNARCHIVED_SCRIPT, config.remote_out, timeout=600).split("\0")[:-1]
        if len(fields) % 2:
            raise RemoteError("训练目录里那几种目录的列表不完整")
        try:
            packed = json.loads((config.mirror / "archive.json").read_text(encoding="utf-8")).get("packed", {})
        except (OSError, ValueError):
            packed = {}
        with self.transfers_lock:
            transfers = self._transfers()
        have = transfers["pulled"].keys() | self._uploaded_here(transfers).keys()
        left = []
        for index in range(0, len(fields), 2):
            relative, counts = fields[index], fields[index + 1].split()
            if not safe_relative(relative):
                log(f"训练目录里有个名字不对的目录，没管：{relative!r}")
                continue
            entry = packed.get(relative) or {}
            if counts != ["0", "0"] and ([str(entry.get("files")), str(entry.get("bytes"))] != counts or entry.get("tar") not in have):
                left.append(relative)
        return left

    def _pull_unarchived(self, connection: Connection, left: list[str]) -> None:
        """把训练目录里没归档的那几种目录原样拉到服务器上的 unarchived/ 下。"""
        config = self.config
        target = config.run_directory / "unarchived"
        target.mkdir(parents=True, exist_ok=True)
        files = config.run_directory / ".unarchived.txt"
        files.write_text("".join(f"{relative}\0" for relative in left), encoding="utf-8")
        try:
            connection.rsync(*PULL_OPTIONS, "-r", "--from0", f"--files-from={files}", connection.remote(f"{config.remote_out}/"), f"{target}/", timeout=6 * 3600)
        finally:
            files.unlink(missing_ok=True)
        log(f"没归档的 {len(left)} 个目录拉到了 {target}")

    def upload(self) -> bool:
        """拉到服务器还没传的文件传到 Drive 并核对；传完删掉服务器上的，只留宿主构建的包。Drive 上的续训检查点也只留
        训练目录里还有的那几份。没有剩下要传的返回 True。"""
        config = self.config
        with self.upload_lock:
            if not self._drive_owned():
                return False
            with self.transfers_lock:
                transfers = self._transfers()
                pending = {
                    relative: signature
                    for relative, signature in transfers["pulled"].items()
                    if relative not in self.pulling and (config.stage / relative).is_file()
                }
            if pending:
                size = sum((config.stage / relative).stat().st_size for relative in pending)
                self._check_backlog(size)
                began = time.monotonic()
                self._mark_owned()
                self._bind_ledger()
                try:
                    self.drive.upload(config.stage, sorted(pending))
                except (RemoteError, OSError) as error:
                    self._report_drive_error(error)
                    return False
                with self.transfers_lock:
                    transfers = self._transfers()
                    for relative, signature in pending.items():
                        # 传的时候又拉来了新的一版：这一份留着，下一轮再传。
                        if relative in self.pulling or transfers["pulled"].get(relative) != signature:
                            continue
                        transfers["uploaded"][relative] = transfers["pulled"].pop(relative)
                        if relative.split("/", 1)[0] != HOST_BUILDS:
                            (config.stage / relative).unlink()
                    self._save_transfers(transfers)
                log(f"传到 Drive {len(pending)} 个文件，{_rate(size, time.monotonic() - began)}")
            self.upload_failed = False
            self._roll_drive_checkpoints()
            with self.transfers_lock:
                left = [relative for relative in self._transfers()["pulled"] if (config.stage / relative).is_file()]
            self._check_backlog(sum((config.stage / relative).stat().st_size for relative in left))
            return not left

    def _check_backlog(self, size: int) -> None:
        """服务器上积着没传的超过 backlog_alert_gb 时通知一次，降到一半以下再重新计。"""
        limit = self.config.backlog_alert_gb * 2**30
        if size > limit and not self.backlog_alerted:
            self.backlog_alerted = True
            self.notifier.alert(f"Drive 跟不上：服务器上积着 {size / 2**30:.1f} GiB 没传")
        elif size < limit / 2:
            self.backlog_alerted = False

    def _roll_drive_checkpoints(self) -> None:
        """Drive 上的续训检查点只留训练目录里还有的那几份：比它们都旧、上传账本记着传到了当前目标的删掉。账本没绑定
        当前目标时一份都不删。"""
        floor = self._resume_floor()
        if floor is None:
            return
        with self.transfers_lock:
            uploaded = self._uploaded_here(self._transfers())
        try:
            listed = self.drive.names("checkpoints")
        except RemoteError as error:
            log(str(error))
            return
        for _, _, name in checkpoints(listed):
            relative = f"checkpoints/{name}"
            if relative in uploaded and rolled_away(relative, floor):
                try:
                    self.drive.delete(relative)
                except RemoteError as error:
                    log(str(error))


def status(config: Config) -> dict:
    """控制端的读数：策略、当前会话（名字、开了多少小时）、在跑的任务（会话在、队列没停住、控制端没停下等作者时才有）、
    当前任务（含出错停着的那件）、排着的任务、空闲了多少分钟、队列停住和停下等作者的原因，以及当前任务那条流的读数（最新
    检查点、没传的文件数、确认传到当前目标的文件数）。uploaded 只数确认传到当前目标的；上传账本记的是别的目标、或者是
    还没采纳的旧格式时，它记的已传数另报在 uploaded_unconfirmed 里（drive 是账本记的目标，旧格式是 None）。排着的任务里
    一时读不了的那件列它的记号。"""
    controller = Controller(config)
    state = controller.state.data
    session = state.get("session")
    now = time.time()
    report = {
        "state": state,
        "policy": config.policy,
        "stop_requested": controller.stop_requested(),
        "session": {"name": session["name"], "hours": round((now - session["started_at"]) / 3600, 2)} if session else None,
        "idle_minutes": round((now - state["idle_since"]) / 60, 1) if state.get("idle_since") else None,
        "held": state.get("held"),
        "halted": state.get("halted"),
    }
    active = session is not None and not state.get("held") and not state.get("halted")
    current = state.get("current")
    worker = None
    if config.legacy:
        worker = controller
        report["current"] = config.stream if not state.get("completed") else None
        report["running"] = config.stream if active else None
        report["queued"] = []
    else:
        with controller.queue.locked():
            entries = controller.queue.entries()
        on = current is not None and current["id"] in entries
        report["current"] = current["name"] if on else None
        report["running"] = current["name"] if on and active else None
        report["queued"] = [task.get("name") if task else identifier for identifier, task in entries.items() if not on or identifier != current["id"]]
        if on:
            try:
                worker = Controller(config.for_task(current["task"]), parent=controller, task=current)
            except (ControlError, KeyError, TypeError):
                worker = None
    if worker is not None:
        transfers = worker._transfers()
        here = worker._uploaded_here(transfers)
        report.update({
            "stream": worker.config.stream,
            "newest_checkpoint": newest_checkpoint(worker.config.mirror / "checkpoints"),
            "pending_uploads": len(transfers["pulled"]),
            "uploaded": len(here),
        })  # fmt: skip
        if len(here) != len(transfers["uploaded"]):
            report["uploaded_unconfirmed"] = {"drive": transfers.get("drive"), "files": len(transfers["uploaded"])}
    return report


def submit(config: Config, path: Path) -> tuple[str, int]:
    """把一份任务描述投进控制端的队列：先照单流配置的规则校验，不合格抛 ControlError、不进队列；任务名在这个控制端里
    唯一（排着的、正在做的和做过的都算）。控制端运行中、停着时都能投，它每一轮看一次队列。返回任务名和前面还有几件。"""
    task = load_task(path, config)
    queue = Queue(config.control_directory)
    with queue.locked():
        state = session_state(config).data
        taken = {entry.get("name") for entry in queue.entries().values() if entry} | {record.get("name") for record in state["tasks"]}
        if state.get("current"):
            taken.add(state["current"]["name"])
        if task["name"] in taken:
            raise ControlError(f"任务名 {task['name']} 在这个控制端里已经用过了：换一个名字")
        queue.add(task)
        return task["name"], len(queue.entries()) - 1


def cancel(config: Config, name: str) -> None:
    """撤掉队列里还没开始的一件。当前那件只在它的训练确认不在了的时候撤得掉：hold 时它出错、训练确认退出了而停住了队列，
    或者控制端停下等作者、会话也已经停掉了。会话还记着（授权出错停下、停会话没确认、收场还没结算）时不撤：训练可能还在
    跑，收场也还要结算给它；要停它用 stop。撤掉排着的一件在这里播报；撤掉的当前那件由控制端结算时播报（见
    _settle_cancelled）。"""
    queue = Queue(config.control_directory)
    with queue.locked():
        state = session_state(config).data
        entries = queue.entries()
        current = state.get("current")
        found = [identifier for identifier, task in entries.items() if task and task.get("name") == name]
        if current and current.get("name") == name and current["id"] in entries:
            found = [current["id"]]
        if not found:
            raise ControlError(f"队列里没有 {name}（做完了的、撤掉了的不在队列里）")
        if current and current["id"] == found[0]:
            held = state.get("held")
            stopped = state.get("halted") and state.get("session") is None
            if not ((held and held.get("exited")) or stopped):
                raise ControlError(
                    f"{name} 是当前任务，它的训练可能还在跑、或者会话的收场还要结算给它，不撤：要停它用 stop，等控制端停会话、停下等作者之后再 cancel"
                )
            queue.remove(found[0])
            return
        task = entries[found[0]]
        queue.remove(found[0])
    if config.info_push_url_file:
        announce(config, f"{_task_head(task, 'cancelled', config.home)}，{_balance_text(Colab(config.colab).balance())}；作者撤掉了")


def resume(config: Config) -> str:
    """清掉停下等作者和队列停住的标记，连同停下的要求。控制端正在运行（hold 时队列停住了，进程不退出）就留个标记，它下一轮
    看到就接着排；没在运行就直接改状态，重启服务后接着管。"""
    directory = config.control_directory
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "stop-requested").unlink(missing_ok=True)
    with open(directory / "control.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            (directory / "resume-requested").touch()
            return "控制端正在运行：它下一轮看到就接着排"
        state = session_state(config)
        state.data["halted"] = None
        state.data["held"] = None
        state.save()
    return "已清掉停下等作者的标记，重启服务后接着管"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从服务器管 Colab 上的训练：一个控制端管一个按顺序做的任务队列")
    parser.add_argument(
        "command",
        choices=("run", "status", "stop", "resume", "submit", "cancel"),
        help=(
            "run 管队列直到做完（release）或者一直管着（hold），要作者处理时停下；status 看状态；stop 按正常停下的方式停当前"
            "任务、拉完、停会话，然后停下等作者；resume 清掉停下等作者和队列停住的标记；submit 投一件任务；cancel 撤一件还没开始的"
        ),
    )  # fmt: skip
    parser.add_argument("target", nargs="?", help="submit 的任务描述文件；cancel 的任务名")
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        config = Config.load(arguments.config)
    except (ControlError, OSError, ValueError, TypeError) as error:
        print(f"配置读不了：{error}", file=sys.stderr)
        return 1
    command = arguments.command
    if command in ("submit", "cancel"):
        if config.legacy:
            print("单流配置没有队列：submit、cancel 要用控制端配置（写了 name 的那种）", file=sys.stderr)
            return 1
        if not arguments.target:
            print(f"{command} 要给{'任务描述文件' if command == 'submit' else '任务名'}", file=sys.stderr)
            return 1
    elif arguments.target is not None:
        print(f"{command} 不带 {arguments.target}", file=sys.stderr)
        return 1
    if command == "run":
        if shutil.which(config.colab) is None or shutil.which(config.rclone) is None:
            print(f"找不到 {config.colab} 或 {config.rclone}", file=sys.stderr)
            return 1
        return Controller(config).run()
    if command == "status":
        print(json.dumps(status(config), ensure_ascii=False, indent=2))
        return 0
    if command == "submit":
        try:
            name, ahead = submit(config, Path(arguments.target))
        except (ControlError, OSError, ValueError, TypeError) as error:
            print(f"没投进队列：{error}", file=sys.stderr)
            return 1
        print(f"已投进队列：{name}，前面还有 {ahead} 件")
        return 0
    if command == "cancel":
        try:
            cancel(config, arguments.target)
        except ControlError as error:
            print(f"没撤：{error}", file=sys.stderr)
            return 1
        print(f"已撤掉 {arguments.target}")
        return 0
    if command == "stop":
        config.control_directory.mkdir(parents=True, exist_ok=True)
        (config.control_directory / "stop-requested").touch()
        print("已要求停下：控制端会按正常停下的方式停当前任务、拉完、停会话，然后停下等作者；排着的任务留在队列里")
        return 0
    print(resume(config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
