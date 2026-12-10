#!/usr/bin/env python3
"""从一台常开的服务器管 Colab 上的一遍训练。

抢运行时，传宿主包和游戏包，按 commit 取代码，起训练或从检查点接着训；训练中定时把训练目录和训练程序自己归档出的
存档拉到服务器，存档再用 rclone 传到 Google Drive；会话开到配置的时长时按正常停下的方式换一台。Colab 上不放任何凭据：
Colab 的令牌、Drive 的授权和通知地址都只在服务器上。只用标准库。做法和配置见 docs/colab-runs.md。

    python3 tools/colab_control.py run --config <配置文件>
    python3 tools/colab_control.py status|stop|resume --config <配置文件>
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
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
STREAM_FORBIDDEN = set('/\\:*?"<>|\n')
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

# 运行时上：按 commit 从公开仓库取代码（训练段记录里的 commit 才是真的），解开宿主包和游戏包，装 uv 和依赖，
# 核对 torch 能用显卡、宿主能载入游戏。
SETUP_SCRIPT = r"""
set -euo pipefail
root=$1 repository=$2 commit=$3 host_package=$4 game_package=$5
cd "$root"
rm -rf src host game
git init -q src
git -C src fetch -q --depth 1 "$repository" "$commit"
git -C src checkout -q --detach FETCH_HEAD
test "$(git -C src rev-parse HEAD)" = "$commit"
mkdir -p host game
tar -xzf "$host_package" -C host
tar -xf "$game_package" -C game
rm -f "$host_package" "$game_package"
chmod +x host/neowmind-host
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
export PATH=$HOME/.local/bin:$PATH
cd src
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
NEOWMIND_GAME_DIR="$root/game" "$root/host/neowmind-host" list-interventions | tail -2
echo SETUP_OK
"""

# 运行时上：后台起训练命令，脱离这条 SSH；记下外层脚本和训练程序的进程号，训练程序退出时把退出码写进 train.exit。存档
# 目录是暂存区（NEOWMIND_ARCHIVE_STAGING=1）：包由服务器拉走，换会话后新运行时上没有，归档不核对它们都在。
LAUNCH_SCRIPT = r"""
set -euo pipefail
root=$1 log=$2
shift 2
rm -f "$root/train.exit" "$root/train.pid" "$root/train.runner"
cat > "$root/run-train.sh" <<'EOF'
echo $$ > "$NWM_ROOT/train.runner"
cd "$NWM_ROOT/src"
.venv/bin/python -m neowmind.train "$@" > "$NWM_LOG" 2>&1 &
echo $! > "$NWM_ROOT/train.pid"
wait $!
echo $? > "$NWM_ROOT/train.exit.tmp"
mv "$NWM_ROOT/train.exit.tmp" "$NWM_ROOT/train.exit"
EOF
NWM_ROOT=$root NWM_LOG=$log NEOWMIND_GAME_DIR=$root/game NEOWMIND_ARCHIVE_DIR=$root/archive NEOWMIND_ARCHIVE_STAGING=1 \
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

# 运行时上：第一行是训练命令的状态：exit <退出码>、running、vanished（进程没了也没留下退出码）、absent（没起过）。训练
# 程序刚退出、外层脚本还没写下退出码的那一刻也算 running。第二行是已经写下记录的最新训练段（没有就空着）。
POLL_SCRIPT = r"""
root=$1 out=$2
alive() { [ -s "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }
if [ -f "$root/train.exit" ]; then echo "exit $(cat "$root/train.exit")"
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

# 运行时上：补做训练程序收场时没做成的归档。运行时上的存档目录是暂存区（包由服务器拉走），和起训练时一样标明，归档不核对
# 归档索引列着的包都在那里。
ARCHIVE_SCRIPT = r"""
set -euo pipefail
root=$1 out=$2
cd "$root/src"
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


def check_stream_name(stream: str) -> str:
    if not stream or stream in (".", "..") or STREAM_FORBIDDEN & set(stream):
        raise ControlError(f"流名要能当一层目录的名字：{stream!r}")
    return stream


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


@dataclass(frozen=True)
class Config:
    """一遍训练在服务器上的配置。路径是相对配置文件所在目录的。"""

    stream: str
    commit: str
    train_arguments: tuple[str, ...]
    home: Path  # 服务器上控制端的目录：packages/、runs/<流名>/、ssh/
    drive: str  # rclone 的目标，例如 neowmind-drive:NeowMind；这一遍放在它下面的 runs/<流名>/
    identity: Path  # 给 colab ssh 的私钥
    push_url_file: Path | None = None  # 放 Uptime Kuma push 地址的文件；没有就不推
    fork_from: Path | None = None  # 分出的试跑的来源：服务器上另一条运行的一份检查点；控制端传到运行时上、给 --fork-from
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
        base = path.resolve().parent
        known = set(cls.__dataclass_fields__)
        unknown = set(raw) - known
        if unknown:
            raise ControlError(f"配置里有不认识的项：{', '.join(sorted(unknown))}")
        for name in ("home", "identity", "push_url_file", "fork_from"):
            if raw.get(name) is not None:
                raw[name] = base / Path(raw[name]).expanduser()
        raw["train_arguments"] = tuple(raw.get("train_arguments", ()))
        config = cls(**raw)
        check_stream_name(config.stream)
        if not COMMIT.fullmatch(config.commit):
            raise ControlError(f"commit 要写完整的 40 位 SHA：{config.commit}")
        given = {argument.split("=", 1)[0] for argument in config.train_arguments}
        if "--fork-from" in given:
            raise ControlError("--fork-from 由控制端给，train_arguments 里不能写：分出的来源写在配置的 fork_from 里")
        reserved = {"--host", "--out", "--stream"} & given
        if reserved:
            raise ControlError(f"{', '.join(sorted(reserved))} 由控制端给，train_arguments 里不能写")
        if config.target_steps <= 0:
            raise ControlError("--target-steps 要大于 0")
        # 仓库地址和程序包会原样送到运行时上，运行时别人也看得见：地址里不能带凭据，程序包只能是 packages/ 里的文件名。
        repository = urllib.parse.urlsplit(config.repository)
        if repository.scheme != "https" or repository.username is not None or repository.password is not None or repository.query:
            raise ControlError(f"repository 要写不带凭据的 https 地址：{repository.scheme}://{repository.hostname}{repository.path}")
        for name in (config.host_package, config.game_package):
            if not name or name in (".", "..") or "/" in name or "\\" in name:
                raise ControlError(f"程序包只能写 packages/ 里的文件名：{name!r}")
        # Drive 上的位置会写进运行时上的凭证：rclone 的连接串（:后端,参数:路径、remote,参数:路径）能带授权参数，只收配好的 remote。
        remote, separator, _ = config.drive.partition(":")
        if separator and (not remote or "," in remote):
            raise ControlError("drive 要写 rclone 配好的 remote（<remote>:<路径>），不能写带参数的连接串")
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


class State:
    """控制端的状态，整份替换着写：停下等作者、走完了、当前会话、各会话的记录、连续丢失的次数。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        if path.exists():
            self.data = json.loads(path.read_text(encoding="utf-8"))
        else:
            self.data = {"halted": None, "completed": None, "session": None, "sessions": [], "losses": {"count": 0, "checkpoint": None}}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_name(self.path.name + ".tmp")
        partial.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(partial, self.path)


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
        query = urllib.parse.urlencode({"status": status, "msg": message[:250], "ping": ""})
        try:
            # 状态页前面的 Cloudflare 拒绝 Python-urllib 的默认 User-Agent（403）。
            request = urllib.request.Request(f"{self.url}?{query}", headers={"User-Agent": "neowmind-colab-control/1"})
            with urllib.request.urlopen(request, timeout=15) as response:
                response.read()
        except OSError as error:
            log(f"推送通知失败：{error}")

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

    def open(self, within: float) -> bool:
        """起主连接，within 秒内连不上算失败。"""
        self.close()
        self.socket.parent.mkdir(parents=True, exist_ok=True)
        self.socket.unlink(missing_ok=True)
        proxy = shlex.join([self.config.colab, "ssh", "--proxy-mode", "-s", self.session, "-i", str(self.config.identity)])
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


class Controller:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.state = State(config.run_directory / "control.json")
        url = config.push_url_file.read_text(encoding="utf-8").strip() if config.push_url_file else None
        self.notifier = Notifier(url, config.heartbeat_seconds)
        self.colab = Colab(config.colab)
        self.drive = Drive(config.rclone, config.drive_run)
        self.stop_flag = config.run_directory / "stop-requested"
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

    # ---- 主循环 ----

    def run(self) -> int:
        """一台服务器上同一遍只许一个控制端：锁住这一遍的目录，锁不住就不起。"""
        self.config.run_directory.mkdir(parents=True, exist_ok=True)
        with open(self.config.run_directory / "control.lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log(f"另一个控制端正管着 {self.config.stream}，这个不起")
                return 1
            # 锁住之后再读状态：之前读到的可能是另一个控制端还在改的。
            self.state = State(self.state.path)
            return self._run_locked()

    def _run_locked(self) -> int:
        state = self.state.data
        if state["halted"]:
            message = f"停着等作者：{state['halted']['reason']}（处理完执行 resume）"
            log(message)
            self.notifier.halt(message)
            return 0
        if state.get("finishing"):
            # 上一次走完了、却停在最终索引的核对上：作者处理完 resume 之后只重新核对，不再起训练（训练程序会拒绝已到目标
            # 的启动）。
            self.config.stage.mkdir(parents=True, exist_ok=True)
            problem = self._finish_upload()
            if problem:
                return self._halt(problem, upload=False)
            if self._complete(state["finishing"]["detail"], state["finishing"]["target_steps"]):
                return 0
        if state["completed"]:
            finished = self._finished_target(state["completed"])
            if self.config.target_steps <= finished:
                log(f"这一遍已经走完：{state['completed']['detail']}")
                return 0
            log(f"目标从 {finished} 调高到 {self.config.target_steps}：清掉走完的标记，从镜像接着训，Drive 上的存档接着往后加")
            state["completed"] = None
            self.state.save()
        self.config.mirror.mkdir(parents=True, exist_ok=True)
        self.config.stage.mkdir(parents=True, exist_ok=True)
        # 要抢卡时先查 Drive：那里是别的一遍时一台都不抢。有会话要认回时先认回，Drive 卡着也不耽误重连，交给传 Drive 的线程去查。
        if state["session"] is None:
            self._drive_owned()
            if self.drive_conflict:
                return self._halt(self.drive_conflict, upload=False)
        self.notifier.start()
        uploader = threading.Thread(target=self._upload_in_background, daemon=True)
        uploader.start()
        try:
            return self._loop()
        except Exception as error:
            self.notifier.alert(f"控制端出错：{type(error).__name__}: {error}")
            raise
        finally:
            self.uploader_stopped.set()
            self.upload_now.set()
            uploader.join()

    def _finished_target(self, record: dict) -> int:
        """走完时（完成记录）或者收场时（会话的 ending）的目标。旧格式不记目标：按镜像里检查点已经走到的步数算；一份
        检查点都没有（信号检查、预查走完了，不写检查点）时当作目标没变。"""
        if record.get("target_steps") is not None:
            return record["target_steps"]
        return reached_steps(self.config.mirror) or self.config.target_steps

    def _complete(self, detail: str, target: int) -> bool:
        """最终索引核对过了：记下走完（连同走完时的目标）。配置里的目标比 target 大时不记走完，返回 False，接着训。"""
        state = self.state.data
        state["finishing"] = None
        if self.config.target_steps > target:
            log(f"走完的是目标 {target}，配置里的目标已经调高到 {self.config.target_steps}：从镜像接着训")
            state["completed"] = None
            self.state.save()
            return False
        state["completed"] = {"at": time.time(), "detail": detail, "target_steps": target}
        self.state.save()
        self.notifier.halt(f"这一遍走完了：{detail}")
        return True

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
        """抢或认回一个会话，管到它结束、确认停掉；这一遍到此为止时返回退出码，接着换一台时返回 None。"""
        self.upload_now.set()
        if self.drive_conflict:
            return self._halt(self.drive_conflict, upload=False)
        session = self.state.data["session"]
        adopted = session is not None
        if session is None:
            # 作者要求停下时有会话的先认回来，在会话里按正常停下的方式停训练、拉完再停会话；没有会话才直接停下。
            if self.stop_requested():
                return self._halt("作者要求停下")
            name = self.grab()
            if name is None:
                return self._halt("作者要求停下")
            session = {"name": name, "started_at": time.time(), "phase": "preparing", "balance_start": self.colab.balance()}
            self.state.data["session"] = session
            self.state.data["grabbing"] = None
            self.state.save()
        if session.get("ending") is None:
            outcome, detail = self.drive_session(session, adopted)
            # 收场时的目标跟着 ending 记下：停会话没确认、作者之后改了目标再恢复，走完的仍是那时的目标。
            session["ending"] = {"outcome": outcome, "detail": detail, "target_steps": self.config.target_steps}
            self.state.save()
        ending = session["ending"]
        outcome, detail = ending["outcome"], ending["detail"]
        if not self._release(session["name"]):
            return self._halt(f"会话 {session['name']} 没停掉，还在计费：去 Colab 停掉它再 resume")
        self._record_end(session, outcome, detail)
        if outcome == "complete":
            # 先记下"走完了、等最终索引核对"：核对停下之后作者 resume，只重新核对（见 _run_locked）。
            target = self._finished_target(ending)
            self.state.data["finishing"] = {"detail": detail, "target_steps": target}
            self.state.save()
            problem = self._finish_upload()
            if problem:
                return self._halt(problem, upload=False)
            return 0 if self._complete(detail, target) else None
        if outcome == "halt":
            return self._halt(detail)
        if outcome == "lost":
            newest = newest_checkpoint(self.config.mirror / "checkpoints")
            losses = self.state.data["losses"]
            losses["count"] = losses["count"] + 1 if losses["checkpoint"] == newest else 1
            losses["checkpoint"] = newest
            self.state.save()
            if losses["count"] >= LOSS_LIMIT:
                return self._halt(f"连续丢了 {losses['count']} 个会话，拉到的最新检查点一直是 {newest}：{detail}")
            self.notifier.alert(f"会话 {session['name']} 丢了，换一台从 {newest or '零'} 接着训：{detail}")
        else:
            self.state.data["losses"] = {"count": 0, "checkpoint": None}
            self.state.save()
        return None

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
        if upload:
            self.upload()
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
        self._check_fork_source()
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
        （算丢会把还在跑的那台停掉），一直列不出时通知一次，接着试；列会话恢复后重新给满 reconnect_seconds。授权出错抛
        AuthError。"""
        began = time.monotonic()
        deadline: float | None = None
        alerted = False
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
                if connection.open(min(60.0, max(1.0, deadline - time.monotonic()))):
                    return True
                if time.monotonic() >= deadline:
                    return False
            time.sleep(5)

    def drive_session(self, session: dict, adopted: bool) -> tuple[str, str]:
        """管一个会话直到它结束：complete、continue（换一台接着训）、lost、halt；连同说明。"""
        config = self.config
        directory = config.run_directory / "sessions" / session["name"]
        connection = Connection(config, session["name"], directory / "ssh.log")
        if not self._connect(connection):
            return "lost", "连不上运行时，或者会话已经没了"
        try:
            return self._drive(connection, session, adopted, directory)
        except AuthError:
            # 授权出错：不停会话，会话记在状态里，resume 之后认回来。
            raise
        except ControlError as error:
            return "halt", str(error)
        finally:
            connection.close()

    def _drive(self, connection: Connection, session: dict, adopted: bool, directory: Path) -> tuple[str, str]:
        config = self.config
        try:
            status = self._poll(connection)[0] if adopted else "absent"
            if adopted:
                log(f"认回会话 {session['name']}：训练 {status}")
            if status == "absent":
                self.prepare(connection, session, directory)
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
                status, newest_segment = self._poll(connection)
                if status.startswith("exit "):
                    code = int(status.split()[1])
                    self.pull(connection, directory)
                    left = self._unarchived(connection)
                    if left:
                        log(f"训练程序没把 {'、'.join(left[:3])} 归档进存档，补做一次")
                        try:
                            connection.script(ARCHIVE_SCRIPT, config.remote_root, config.remote_out, timeout=3 * 3600)
                        except RemoteError as error:
                            log(f"补做归档没成：{error}")
                        self.pull(connection, directory)
                        left = self._unarchived(connection)
                    outcome, detail = judge_exit(code, newest_record(config.mirror), requested, reached_steps(config.mirror), config.target_steps)
                    if left:
                        # 这些只在运行时上：原样拉到服务器上再停会话。拉不成抛 RemoteError，下一轮连同上面再来一遍。
                        self._pull_unarchived(connection, left)
                        more = f" 等 {len(left)} 个目录" if len(left) > 3 else ""
                        return "halt", f"{detail}；没归档的 {'、'.join(left[:3])}{more}（训练程序收场时和补做时都没归档成）原样拉到了服务器上的 unarchived/ 下，要补进存档"
                    if outcome == "continue" and requested is None:
                        self.notifier.alert(detail)
                    if requested == "author" and outcome == "continue":
                        return "halt", "作者要求停下：训练已按正常停下的方式停了，都拉回来了"
                    if requested == "conflict" and outcome == "continue":
                        return "halt", f"{self.drive_conflict}（训练已按正常停下的方式停了，都拉回来了）"
                    return outcome, detail
                if status != "running":
                    self.pull(connection, directory)
                    return "halt", f"训练程序不见了（{status}），没有退出码；看 {directory.name} 的训练日志"
                age = time.time() - session["started_at"]
                if requested is None and self.stop_requested():
                    requested = "author"
                elif requested is None and self.drive_conflict:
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
                    self.pull(connection, directory)
                    return "lost", f"训练程序 {config.stop_timeout_minutes:g} 分钟内没停下，回到拉到的最后一份检查点"
                # 新的训练段一写下记录就拉一次：会话在第一次定时拉取之前没了，下一台也能把这一段记成意外中断。
                fresh = SEGMENT_NAME.fullmatch(newest_segment) and not (config.mirror / newest_segment / "segment.json").exists()
                if fresh or time.monotonic() - last_sync >= config.sync_minutes * 60:
                    self.pull(connection, directory)
                    self.upload_now.set()
                    last_sync = time.monotonic()
                    newest = newest_checkpoint(config.mirror / "checkpoints")
                    self.notifier.status = f"训练中：{session['name']}，开了 {age / 3600:.1f} 小时，最新检查点 {newest}"
                failures = 0
            except RemoteError as error:
                failures += 1
                log(f"运行时上的操作失败（连续第 {failures} 次），下一轮再试：{error}")
                if failures == 3:
                    self.notifier.alert(f"会话 {session['name']} 上的操作连续失败 3 次：{error}")

    def _poll(self, connection: Connection) -> tuple[str, str]:
        """训练命令的状态，和运行时上已经写下记录的最新训练段的目录名（没有是空串）。"""
        lines = connection.script(POLL_SCRIPT, self.config.remote_root, self.config.remote_out, timeout=60).splitlines()
        return (lines[0].strip() if lines else ""), (lines[1].strip() if len(lines) > 1 else "")

    # ---- 准备运行时 ----

    def prepare(self, connection: Connection, session: dict, directory: Path) -> None:
        """装工具、记环境、传程序包、取代码装依赖、放回训练目录（和分出的来源）、起训练。"""
        config = self.config
        directory.mkdir(parents=True, exist_ok=True)
        self.notifier.status = f"准备运行时：{session['name']}"
        connection.script(TOOLS_SCRIPT, config.remote_root)
        environment = _key_values(connection.script(ENVIRONMENT_SCRIPT, timeout=120))
        self.upload_packages(connection)
        environment.update(self.setup_runtime(connection, directory))
        self.record_environment(session, environment)
        self.restore(connection)
        self.write_receipt(connection, session)
        self.launch(connection, session)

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

    def upload_packages(self, connection: Connection) -> None:
        for name in (self.config.host_package, self.config.game_package):
            local = self.config.home / "packages" / name
            remote = f"{self.config.remote_root}/{name}"
            connection.rsync("--partial", str(local), connection.remote(remote), timeout=3 * 3600)
            found = connection.run(f"sha256sum {shlex.quote(remote)}", timeout=600).split()[0]
            if found != _digest(local):
                raise RemoteError(f"{name} 传到运行时上的 SHA-256 和服务器上的不一样")

    def setup_runtime(self, connection: Connection, directory: Path) -> dict[str, str]:
        config = self.config
        try:
            output = connection.script(SETUP_SCRIPT, config.remote_root, config.repository, config.commit, config.host_package, config.game_package, timeout=1800)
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

    def restore(self, connection: Connection) -> None:
        """把服务器上的训练目录镜像放回运行时，同一条训练命令就从最新的一份检查点接着训。放回之前先逐组核对评测结果（见
        _drop_groups_without_records）。上一台在拉存档之前没了时，镜像那次删掉、改掉的旧文件先放回去，再放镜像（同名的
        以镜像为准）：留存会把它们重新归档。宿主构建的包放回运行时的存档目录：训练目录里一直留着宿主构建，包在存档里时
        归档不会重打一份。上传账本里拉到过的包名都写进存档目录的 PULLED_PACKS：镜像可能是那些包打出来之前拉的，归档
        另起包名，不会以同名的包顶掉服务器上和 Drive 上的那一份。分出的试跑还没有自己的检查点时，把来源检查点传上去（见
        _fork_source）。"""
        config = self.config
        self._drop_groups_without_records()
        connection.run(f"mkdir -p {shlex.quote(config.remote_out)} {shlex.quote(config.remote_archive)}")
        with self.transfers_lock:
            transfers = self._transfers()
        packs = sorted({relative for table in ("pulled", "uploaded") for relative in transfers[table] if relative.endswith(".tar.zst")})
        target, partial = shlex.quote(f"{config.remote_archive}/{PULLED_PACKS}"), shlex.quote(f"{config.remote_archive}/{PULLED_PACKS}.tmp")
        connection.run(f"cat > {partial} && mv {partial} {target}", input=json.dumps(packs, ensure_ascii=False))
        if config.dropped.is_dir() and any(config.dropped.iterdir()):
            connection.rsync(f"{config.dropped}/", connection.remote(f"{config.remote_out}/"))
        if any(config.mirror.iterdir()):
            connection.rsync(f"{config.mirror}/", connection.remote(f"{config.remote_out}/"))
        builds = config.stage / HOST_BUILDS
        if builds.is_dir():
            connection.rsync(f"{builds}", connection.remote(f"{config.remote_archive}/"))
        fork = self._fork_source()
        if fork is not None:
            self.upload_fork_source(connection, *fork)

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
        config = self.config
        count = sum(1 for entry in self.state.data["sessions"]) + 1
        own = newest_checkpoint(config.mirror / "checkpoints")
        fork = self._fork_source()
        source = fork[1] if fork else None
        arguments = [
            "--host", f"{config.remote_root}/host/neowmind-host",
            "--out", config.remote_out,
            "--stream", config.stream,
            *config.train_arguments,
            *(("--fork-from", source) if source else ()),
        ]  # fmt: skip
        log_path = f"{config.remote_root}/train-{count:03d}.log"
        pid = connection.script(LAUNCH_SCRIPT, config.remote_root, log_path, *arguments).strip()
        if not pid:
            raise RemoteError("训练命令没起来")
        session["phase"] = "training"
        self.state.save()
        self.notifier.status = f"训练中：{session['name']}"
        log(f"在 {session['name']} 上起了训练（进程 {pid}），从 {own or source or '零'} 起")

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
        try:
            connection.rsync(*PULL_OPTIONS, connection.remote(f"{config.remote_root}/train-*.log"), f"{directory}/", timeout=600)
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
    """uploaded 只数确认传到当前目标的；上传账本记的是别的目标、或者是还没采纳的旧格式时，它记的已传数另报在
    uploaded_unconfirmed 里（drive 是账本记的目标，旧格式是 None）。"""
    controller = Controller(config)
    transfers = controller._transfers()
    here = controller._uploaded_here(transfers)
    report = {
        "state": controller.state.data,
        "stop_requested": controller.stop_requested(),
        "newest_checkpoint": newest_checkpoint(config.mirror / "checkpoints"),
        "pending_uploads": len(transfers["pulled"]),
        "uploaded": len(here),
    }
    if len(here) != len(transfers["uploaded"]):
        report["uploaded_unconfirmed"] = {"drive": transfers.get("drive"), "files": len(transfers["uploaded"])}
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从服务器管 Colab 上的一遍训练")
    parser.add_argument("command", choices=("run", "status", "stop", "resume"), help="run 管这一遍直到走完或要作者处理；status 看状态；stop 让它按正常停下的方式停训练、拉完、停会话，然后停下等作者；resume 清掉停下等作者的标记")
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        config = Config.load(arguments.config)
    except (ControlError, OSError, ValueError, TypeError) as error:
        print(f"配置读不了：{error}", file=sys.stderr)
        return 1
    if arguments.command == "run":
        if shutil.which(config.colab) is None or shutil.which(config.rclone) is None:
            print(f"找不到 {config.colab} 或 {config.rclone}", file=sys.stderr)
            return 1
        return Controller(config).run()
    if arguments.command == "status":
        print(json.dumps(status(config), ensure_ascii=False, indent=2))
        return 0
    controller = Controller(config)
    if arguments.command == "stop":
        controller.stop_flag.parent.mkdir(parents=True, exist_ok=True)
        controller.stop_flag.touch()
        print("已要求停下：控制端会按正常停下的方式停训练、拉完、停会话，然后停下等作者")
        return 0
    controller.stop_flag.unlink(missing_ok=True)
    controller.state.data["halted"] = None
    controller.state.save()
    print("已清掉停下等作者的标记，重启服务后接着管")
    return 0


if __name__ == "__main__":
    sys.exit(main())
