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
import hashlib
import json
import os
import random
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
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
MIRROR_EXCLUDES = ("records/", "states/", "decisions/", "*.tmp", "*.partial")
HOST_BUILDS = "host-builds"
# 连续丢掉这么多个会话、拉到的最新检查点一直没往前走时停下等作者。
LOSS_LIMIT = 3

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

# 运行时上：后台起训练命令，脱离这条 SSH；记下外层脚本和训练程序的进程号，训练程序退出时把退出码写进 train.exit。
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
NWM_ROOT=$root NWM_LOG=$log NEOWMIND_GAME_DIR=$root/game NEOWMIND_ARCHIVE_DIR=$root/archive \
  setsid nohup bash "$root/run-train.sh" "$@" </dev/null >/dev/null 2>&1 &
for _ in $(seq 300); do [ -s "$root/train.pid" ] && break; sleep 0.1; done
cat "$root/train.pid"
"""

# 运行时上：训练命令的状态：exit <退出码>、running、vanished（进程没了也没留下退出码）、absent（没起过）。训练程序刚
# 退出、外层脚本还没写下退出码的那一刻也算 running。
POLL_SCRIPT = r"""
root=$1
alive() { [ -s "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }
if [ -f "$root/train.exit" ]; then echo "exit $(cat "$root/train.exit")"
elif alive "$root/train.pid" || alive "$root/train.runner"; then echo running
elif [ -s "$root/train.pid" ]; then echo vanished
else echo absent
fi
"""


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


class ControlError(Exception):
    """接着做下去会丢数据或者白花钱，要停下等作者。"""


class RemoteError(Exception):
    """在运行时上执行的命令失败了，或者连接断了。"""


def check_stream_name(stream: str) -> str:
    if not stream or stream in (".", "..") or STREAM_FORBIDDEN & set(stream):
        raise ControlError(f"流名要能当一层目录的名字：{stream!r}")
    return stream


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


def newest_record(out: Path) -> dict | None:
    """训练命令最后收场的那一份记录：训练段的记录和评测模式每次启动的记录里，收场时刻最晚的那一份。"""
    paths = [path for path in out.glob("segment-*/segment.json") if SEGMENT_NAME.fullmatch(path.parent.name)]
    paths += out.glob("evaluations/*/session-*.json")
    newest = None
    for path in paths:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if newest is None or (record.get("ended_at") or 0) >= (newest.get("ended_at") or 0):
            newest = record
    return newest


def judge_exit(code: int, record: dict | None, requested: str | None) -> tuple[str, str]:
    """训练命令退出之后怎么办：complete 走完了，continue 换一台接着训，halt 停下等作者；连同说明。看的是最后收场的那份
    记录，不看有没有要它停：停下的信号和走到目标撞在一起时，走到了目标就是走完了。"""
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
    return "complete", f"{where} 以 {result} 收场，训练命令走完了"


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
        for name in ("home", "identity", "push_url_file"):
            if raw.get(name) is not None:
                raw[name] = base / Path(raw[name]).expanduser()
        raw["train_arguments"] = tuple(raw.get("train_arguments", ()))
        config = cls(**raw)
        check_stream_name(config.stream)
        if not COMMIT.fullmatch(config.commit):
            raise ControlError(f"commit 要写完整的 40 位 SHA：{config.commit}")
        reserved = {"--host", "--out", "--stream"} & {argument.split("=", 1)[0] for argument in config.train_arguments}
        if reserved:
            raise ControlError(f"{', '.join(sorted(reserved))} 由控制端给，train_arguments 里不能写")
        return config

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

    def __init__(self, binary: str) -> None:
        self.binary = binary

    def _run(self, *arguments: str, timeout: float = 120) -> subprocess.CompletedProcess:
        environment = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0"}
        return subprocess.run([self.binary, *arguments], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, env=environment)

    def new(self, name: str, gpu: str) -> tuple[str, str]:
        """抢一台：ok、auth（授权出错）、too_many（账号同时持有的运行时到上限了）、busy（没容量或超时）。"""
        try:
            done = self._run("new", "-s", name, "--gpu", gpu)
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

    def sessions(self) -> list[str]:
        try:
            done = self._run("sessions")
        except subprocess.TimeoutExpired:
            return []
        return SESSION_LINE.findall(done.stdout)

    def stop(self, name: str) -> None:
        try:
            self._run("stop", "-s", name)
        except subprocess.TimeoutExpired:
            log(f"停会话 {name} 超时")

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
        return [
            self.config.ssh,
            "-o", f"ControlPath={self.socket}",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR",
            "-i", str(self.config.identity),
        ]  # fmt: skip

    def rsh(self) -> str:
        """给 rsync -e 的：走主连接，不另开。"""
        return shlex.join([*self._base(), "-o", "ControlMaster=no", "-o", "BatchMode=yes"])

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
                [*self._base(), "-o", "ControlMaster=no", "-o", "BatchMode=yes", "-T", SSH_HOST, command],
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
        command = [self.config.rsync, "-a", "--timeout=300", "-e", self.rsh(), *arguments]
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


class Drive:
    """rclone 写 Google Drive（也可以是 rclone 认的任何目标）。"""

    def __init__(self, binary: str, target: str) -> None:
        self.binary = binary
        self.target = target

    def _run(self, *arguments: str, timeout: float = 12 * 3600) -> subprocess.CompletedProcess:
        command = [self.binary, *arguments[:1], *RCLONE_FLAGS, *arguments[1:]]
        return subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)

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

    def names(self, relative: str) -> list[str]:
        done = self._run("lsf", "--files-only", f"{self.target}/{relative}", timeout=600)
        return done.stdout.split() if done.returncode == 0 else []

    def delete(self, relative: str) -> None:
        done = self._run("deletefile", f"{self.target}/{relative}", timeout=600)
        if done.returncode != 0:
            raise RemoteError(f"rclone deletefile {relative} 失败：{done.stderr.strip()[-300:]}")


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
        self.transfers_path = config.run_directory / "transfers.json"
        self.upload_failed = False
        self.backlog_alerted = False
        # 拉取在管运行时的循环里，传 Drive 在后台线程里：Drive 慢下来不耽误查状态、按时换会话和发现断线。
        self.transfers_lock = threading.Lock()
        self.upload_lock = threading.Lock()
        self.pulling: set[str] = set()
        self.upload_now = threading.Event()
        self.uploader_stopped = threading.Event()

    # ---- 主循环 ----

    def run(self) -> int:
        state = self.state.data
        if state["halted"]:
            message = f"停着等作者：{state['halted']['reason']}（处理完执行 resume）"
            log(message)
            self.notifier.halt(message)
            return 0
        if state["completed"]:
            log(f"这一遍已经走完：{state['completed']['detail']}")
            return 0
        self.config.mirror.mkdir(parents=True, exist_ok=True)
        self.config.stage.mkdir(parents=True, exist_ok=True)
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
            self.upload_now.set()
            if self.stop_requested():
                return self._halt("作者要求停下")
            adopted = self.state.data["session"] is not None
            if not adopted:
                try:
                    name = self.grab()
                except ControlError as error:
                    return self._halt(str(error))
                if name is None:
                    return self._halt("作者要求停下")
                self.state.data["session"] = {"name": name, "started_at": time.time(), "phase": "preparing", "balance_start": self.colab.balance()}
                self.state.save()
            session = self.state.data["session"]
            outcome, detail = self.drive_session(session, adopted)
            self._close_session(session, outcome, detail)
            if outcome == "complete":
                while not self.upload():
                    time.sleep(self.config.sync_minutes * 60)
                self.state.data["completed"] = {"at": time.time(), "detail": detail}
                self.state.save()
                self.notifier.halt(f"这一遍走完了：{detail}")
                return 0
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

    def _halt(self, reason: str) -> int:
        self.upload()
        self.state.data["halted"] = {"at": time.time(), "reason": reason}
        self.state.save()
        self.notifier.halt(f"停下等作者：{reason}")
        return 0

    def _close_session(self, session: dict, outcome: str, detail: str) -> None:
        self.colab.stop(session["name"])
        if session["name"] in self.colab.sessions():
            self.notifier.alert(f"会话 {session['name']} 没停掉，还在计费：去 Colab 看一眼")
        entry = {**session, "ended_at": time.time(), "outcome": outcome, "detail": detail, "balance_end": self.colab.balance()}
        entry.pop("phase", None)
        self.state.data["sessions"].append(entry)
        self.state.data["session"] = None
        self.state.save()
        log(f"会话 {session['name']} 结束：{outcome}，{detail}")

    def stop_requested(self) -> bool:
        return self.stop_flag.exists()

    # ---- 抢卡 ----

    def grab(self) -> str | None:
        """单账号多路错开重试：服务器把一个分配请求留约 30 秒才回 503，各路起步错开，任何时刻都有请求在等。先抢到的留下，
        多抢到的当场停掉。授权出错抛 ControlError；作者要求停下时返回 None。"""
        config = self.config
        base = f"{config.session_prefix}-{secrets.token_hex(3)}"
        won = threading.Event()
        finished = threading.Event()
        single = threading.Event()
        failures: list[str] = []
        timeouts = threading.Event()
        auth: list[str] = []
        lock = threading.Lock()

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
        # 各路都返回了，按这次的前缀列一遍，只留一台。超时被杀掉的请求可能稍后才分配成功：等 40 秒再清一遍。
        ours = [name for name in self.colab.sessions() if name.startswith(f"{base}-")]
        keep = ours[0] if won.is_set() and ours and not auth else None
        for name in ours:
            if name != keep:
                self.colab.stop(name)
        if timeouts.is_set():
            time.sleep(40)
            for name in self.colab.sessions():
                if name.startswith(f"{base}-") and name != keep:
                    self.colab.stop(name)
        if auth:
            raise ControlError(f"Colab 授权出错，没再重试：{auth[0]}")
        if keep is None:
            return None
        log(f"抢到 {config.gpu}：{keep}，之前失败 {len(failures)} 次，多抢到的 {len(ours) - 1} 台已停")
        if alerted:
            self.notifier.alert(f"抢到了 {config.gpu}：{keep}")
        return keep

    # ---- 一个会话 ----

    def _connect(self, connection: Connection) -> bool:
        """连上运行时，reconnect_seconds 内一直连不上算失败。每次连之前先确认会话还在：colab CLI 列会话时会删掉本地
        记录里服务器上已经没有的会话，之后再按这个名字连，它会当成新会话另开一台。"""
        deadline = time.monotonic() + self.config.reconnect_seconds
        while True:
            if connection.session not in self.colab.sessions():
                return False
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
        except ControlError as error:
            return "halt", str(error)
        finally:
            connection.close()

    def _drive(self, connection: Connection, session: dict, adopted: bool, directory: Path) -> tuple[str, str]:
        config = self.config
        try:
            status = self._poll(connection) if adopted else "absent"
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
                status = self._poll(connection)
                if status.startswith("exit "):
                    code = int(status.split()[1])
                    self.pull(connection, directory)
                    outcome, detail = judge_exit(code, newest_record(config.mirror), requested)
                    if outcome == "continue" and requested is None:
                        self.notifier.alert(detail)
                    if requested == "author" and outcome == "continue":
                        return "halt", "作者要求停下：训练已按正常停下的方式停了，都拉回来了"
                    return outcome, detail
                if status != "running":
                    self.pull(connection, directory)
                    return "halt", f"训练程序不见了（{status}），没有退出码；看 {directory.name} 的训练日志"
                age = time.time() - session["started_at"]
                if requested is None and self.stop_requested():
                    requested = "author"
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
                if time.monotonic() - last_sync >= config.sync_minutes * 60:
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

    def _poll(self, connection: Connection) -> str:
        return connection.script(POLL_SCRIPT, self.config.remote_root, timeout=60).strip()

    # ---- 准备运行时 ----

    def prepare(self, connection: Connection, session: dict, directory: Path) -> None:
        """装工具、记环境、传程序包、取代码装依赖、放回训练目录、起训练。"""
        config = self.config
        directory.mkdir(parents=True, exist_ok=True)
        self.notifier.status = f"准备运行时：{session['name']}"
        connection.script(TOOLS_SCRIPT, config.remote_root)
        environment = _key_values(connection.script(ENVIRONMENT_SCRIPT, timeout=120))
        self.upload_packages(connection)
        environment.update(self.setup_runtime(connection, directory))
        self.record_environment(session, environment)
        self.restore(connection)
        self.launch(connection, session)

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
        """把服务器上的训练目录镜像放回运行时，同一条训练命令就从最新的一份检查点接着训。宿主构建的包放回运行时的存档
        目录：训练目录里一直留着宿主构建，包在存档里时归档不会重打一份。"""
        config = self.config
        connection.run(f"mkdir -p {shlex.quote(config.remote_out)} {shlex.quote(config.remote_archive)}")
        if any(config.mirror.iterdir()):
            connection.rsync(f"{config.mirror}/", connection.remote(f"{config.remote_out}/"))
        builds = config.stage / HOST_BUILDS
        if builds.is_dir():
            connection.rsync(f"{builds}", connection.remote(f"{config.remote_archive}/"))

    def launch(self, connection: Connection, session: dict) -> None:
        config = self.config
        count = sum(1 for entry in self.state.data["sessions"]) + 1
        arguments = [
            "--host", f"{config.remote_root}/host/neowmind-host",
            "--out", config.remote_out,
            "--stream", config.stream,
            *config.train_arguments,
        ]  # fmt: skip
        log_path = f"{config.remote_root}/train-{count:03d}.log"
        pid = connection.script(LAUNCH_SCRIPT, config.remote_root, log_path, *arguments).strip()
        if not pid:
            raise RemoteError("训练命令没起来")
        session["phase"] = "training"
        self.state.save()
        self.notifier.status = f"训练中：{session['name']}"
        log(f"在 {session['name']} 上起了训练（进程 {pid}），从 {newest_checkpoint(config.mirror / 'checkpoints') or '零'} 起")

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
        """先拉训练目录的镜像，再拉存档目录里新的和改过的文件：训练程序清训练目录之前已经把那些东西归进了存档，所以镜像里
        少了的东西这一轮从存档里一定拉得到。"""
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
            connection.rsync("--delete", *excludes, connection.remote(f"{config.remote_out}/"), f"{config.mirror}/")
        self._pull_archive(connection)
        directory.mkdir(parents=True, exist_ok=True)
        try:
            connection.rsync(connection.remote(f"{config.remote_root}/train-*.log"), f"{directory}/", timeout=600)
        except RemoteError as error:
            log(f"训练日志没拉到：{error}")

    def _pull_archive(self, connection: Connection) -> None:
        config = self.config
        command = (
            f"d={shlex.quote(config.remote_archive)}; [ -d \"$d\" ] && "
            "find \"$d\" -type f ! -name '*.tmp' ! -name '.mtime-probe-*' -printf '%P\\t%s\\t%T@\\n' || true"
        )
        listing = connection.run(command)
        wanted: dict[str, str] = {}
        with self.transfers_lock:
            transfers = self._transfers()
            for line in listing.splitlines():
                relative, size, mtime = line.split("\t")
                signature = f"{size} {int(Decimal(mtime) * 1_000_000_000)}"
                if transfers["uploaded"].get(relative) != signature and transfers["pulled"].get(relative) != signature:
                    wanted[relative] = signature
            # 正在拉的文件传 Drive 的线程先不碰：拉完之前，服务器上那一份可能还是旧的。
            self.pulling |= set(wanted)
        if not wanted:
            return
        files = config.run_directory / ".pull.txt"
        files.write_text("".join(f"{relative}\n" for relative in sorted(wanted)), encoding="utf-8")
        size = sum(int(signature.split()[0]) for signature in wanted.values())
        began = time.monotonic()
        try:
            connection.rsync(f"--files-from={files}", connection.remote(f"{config.remote_archive}/"), f"{config.stage}/")
            with self.transfers_lock:
                transfers = self._transfers()
                transfers["pulled"].update(wanted)
                self._save_transfers(transfers)
        finally:
            with self.transfers_lock:
                self.pulling -= set(wanted)
            files.unlink(missing_ok=True)
        log(f"从存档目录拉了 {len(wanted)} 个文件，{_rate(size, time.monotonic() - began)}")
        with self.transfers_lock:
            waiting = [relative for relative in self._transfers()["pulled"] if (config.stage / relative).is_file()]
        self._check_backlog(sum((config.stage / relative).stat().st_size for relative in waiting))

    def upload(self) -> bool:
        """拉到服务器还没传的文件传到 Drive 并核对；传完删掉服务器上的，只留宿主构建的包。Drive 上的续训检查点也只留
        训练目录里还有的那几份。没有剩下要传的返回 True。"""
        config = self.config
        with self.upload_lock:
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
                try:
                    self.drive.upload(config.stage, sorted(pending))
                except (RemoteError, OSError, subprocess.TimeoutExpired) as error:
                    if not self.upload_failed:
                        # OAuth 应用停在 Testing 时授权约 7 天过期，rclone 报 invalid_grant。
                        if "invalid_grant" in str(error):
                            remote = config.drive.split(":", 1)[0]
                            self.notifier.alert(f"Drive 授权过期了，要重新授权（rclone config reconnect {remote}:）；在那之前拉来的先积在服务器上")
                        else:
                            self.notifier.alert(f"传 Drive 失败，下一轮再传：{error}")
                    self.upload_failed = True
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
        directory = self.config.mirror / "checkpoints"
        kept = [sequence for sequence, kind, _ in checkpoints(os.listdir(directory)) if kind == "resume"] if directory.is_dir() else []
        if not kept:
            return
        for sequence, kind, name in checkpoints(self.drive.names("checkpoints")):
            if kind == "resume" and sequence < min(kept):
                try:
                    self.drive.delete(f"checkpoints/{name}")
                except RemoteError as error:
                    log(str(error))


def status(config: Config) -> dict:
    controller = Controller(config)
    transfers = controller._transfers()
    return {
        "state": controller.state.data,
        "stop_requested": controller.stop_requested(),
        "newest_checkpoint": newest_checkpoint(config.mirror / "checkpoints"),
        "pending_uploads": len(transfers["pulled"]),
        "uploaded": len(transfers["uploaded"]),
    }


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
