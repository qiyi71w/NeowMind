"""从服务器管 Colab 训练的控制端：用假的 colab CLI、ssh 和训练程序在本机走一遍。

假的 colab 把每台运行时当成一个本地目录；假的 ssh 只认控制端起的那条主连接，在那个目录里执行命令（命令里的运行时
根目录换成这个目录）；假的训练程序照训练程序的约定写训练段、检查点，收场时照留存的约定归档并清训练目录。Drive 是
rclone 写的一个本地目录。
"""

import fcntl
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import colab_control  # noqa: E402

from neowmind.evaluation import RECHECKS, RUN_TRIAL, evaluation_groups, group_path, owed_groups, results_directory, run_id, run_name  # noqa: E402
from neowmind.checkpoint import write_checkpoint  # noqa: E402
from neowmind.retention import Storage, append_interruptions, archive_run  # noqa: E402


REMOTE_ROOT = "/nwm-fake-colab-root"

FAKE_COLAB = r'''#!/usr/bin/env python3
import fcntl, json, os, sys, time
from pathlib import Path

root = Path(os.environ["FAKE_COLAB_DIR"])

def update(change):
    with open(root / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / "colab.json"
        state = json.loads(path.read_text())
        result = change(state)
        # 先写临时文件再换名：不拿锁读这份状态的（本程序的其他命令、测试）读到的总是完整的一份。
        temporary = root / "colab.json.tmp"
        temporary.write_text(json.dumps(state))
        os.replace(temporary, path)
        return result

arguments = sys.argv[1:]
command = arguments[0]
if command == "new":
    name = arguments[arguments.index("-s") + 1]
    settings = json.loads((root / "colab.json").read_text())
    time.sleep(settings.get("delay", 0))
    def change(state):
        state["attempts"].append(name)
        if state.get("auth"):
            return "auth"
        if state.get("quota") and state["sessions"]:
            return "quota"
        if len(state["attempts"]) <= state.get("fail_first", 0):
            return "busy"
        state["sessions"].append(name)
        (root / "runtimes" / name).mkdir(parents=True)
        return "late" if state.get("timeout_first") and len(state["attempts"]) == 1 else "ok"
    result = update(change)
    if result == "late":
        # 分配成功了，回复却迟迟不来：控制端那一头已经超时。
        time.sleep(30)
        sys.exit(0)
    if result == "ok":
        print(f"[colab] Session '{name}' created")
        sys.exit(0)
    if result == "auth":
        print("[colab] HTTP 401 Enter the authorization code")
        sys.exit(1)
    if result == "quota":
        print("[colab] HTTP 412 TooManyAssignments")
        sys.exit(1)
    print("[colab] HTTP 503: no capacity; accept the Terms of Service")
    sys.exit(1)
if command == "sessions":
    def change(state):
        state["listed"] = state.get("listed", 0) + 1
        if state.get("auth") or state.get("sessions_auth"):
            return "auth"
        if state.get("sessions_fail", 0) > 0:
            state["sessions_fail"] -= 1
            return None
        return list(state["sessions"])
    listed = update(change)
    if listed == "auth":
        print("[colab] HTTP 401 Enter the authorization code")
        sys.exit(1)
    if listed is None:
        print("[colab] request failed: connection reset", file=sys.stderr)
        sys.exit(1)
    for name in listed:
        print(f"[{name}] endpoint-{name} G4 GPU")
    sys.exit(0)
if command == "stop":
    name = arguments[arguments.index("-s") + 1]
    if json.loads((root / "colab.json").read_text()).get("stop_fail"):
        print("[colab] stop failed: HTTP 500", file=sys.stderr)
        sys.exit(1)
    def change(state):
        if name in state["sessions"]:
            state["sessions"].remove(name)
            state["stopped"].append(name)
    update(change)
    runtime = root / "runtimes" / name
    if runtime.is_dir():
        (runtime / ".stopped").touch()
    sys.exit(0)
if command == "usage":
    print("Current balance: 100.0 compute units")
    sys.exit(0)
sys.exit(2)
'''

FAKE_SSH = r'''#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
from pathlib import Path

root = Path(os.environ["FAKE_COLAB_DIR"])
placeholder = os.environ["FAKE_REMOTE_ROOT"]

def alive(name):
    return name in json.loads((root / "colab.json").read_text())["sessions"]

arguments = sys.argv[1:]
options = {}
index = 0
while index < len(arguments):
    argument = arguments[index]
    if argument in ("-o", "-i", "-O", "-l", "-p"):
        value = arguments[index + 1]
        if argument == "-o":
            key, _, value = value.partition("=")
            options[key] = value
        else:
            options[argument] = value
        index += 2
    elif argument.startswith("-"):
        index += 1
    else:
        break
command = arguments[index + 1:]
control = Path(options["ControlPath"])
if "-O" in options:
    if options["-O"] == "check":
        sys.exit(0 if control.exists() and alive(control.read_text()) else 255)
    control.unlink(missing_ok=True)
    sys.exit(0)
if options.get("ControlMaster") == "yes":
    proxy = options["ProxyCommand"].split()
    name = proxy[proxy.index("-s") + 1]
    if not alive(name) or (root / "ssh-down").exists():
        sys.exit(255)
    # ssh-stale：Colab 那边还当断掉的旧连接活着，不带 --force 连都被拒（HTTP 429）；带 --force 先断掉旧的再连。
    if (root / "ssh-stale").exists():
        if "--force" not in proxy:
            sys.exit(255)
        (root / "ssh-stale").unlink()
    control.write_text(name)
    def end(*_):
        control.unlink(missing_ok=True)
        sys.exit(255)
    signal.signal(signal.SIGTERM, end)
    while control.exists() and alive(name):
        time.sleep(0.05)
    end()
if not control.exists():
    sys.exit(255)
name = control.read_text()
if not alive(name):
    sys.exit(255)
line = " ".join(command).replace(placeholder, str(root / "runtimes" / name))
sys.exit(subprocess.run(["bash", "-c", line]).returncode)
'''

# 假的训练程序：每 0.05 秒走 100 步、写一份续训检查点（只留最近 3 份）和一局的对局记录；收到 SIGTERM 正常停下；运行时
# 被停掉时当场消失（不写收场记录）；启动时把没收场的训练段记成一笔中断；收场时把训练目录里的文件拷进存档、一个文件
# 一局的目录打成包，再清掉收完账的训练段里打过包的目录。
FAKE_TRAINER = r'''#!/usr/bin/env python3
import json, os, shutil, signal, sys, tarfile, time
from pathlib import Path

if sys.argv[1:3] == ["-m", "neowmind.retention"]:
    # 控制端补做归档。训练程序收场时已经归档过，补做只在带着 no-archive 标记时（归档一直做不成）才有区别。
    sys.exit(1 if (Path(os.environ["FAKE_COLAB_DIR"]) / "no-archive").exists() else 0)
arguments = sys.argv[3:]
def option(name):
    return arguments[arguments.index(name) + 1]
out = Path(option("--out"))
stream = option("--stream")
target = int(option("--target-steps"))
runtime = Path(os.environ["NWM_ROOT"])
archive = Path(os.environ["NEOWMIND_ARCHIVE_DIR"]) / "runs" / stream
fail = (runtime.parent.parent / "fail-trainer").exists()
# 起训练命令时给的凭证路径记下来，测试拿它和控制端写凭证的地方比。
(runtime / "receipt-variable").write_text(os.environ.get("NEOWMIND_DRIVE_RECEIPT", ""))
BULK = ("records", "ledgers", "logs")

def read(path):
    return json.loads(path.read_text())

def write(path, value):
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(value))
    os.replace(partial, path)

checkpoints = out / "checkpoints"
checkpoints.mkdir(parents=True, exist_ok=True)
found = sorted(checkpoints.glob("checkpoint-*-resume.pt"))
steps = read(found[-1])["steps"] if found else 0
sequence = int(found[-1].name[11:17]) if found else 0
segments = sorted(path for path in out.glob("segment-*") if path.is_dir())
interruptions = out / "interruptions.jsonl"
recorded = {json.loads(line)["segment"] for line in interruptions.read_text().splitlines()} if interruptions.exists() else set()
for directory in segments:
    number = int(directory.name[8:])
    if read(directory / "segment.json")["result"] is None and number not in recorded:
        with open(interruptions, "a") as file:
            file.write(json.dumps({"segment": number, "resumed_from": found[-1].name if found else None}) + "\n")
build = out / "host-builds" / "0123456789abcdef"
build.mkdir(parents=True, exist_ok=True)
(build / "neowmind-host").write_text("host")
number = len(segments) + 1
segment = out / f"segment-{number:04d}"
for name in BULK:
    (segment / name).mkdir(parents=True)
record = {"segment": number, "stream": stream, "result": None, "simulation_steps": steps, "started_at": time.time(), "started_from": found[-1].name if found else None}
write(segment / "segment.json", record)

stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(True))

def archive_and_prune():
    # 像留存那样在训练目录的 archive.json 里记下检查点的索引和打过的包（文件数、字节数、包名）：内容没变、包还在存档
    # 里就不再打，不然另打一个带序号的；空目录不打。之后只清收完账的训练段（正常收场的、记了意外中断的）里的那几种目录，
    # 最后把 archive.json 也拷进存档。
    state_path = out / "archive.json"
    state = read(state_path) if state_path.exists() else {"checkpoints": {}, "packed": {}}
    for path in checkpoints.glob("checkpoint-*.pt"):
        state["checkpoints"].setdefault(path.name, {"simulation_steps": read(path)["steps"]})
    for path in sorted(out.rglob("*")):
        relative = path.relative_to(out)
        if path.is_dir() and (path.name in BULK or relative.parent.name == "host-builds"):
            members = [member for member in path.rglob("*") if member.is_file()]
            files, size = len(members), sum(member.stat().st_size for member in members)
            packed = state["packed"].get(str(relative))
            if not files or (packed and packed["files"] == files and packed["bytes"] == size and (archive / packed["tar"]).exists()):
                continue
            tars = packed["tars"] if packed else []
            name = f"{relative}.tar.zst" if not tars else f"{relative}.{len(tars) + 1}.tar.zst"
            (archive / name).parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive / name, "w") as file:
                file.add(path, arcname=path.name)
            state["packed"][str(relative)] = {"files": files, "bytes": size, "tar": name, "tars": [*tars, name]}
        elif path.is_file() and not set(relative.parts) & {*BULK, "host-builds"} and path != state_path:
            target = archive / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    write(state_path, state)
    interrupted = {json.loads(line)["segment"] for line in interruptions.read_text().splitlines()} if interruptions.exists() else set()
    for directory in sorted(out.glob("segment-*")):
        if read(directory / "segment.json")["result"] in ("stopped", "target_reached") or int(directory.name[8:]) in interrupted:
            for name in BULK:
                shutil.rmtree(directory / name, ignore_errors=True)
    shutil.copy2(state_path, archive / "archive.json")

def finish(result, code):
    write(segment / "segment.json", {**record, "result": result, "simulation_steps": steps, "ended_at": time.time()})
    # 留存没做成时训练程序只打印一句，退出码照旧（neowmind/train.py 的 _retain）。
    if not (runtime.parent.parent / "no-archive").exists():
        archive_and_prune()
    unreadable = runtime.parent.parent / "unreadable-records"
    if unreadable.exists():
        # 收场后这一段的对局记录目录一时读不了：记下是哪个目录，测试稍后改回来。
        unreadable.write_text(str(segment / "records"))
        (segment / "records").chmod(0)
    sys.exit(code)

while True:
    if (runtime / ".stopped").exists():
        os._exit(137)
    if fail and steps >= 300:
        finish("error", 1)
    if stop:
        finish("stopped", 0)
    if steps >= target:
        finish("target_reached", 0)
    time.sleep(0.05)
    steps += 100
    (segment / "records" / f"run-{steps:08d}").write_text("r" * 50)
    (segment / "ledgers" / "host-01").write_text(str(steps))
    (segment / "logs" / "host-01.log").write_text(str(steps))
    sequence += 1
    write(checkpoints / f"checkpoint-{sequence:06d}-resume.pt", {"steps": steps})
    for old in sorted(checkpoints.glob("checkpoint-*-resume.pt"))[:-3]:
        old.unlink()
'''

# rclone 前面套一层：带着 drive-down 标记时像授权过期那样失败；带着 drive-hang 时一直不回（测试把超时调短）；带着
# drive-cat-fail-once 时下一次读文件失败一次；带着 drive-touch-fail 时试写失败（别的照常）；带着 drive-delete-fail-once
# 时下一次删文件失败一次。
FAKE_RCLONE = r'''#!/bin/sh
if [ -e "$FAKE_COLAB_DIR/drive-down" ]; then
  echo "Failed to create file system: couldn't fetch token: invalid_grant" >&2
  exit 1
fi
if [ -e "$FAKE_COLAB_DIR/drive-hang" ]; then
  exec sleep 30
fi
if [ "$1" = cat ] && [ -e "$FAKE_COLAB_DIR/drive-cat-fail-once" ]; then
  rm -f "$FAKE_COLAB_DIR/drive-cat-fail-once"
  echo "Failed to cat: googleapi: Error 503: backendError" >&2
  exit 1
fi
if [ "$1" = touch ] && [ -e "$FAKE_COLAB_DIR/drive-touch-fail" ]; then
  echo "Failed to touch: googleapi: Error 403: insufficientPermissions" >&2
  exit 1
fi
if [ "$1" = deletefile ] && [ -e "$FAKE_COLAB_DIR/drive-delete-fail-once" ]; then
  rm -f "$FAKE_COLAB_DIR/drive-delete-fail-once"
  echo "Failed to delete file: googleapi: Error 503: backendError" >&2
  exit 1
fi
exec rclone "$@"
'''


def pack(path, files, *, gzip):
    """程序包：files 是 {包里的名字: (内容, 权限)}。宿主包是 .tar.gz，游戏包是 .tar；控制端传上去之后在运行时上解开。"""
    with tarfile.open(path, "w:gz" if gzip else "w") as archive:
        for name, (body, mode) in files.items():
            data = body.encode()
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), mode
            archive.addfile(info, io.BytesIO(data))


# 假的宿主：核对宿主能载入游戏时只要它打出两行。
FAKE_HOST = "#!/bin/sh\necho intervention-a\necho intervention-b\n"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """假的 Colab、服务器上的目录和配置。真的 rclone 和 rsync 要装着。"""
    if shutil.which("rclone") is None or shutil.which("rsync") is None:
        pytest.skip("要 rclone 和 rsync")
    fake = tmp_path / "colab"
    (fake / "runtimes").mkdir(parents=True)
    (fake / "colab.json").write_text(json.dumps({"attempts": [], "sessions": [], "stopped": []}))
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, body in (("colab", FAKE_COLAB), ("ssh", FAKE_SSH), ("trainer", FAKE_TRAINER), ("rclone", FAKE_RCLONE)):
        (tools / name).write_text(body)
        (tools / name).chmod(0o755)
    monkeypatch.setenv("FAKE_COLAB_DIR", str(fake))
    monkeypatch.setenv("FAKE_REMOTE_ROOT", REMOTE_ROOT)
    home = tmp_path / "home"
    (home / "packages").mkdir(parents=True)
    pack(home / "packages" / "neowmind-host.tar.gz", {"neowmind-host": (FAKE_HOST, 0o755)}, gzip=True)
    pack(home / "packages" / "sts2-v0.111.1.tar", {"release_info.json": ("{}" + " " * 12000, 0o644)}, gzip=False)
    (home / "key").write_text("key")
    trainer = tools / "trainer"

    def setup_runtime(self, connection, directory):
        # 这件任务的 commit 的代码目录：每个 commit 一个。
        code = self.config.remote_code
        connection.run(f"mkdir -p {code}/.venv/bin && cp {trainer} {code}/.venv/bin/python")
        return {"torch": "2.15.0", "triton": "3.6.0"}

    monkeypatch.setattr(colab_control.Controller, "setup_runtime", setup_runtime)

    class World:
        root = fake
        colab_binary = tools / "colab"
        drive = tmp_path / "drive"

        def config(self, **changes):
            values = dict(
                stream="test-run",
                commit="0" * 40,
                train_arguments=("--target-steps", "2000"),
                home=home,
                drive=str(self.drive),
                identity=home / "key",
                lanes=1,
                grab_period_seconds=0.2,
                session_hours=1.0,
                sync_minutes=0.4 / 60,
                poll_seconds=0.1,
                heartbeat_seconds=3600,
                reconnect_seconds=3,
                remote_root=REMOTE_ROOT,
                colab=str(tools / "colab"),
                ssh=str(tools / "ssh"),
                rclone=str(tools / "rclone"),
            )
            values.update(changes)
            return colab_control.Config(**values)

        def colab(self):
            return json.loads((fake / "colab.json").read_text())

        def set_colab(self, **changes):
            # 和假的 colab 用同一把锁：它在改状态时不会把这次的改动盖掉。
            with open(fake / "lock", "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                state = self.colab()
                state.update(changes)
                (fake / "colab.json.tmp").write_text(json.dumps(state))
                os.replace(fake / "colab.json.tmp", fake / "colab.json")

    return World()


def control_state(config):
    return json.loads((config.run_directory / "control.json").read_text())


def drive_files(world, config):
    base = world.drive / "runs" / config.stream
    return sorted(path.relative_to(base).as_posix() for path in base.rglob("*") if path.is_file())


def write_config(config):
    values = {name: getattr(config, name) for name in config.__dataclass_fields__}
    values = {name: (str(value) if isinstance(value, Path) else value) for name, value in values.items()}
    values["train_arguments"] = list(config.train_arguments)
    path = config.home / "config.json"
    path.write_text(json.dumps(values))
    return path


def test_a_run_changes_session_at_the_time_limit_and_ends_with_the_whole_archive_on_drive(world):
    config = world.config(train_arguments=("--target-steps", "8000"), session_hours=2.0 / 3600)

    assert colab_control.Controller(config).run() == 0

    state = control_state(config)
    outcomes = [entry["outcome"] for entry in state["sessions"]]
    assert outcomes[-1] == "complete" and "continue" in outcomes and set(outcomes) <= {"continue", "complete"}
    assert state["completed"] and not state["halted"] and state["session"] is None
    # 每个会话都停了，没有留下在计费的运行时。
    assert world.colab()["sessions"] == []
    # 每个训练段都收完了账，后一段从前一段的最后一份检查点起；没有中断。
    segments = sorted(config.mirror.glob("segment-*"))
    assert len(segments) == len(outcomes)
    records = [json.loads((path / "segment.json").read_text()) for path in segments]
    assert [record["result"] for record in records] == ["stopped"] * (len(records) - 1) + ["target_reached"]
    assert all(record["started_from"] is not None for record in records[1:])
    assert not (config.mirror / "interruptions.jsonl").exists()
    # Drive 上是完整存档：每个训练段的记录和打的包，宿主构建只打了一次；续训检查点只留训练目录里还有的那几份。
    files = drive_files(world, config)
    reached = 0
    for path, record in zip(segments, records):
        # 停下正好撞在目标上时，下一台会开一个零步段来收尾：它只有记录，没有对局可打包。
        packed = ("records.tar.zst", "ledgers.tar.zst", "logs.tar.zst") if record["simulation_steps"] > reached else ()
        for name in ("segment.json", *packed):
            assert f"{path.name}/{name}" in files
        reached = record["simulation_steps"]
    assert [name for name in files if name.startswith("host-builds/")] == ["host-builds/0123456789abcdef.tar.zst"]
    # 训练目录的 archive.json（检查点的索引、打过的包）跟着存档到了 Drive。
    assert json.loads((world.drive / "runs" / config.stream / "archive.json").read_text())["checkpoints"]
    kept = sorted(path.name for path in (config.mirror / "checkpoints").iterdir())
    assert [name for name in files if name.startswith("checkpoints/")] == [f"checkpoints/{name}" for name in kept]
    # 服务器上只留宿主构建的包，其余传完就删了。
    staged = sorted(path.relative_to(config.stage).as_posix() for path in config.stage.rglob("*") if path.is_file())
    assert staged == ["host-builds/0123456789abcdef.tar.zst"]


def test_each_session_gets_a_receipt_for_the_start_conditions_after_drive_took_a_test_file(world):
    config = world.config(train_arguments=("--target-steps", "8000"), session_hours=2.0 / 3600)

    assert colab_control.Controller(config).run() == 0

    sessions = control_state(config)["sessions"]
    assert len(sessions) >= 2
    for session in sessions:
        runtime = world.root / "runtimes" / session["name"]
        receipt = json.loads((runtime / "drive-check.json").read_text())
        assert (receipt["stream"], receipt["drive"], receipt["session_hours"]) == (config.stream, config.drive_run, config.session_hours)
        # 存档目录和起训练命令时给的 NEOWMIND_ARCHIVE_DIR 是同一处；训练命令拿到的凭证路径就是写凭证的地方。
        assert receipt["archive"] == f"{runtime}/archive"
        assert (runtime / "receipt-variable").read_text() == f"{runtime}/drive-check.json"
        # 会话开始的时刻是抢到运行时的那一刻（运行时的时钟，秒）。
        assert abs(datetime.fromisoformat(receipt["session_started"]).timestamp() - session["started_at"]) < 2
    # 试写的文件删掉了。
    assert not list(world.drive.rglob(".neowmind-probe-*"))


def test_a_lost_session_is_replaced_and_training_continues_from_the_last_pulled_checkpoint(world):
    config = world.config(train_arguments=("--target-steps", "4000"))
    controller = colab_control.Controller(config)
    killed = []

    def kill_once_training_has_been_pulled():
        while not killed:
            checkpoints = config.mirror / "checkpoints"
            sessions = world.colab()["sessions"]
            if sessions and checkpoints.is_dir() and len(list(checkpoints.iterdir())) >= 2:
                killed.append(sessions[0])
                os.system(f"{world.colab_binary} stop -s {sessions[0]}")
            time.sleep(0.05)

    watcher = threading.Thread(target=kill_once_training_has_been_pulled, daemon=True)
    watcher.start()
    assert controller.run() == 0
    watcher.join(5)

    state = control_state(config)
    assert [entry["outcome"] for entry in state["sessions"]] == ["lost", "complete"]
    assert any("丢了" in message for message in controller.notifier.alerts)
    interruptions = (config.mirror / "interruptions.jsonl").read_text().splitlines()
    assert len(interruptions) == 1 and json.loads(interruptions[0])["segment"] == 1
    second = json.loads((config.mirror / "segment-0002" / "segment.json").read_text())
    assert second["started_from"] is not None and second["result"] == "target_reached"
    files = drive_files(world, config)
    # 丢掉的那一段的对局记录跟着运行时没了；计步账本和日志是定时拉到的，归进了存档。
    assert "segment-0001/ledgers.tar.zst" in files and "segment-0001/logs.tar.zst" in files
    assert "segment-0002/records.tar.zst" in files
    assert world.colab()["sessions"] == []


def test_three_sessions_lost_in_a_row_without_a_newer_checkpoint_stop_the_controller(world):
    config = world.config(train_arguments=("--target-steps", "4000"))
    controller = colab_control.Controller(config)
    done = threading.Event()

    def kill_every_session_the_controller_took():
        while not done.is_set():
            try:
                session = control_state(config)["session"]
            except (OSError, ValueError):
                session = None
            if session and session["name"] in world.colab()["sessions"]:
                os.system(f"{world.colab_binary} stop -s {session['name']}")
            time.sleep(0.05)

    watcher = threading.Thread(target=kill_every_session_the_controller_took, daemon=True)
    watcher.start()
    try:
        assert controller.run() == 0
    finally:
        done.set()
        watcher.join(5)

    state = control_state(config)
    assert [entry["outcome"] for entry in state["sessions"]] == ["lost", "lost", "lost"]
    assert "连续丢了 3 个会话" in state["halted"]["reason"]
    assert state["completed"] is None and state["session"] is None
    assert world.colab()["sessions"] == []


def test_a_segment_that_ends_in_error_stops_the_controller_until_the_author_resumes_it(world):
    (world.root / "fail-trainer").touch()
    config = world.config()

    assert colab_control.Controller(config).run() == 0

    reason = control_state(config)["halted"]["reason"]
    assert "退出码 1" in reason and "error" in reason
    assert world.colab()["sessions"] == []
    # 停着时再起控制端不抢卡。
    attempts = len(world.colab()["attempts"])
    assert colab_control.Controller(config).run() == 0
    assert len(world.colab()["attempts"]) == attempts
    assert colab_control.main(["resume", "--config", str(write_config(config))]) == 0
    assert control_state(config)["halted"] is None


def test_an_authorization_error_while_grabbing_halts_without_retrying(world):
    world.set_colab(auth=True)
    config = world.config(lanes=3)

    assert colab_control.Controller(config).run() == 0

    assert "授权" in control_state(config)["halted"]["reason"]
    # 已经在路上的请求不算；授权出错之后哪一路都没再发新的，也没再列会话。
    assert all(name.endswith("-1") for name in world.colab()["attempts"])
    assert world.colab().get("listed", 0) == 0


def test_a_file_pulled_again_while_it_was_uploading_stays_on_the_server_for_the_next_upload(world):
    config = world.config()
    controller = colab_control.Controller(config)
    config.stage.mkdir(parents=True)
    (config.stage / "run.json").write_text("old")
    controller._save_transfers({"pulled": {"run.json": "3 1"}, "uploaded": {}})

    class SlowDrive:
        uploads = []

        def upload(self, source, relatives):
            # 传的时候管运行时的那一边又拉来了新的一版。
            self.uploads.append((source / "run.json").read_text())
            (source / "run.json").write_text("newer")
            with controller.transfers_lock:
                transfers = controller._transfers()
                transfers["pulled"]["run.json"] = "5 2"
                controller._save_transfers(transfers)

        def entries(self):
            return []

        def read(self, relative):
            return None

        def names(self, relative):
            return []

    controller.drive = SlowDrive()

    assert controller.upload() is False
    assert (config.stage / "run.json").read_text() == "newer"
    assert controller._transfers() == {"pulled": {"run.json": "5 2"}, "uploaded": {}, "drive": config.drive_run}
    assert controller.upload() is True
    assert SlowDrive.uploads == ["old", "newer"]


def test_grabbing_keeps_one_runtime_and_stops_the_others_that_were_allocated(world):
    world.set_colab(fail_first=2, delay=0.3)
    config = world.config(lanes=4, grab_period_seconds=0.4)

    name = colab_control.Controller(config).grab()

    colab = world.colab()
    assert name.startswith("neowmind-") and colab["sessions"] == [name]
    assert len(colab["attempts"]) >= 4 and colab["stopped"]


def test_a_restarted_controller_takes_over_the_running_session_instead_of_grabbing_another(world, monkeypatch):
    config = world.config(train_arguments=("--target-steps", "3000"))
    launch = colab_control.Controller.launch

    class Crash(Exception):
        pass

    def launch_then_crash(self, connection, session):
        launch(self, connection, session)
        raise Crash

    monkeypatch.setattr(colab_control.Controller, "launch", launch_then_crash)
    with pytest.raises(Crash):
        colab_control.Controller(config).run()
    monkeypatch.setattr(colab_control.Controller, "launch", launch)

    assert colab_control.Controller(config).run() == 0

    assert len(world.colab()["attempts"]) == 1
    assert [entry["outcome"] for entry in control_state(config)["sessions"]] == ["complete"]
    results = [json.loads((path / "segment.json").read_text())["result"] for path in sorted(config.mirror.glob("segment-*"))]
    assert results == ["target_reached"]


def test_a_changed_environment_between_sessions_is_marked_and_reported(world):
    controller = colab_control.Controller(world.config())
    controller.state.data["sessions"].append({"name": "earlier", "environment": {"gpu_driver": "580.82.07", "torch": "2.15.0"}})
    session = {"name": "later"}

    controller.record_environment(session, {"gpu_driver": "590.10.01", "torch": "2.15.0"})

    assert session["environment_changed"] == {"gpu_driver": ["580.82.07", "590.10.01"]}
    assert "580.82.07 → 590.10.01" in controller.notifier.alerts[0]


@pytest.mark.parametrize(
    ("code", "record", "requested", "reached", "outcome"),
    [
        (0, {"segment": 3, "result": "target_reached"}, None, 1000, "complete"),
        (0, {"segment": 3, "result": "stopped"}, "rotate", 600, "continue"),
        (0, {"segment": 3, "result": "stopped"}, None, 600, "continue"),
        (0, {"segment": 3, "result": "stopped", "stop_reason": "训练目录所在的盘只剩 9.0 GiB"}, "rotate", 600, "halt"),
        (3, {"segment": 3, "result": "ambiguous_step", "detail": "宿主 4 退出"}, None, 600, "halt"),
        (1, {"segment": 3, "result": "checkpoint_refused"}, "rotate", 600, "halt"),
        (4, {"segment": 3, "result": "target_reached"}, None, 1000, "halt"),
        # 停下的信号和走到目标撞在一起：走到了目标就是走完了，不再起一台。
        (0, {"segment": 3, "result": "target_reached"}, "rotate", 1000, "complete"),
        (0, {"checkpoint": "checkpoint-000009-evaluation.pt", "result": "stopped"}, "rotate", 1000, "continue"),
        (0, {"checkpoint": "checkpoint-000009-evaluation.pt", "result": "completed"}, "rotate", 1000, "complete"),
        # 停下的信号撞在半路的评测点上：那一段走到的只是评测点，这一遍还没走完。
        (0, {"segment": 3, "result": "target_reached"}, "rotate", 500, "continue"),
        (0, {"checkpoint": "checkpoint-000005-evaluation.pt", "result": "completed"}, "rotate", 500, "continue"),
        # 信号检查、预查以 probe_finished 正常收场：不写检查点，也是走完了。退出码不是 0 照样停下。
        (0, {"segment": 1, "result": "probe_finished"}, None, 0, "complete"),
        (1, {"segment": 1, "result": "probe_finished"}, None, 0, "halt"),
        # 普通训练零步收场不算走完。
        (0, {"segment": 1, "result": "target_reached"}, None, 0, "halt"),
    ],
)
def test_what_happens_after_the_training_command_exits(code, record, requested, reached, outcome):
    assert colab_control.judge_exit(code, record, requested, reached, 1000)[0] == outcome


def test_the_judged_record_is_the_one_that_ended_last_among_segments_and_evaluation_sessions(tmp_path):
    (tmp_path / "segment-0002").mkdir()
    (tmp_path / "segment-0002" / "segment.json").write_text(json.dumps({"segment": 2, "result": "target_reached", "ended_at": 10}))
    (tmp_path / "evaluations" / "checkpoint-000009-evaluation").mkdir(parents=True)
    session = tmp_path / "evaluations" / "checkpoint-000009-evaluation" / "session-0001.json"
    session.write_text(json.dumps({"checkpoint": "checkpoint-000009-evaluation.pt", "result": "stopped", "ended_at": 20}))

    assert colab_control.judge_exit(0, colab_control.newest_record(tmp_path), "rotate", 1000, 1000)[0] == "continue"


def test_a_recheck_stopped_after_the_last_segment_is_not_taken_for_the_end_of_the_run(tmp_path):
    (tmp_path / "segment-0002").mkdir()
    (tmp_path / "segment-0002" / "segment.json").write_text(json.dumps({"segment": 2, "result": "target_reached", "ended_at": 10}))
    # 走到目标之后、开评之前的复评被换会话的信号停下：它的记录在评测结果下的 rechecks/ 里。
    recheck = tmp_path / "evaluations" / "checkpoint-000009-evaluation" / "rechecks" / "recheck-0001"
    recheck.mkdir(parents=True)
    (recheck / "session-0001.json").write_text(json.dumps({"checkpoint": "checkpoint-000004-evaluation.pt", "result": "stopped", "ended_at": 20}))

    assert colab_control.judge_exit(0, colab_control.newest_record(tmp_path), "rotate", 1000, 1000)[0] == "continue"


# 运行时上的训练程序前面套一层，照 neowmind/train.py 走到目标之后的评测：第一个会话训到目标，开评之前的复评被停下
# （复评的记录是最新的一份）；之后的会话把欠着的组评完、写汇总，以 completed 收场。
RECHECK_TRAINER = r'''#!/usr/bin/env python3
import json, os, subprocess, sys, time
from pathlib import Path

trainer = TRAINER_PATH
arguments = sys.argv[1:]
if arguments[:2] == ["-m", "neowmind.retention"]:
    os.execv(trainer, [trainer, *arguments])
out = Path(arguments[arguments.index("--out") + 1])
results = out / "evaluations" / "checkpoint-000010-evaluation"
recheck = results / "rechecks" / "recheck-0001"
if not recheck.exists():
    code = subprocess.call([trainer, *arguments])
    recheck.mkdir(parents=True)
    (recheck / "session-0001.json").write_text(json.dumps({"checkpoint": "checkpoint-000010-evaluation.pt", "result": "stopped", "ended_at": time.time()}))
    sys.exit(code)
(results / "groups").mkdir(parents=True, exist_ok=True)
(results / "groups" / "development-a10-g0000.json").write_text(json.dumps({"runs": []}))
(results / "summary.json").write_text("{}")
(results / "session-0001.json").write_text(json.dumps({"checkpoint": "checkpoint-000010-evaluation.pt", "result": "completed", "ended_at": time.time()}))
'''


def test_a_run_whose_recheck_was_stopped_completes_only_after_a_later_session_evaluates_the_owed_groups(world, monkeypatch, tmp_path):
    wrapper = tmp_path / "recheck-trainer"
    wrapper.write_text(RECHECK_TRAINER.replace("TRAINER_PATH", repr(str(world.colab_binary.parent / "trainer"))))
    wrapper.chmod(0o755)
    install_trainer(monkeypatch, wrapper)
    config = world.config(train_arguments=("--target-steps", "1000"))

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = control_state(config)
    assert [entry["outcome"] for entry in state["sessions"]] == ["continue", "complete"] and state["completed"]
    assert len(world.colab()["attempts"]) == 2
    results = config.mirror / "evaluations" / "checkpoint-000010-evaluation"
    assert (results / "groups" / "development-a10-g0000.json").is_file() and (results / "summary.json").is_file()


def test_steps_reached_come_from_the_checkpoint_index_of_the_training_directory(tmp_path):
    (tmp_path / "archive.json").write_text(json.dumps({"checkpoints": {"a": {"simulation_steps": 400}, "b": {"simulation_steps": 900}}}))

    assert colab_control.reached_steps(tmp_path) == 900


def test_records_the_training_program_could_not_archive_are_copied_to_the_server_before_the_session_is_stopped(world):
    (world.root / "no-archive").touch()
    config = world.config()

    assert colab_control.Controller(config).run() == 0

    assert "没归档" in control_state(config)["halted"]["reason"]
    # 补做归档也没成：对局记录原样拉到了服务器上，之后才停会话。
    assert list((config.run_directory / "unarchived" / "segment-0001" / "records").iterdir())
    assert world.colab()["sessions"] == []


def open_runtime(world, config, name="neowmind-test-1"):
    """一台假的运行时和连上它的主连接。"""
    world.set_colab(sessions=[name])
    (world.root / "runtimes" / name).mkdir(parents=True, exist_ok=True)
    connection = colab_control.Connection(config, name, config.run_directory / "ssh.log")
    assert connection.open(5)
    return connection, world.root / "runtimes" / name


def test_partial_records_left_by_a_crashed_host_reach_the_server_mirror_with_the_next_pull(world):
    config = world.config()
    controller = colab_control.Controller(config)
    config.stage.mkdir(parents=True)
    connection, runtime = open_runtime(world, config)
    try:
        crash = runtime / "out" / config.stream / "segment-0001" / "crashes" / "host-01-0001.record"
        crash.parent.mkdir(parents=True)
        crash.write_text("neowmind-run-record 1\nfailure 1 写不了走向文件\n")
        # 另一次启动写半截记录时被打断，只留下写到一半的临时文件。
        residue = crash.with_name("host-01-0002.record.tmp")
        residue.write_text("neowmind-run-record 1\nstep 0 client 3 1 ")
        controller.pull(connection, config.run_directory / "sessions" / "x")
    finally:
        connection.close()
    assert sorted(path.name for path in (config.mirror / "segment-0001" / "crashes").iterdir()) == ["host-01-0001.record"]
    assert (config.mirror / "segment-0001" / "crashes" / "host-01-0001.record").read_text() == crash.read_text()


def drive_pack_members(world, config, pattern):
    """Drive 上这一遍里名字合 pattern 的包解开：包里的文件名 → 各个包里它的字节。"""
    found: dict[str, list[bytes]] = {}
    for path in sorted((world.drive / "runs" / config.stream).glob(pattern)):
        with tarfile.open(path) as pack:
            for member in pack.getmembers():
                if member.isfile():
                    found.setdefault(member.name, []).append(pack.extractfile(member).read())
    return found


def test_restoring_a_mirror_pulled_before_a_crash_pack_landed_keeps_that_pack_on_drive(world):
    config = world.config()
    controller = colab_control.Controller(config)
    config.stage.mkdir(parents=True)
    connection, runtime = open_runtime(world, config)
    out = runtime / "out" / config.stream
    storage = Storage(archive=runtime / "archive", staging=True)
    # 第 1 段正常停下，留下续训检查点并归档；第 2 段从它接着训，宿主崩了一次，留下半截记录 A。
    (out / "segment-0001").mkdir(parents=True)
    (out / "checkpoints").mkdir()
    (out / "segment-0001" / "segment.json").write_text(
        json.dumps({"segment": 1, "stream": config.stream, "result": "stopped", "started_at": 1.0, "ended_at": 2.0, "simulation_steps": 100})
    )
    resume = "checkpoint-000001-resume.pt"
    write_checkpoint(
        out / "checkpoints", resume, {"identity": {"provenance": {"segment": 1, "written_at": 2.0}, "structure": {}}, "state": {"simulation_steps": 100, "training_seconds": 1.0}}
    )
    archive_run(out, storage)
    second = {"segment": 2, "stream": config.stream, "result": None, "started_at": 3.0, "started_from": resume, "simulation_steps": 100}
    (out / "segment-0002").mkdir()
    (out / "segment-0002" / "segment.json").write_text(json.dumps(second))
    crashes = out / "segment-0002" / "crashes"
    crashes.mkdir()
    (crashes / "host-01-0001.record").write_text("neowmind-run-record 1\nfailure 9 A\n")
    b = b"neowmind-run-record 1\nstep 0 client 3 1\nfailure 9 B\n"
    pull_archive = controller._pull_archive

    def segment_ends_between_the_mirror_and_the_archive(connection):
        # 镜像只拉到了 A；拉存档之前宿主又崩了一次留下 B，这一段收场归档，把 A、B 打进同一个包。
        assert [path.name for path in (config.mirror / "segment-0002" / "crashes").iterdir()] == ["host-01-0001.record"]
        (crashes / "host-01-0002.record").write_bytes(b)
        (out / "segment-0002" / "segment.json").write_text(json.dumps({**second, "result": "stopped", "ended_at": 4.0}))
        archive_run(out, storage)
        pull_archive(connection)

    controller._pull_archive = segment_ends_between_the_mirror_and_the_archive
    try:
        controller.pull(connection, config.run_directory / "sessions" / "1")
    finally:
        del controller._pull_archive
        connection.close()
    assert controller.upload()
    landed = drive_pack_members(world, config, "segment-0002/crashes*.tar.zst")
    assert set(landed) == {"crashes/host-01-0001.record", "crashes/host-01-0002.record"}
    first_pack = (world.drive / "runs" / config.stream / "segment-0002" / "crashes.tar.zst").read_bytes()

    # 会话没了，旧运行时不再拉。新运行时放回镜像（只有 A、打包之前的索引），续训之前记下第 2 段的中断、归档，再拉、再传。
    fresh, fresh_runtime = open_runtime(world, config, "neowmind-test-2")
    try:
        controller.restore(fresh)
        fresh_out = fresh_runtime / "out" / config.stream
        append_interruptions(fresh_out, [{"segment": 2, "resumed_from": resume, "resumed_simulation_steps": 100, "lost_seconds": 1.0, "lost_simulation_steps": 0}])
        archive_run(fresh_out, Storage(archive=fresh_runtime / "archive", staging=True))
        controller.pull(fresh, config.run_directory / "sessions" / "2")
    finally:
        fresh.close()
    assert controller.upload()

    assert b in drive_pack_members(world, config, "segment-0002/crashes*.tar.zst")["crashes/host-01-0002.record"]
    assert (world.drive / "runs" / config.stream / "segment-0002" / "crashes.tar.zst").read_bytes() == first_pack


def test_files_the_mirror_dropped_stay_on_the_server_until_the_archive_holding_them_is_pulled(world):
    config = world.config()
    controller = colab_control.Controller(config)
    config.stage.mkdir(parents=True)
    ledger = config.mirror / "segment-0001" / "ledgers" / "host-01"
    ledger.parent.mkdir(parents=True)
    ledger.write_text("pulled before")
    connection, runtime = open_runtime(world, config)
    try:
        # 运行时上那一段已经归档、清掉了账本；拉存档之前运行时没了。
        out = runtime / "out" / config.stream
        (out / "segment-0001").mkdir(parents=True)
        (out / "segment-0001" / "segment.json").write_text("{}")

        def archive_lost(connection):
            raise colab_control.RemoteError("运行时没了")

        controller._pull_archive = archive_lost
        with pytest.raises(colab_control.RemoteError):
            controller.pull(connection, config.run_directory / "sessions" / "x")
    finally:
        connection.close()
    # 下一台运行时：账本跟着训练目录的镜像放回去，留存会把它重新归档。
    fresh, fresh_runtime = open_runtime(world, config, "neowmind-test-2")
    try:
        controller.restore(fresh)
    finally:
        fresh.close()
    assert (fresh_runtime / "out" / config.stream / "segment-0001" / "ledgers" / "host-01").read_text() == "pulled before"


def test_files_transferred_before_an_archive_pull_failed_are_kept_for_upload(world):
    config = world.config()
    controller = colab_control.Controller(config)
    config.stage.mkdir(parents=True)
    connection, runtime = open_runtime(world, config)
    try:
        archive = runtime / "archive" / "runs" / config.stream / "segment-0001"
        archive.mkdir(parents=True)
        (archive / "records.tar.zst").write_bytes(b"records")
        listing = connection.run

        def listing_with_a_file_that_vanishes(command, **options):
            output = listing(command, **options)
            if "find" in command:
                # 列出来之后、拉之前，另一个文件没了：这一批 rsync 报部分失败。
                output += "segment-0001/gone.json\0" "5\0" "1.0\0"
            return output

        connection.run = listing_with_a_file_that_vanishes
        with pytest.raises(colab_control.RemoteError):
            controller._pull_archive(connection)
    finally:
        connection.close()
    assert "segment-0001/records.tar.zst" in controller._transfers()["pulled"]
    assert controller.upload() and "segment-0001/records.tar.zst" in drive_files(world, config)


def test_an_archive_listing_that_fails_partway_keeps_the_files_the_mirror_dropped(world):
    config = world.config()
    controller = colab_control.Controller(config)
    config.stage.mkdir(parents=True)
    ledger = config.mirror / "segment-0001" / "ledgers" / "host-01"
    ledger.parent.mkdir(parents=True)
    ledger.write_text("pulled before")
    connection, runtime = open_runtime(world, config)
    (runtime / "out" / config.stream / "segment-0001").mkdir(parents=True)
    (runtime / "out" / config.stream / "segment-0001" / "segment.json").write_text("{}")
    unreadable = runtime / "archive" / "runs" / config.stream / "segment-0001" / "ledgers.tar.zst.d"
    unreadable.mkdir(parents=True)
    unreadable.chmod(0)
    try:
        with pytest.raises(colab_control.RemoteError):
            controller.pull(connection, config.run_directory / "sessions" / "x")
    finally:
        unreadable.chmod(0o755)
        connection.close()
    assert (config.dropped / "segment-0001" / "ledgers" / "host-01").read_text() == "pulled before"


def test_a_newer_revision_that_failed_to_transfer_is_not_mistaken_for_the_older_copy_of_the_same_size(world):
    config = world.config()
    controller = colab_control.Controller(config)
    relative = "segment-0001/curve.json"
    older = 1_700_000_000_200_000_000
    staged = config.stage / relative
    staged.parent.mkdir(parents=True)
    staged.write_text("older")
    os.utime(staged, ns=(older, older))
    controller._save_transfers({"pulled": {relative: f"5 {older}"}, "uploaded": {}})
    connection, runtime = open_runtime(world, config)
    newer = runtime / "archive" / "runs" / config.stream / relative
    newer.parent.mkdir(parents=True)
    newer.write_text("newer")
    os.utime(newer, ns=(older + 500_000_000, older + 500_000_000))
    try:
        newer.chmod(0)
        with pytest.raises(colab_control.RemoteError):
            controller._pull_archive(connection)
        newer.chmod(0o644)
        controller._pull_archive(connection)
    finally:
        newer.chmod(0o644)
        connection.close()
    assert controller.upload()
    assert (world.drive / "runs" / config.stream / relative).read_text() == "newer"


def test_a_session_lost_before_the_first_periodic_pull_still_counts_as_one_interruption(world):
    config = world.config(train_arguments=("--target-steps", "6000"), sync_minutes=10)
    controller = colab_control.Controller(config)

    def stop_once_the_new_segment_reached_the_server():
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not (config.mirror / "segment-0001" / "segment.json").exists():
            time.sleep(0.05)
        sessions = world.colab()["sessions"]
        os.system(f"{world.colab_binary} stop -s {sessions[0]}")

    watcher = threading.Thread(target=stop_once_the_new_segment_reached_the_server, daemon=True)
    watcher.start()
    assert controller.run() == 0

    interruptions = (config.mirror / "interruptions.jsonl").read_text().splitlines()
    assert [json.loads(line)["segment"] for line in interruptions] == [1]


@pytest.mark.parametrize("leftover", [False, True])
def test_a_drive_archive_of_another_run_under_the_same_stream_name_is_not_overwritten(world, leftover):
    config = world.config()
    theirs = world.drive / "runs" / config.stream / "segment-0001" / "segment.json"
    theirs.parent.mkdir(parents=True)
    theirs.write_text(json.dumps({"stream": config.stream, "segment": 1, "started_at": 12345.0}))
    if leftover:
        # 那里除了别的一遍的存档，还有一个试写没删掉的空文件：照样拦住。
        (theirs.parent.parent / ".neowmind-probe-0123456789abcdef").touch()

    assert colab_control.Controller(config).run() == 0

    assert json.loads(theirs.read_text())["started_at"] == 12345.0
    assert "流名" in control_state(config)["halted"]["reason"]
    assert world.colab()["attempts"] == []


def test_a_failed_session_listing_after_a_grab_does_not_lose_the_allocated_runtime(world):
    config = world.config()
    world.set_colab(sessions_fail=1)

    name = colab_control.Controller(config).grab()

    assert name is not None and world.colab()["sessions"] == [name]


def test_a_session_listing_that_keeps_failing_while_adopting_does_not_give_up_the_running_session(world, monkeypatch):
    config = world.config(train_arguments=("--target-steps", "3000"))
    launch = colab_control.Controller.launch

    class Crash(Exception):
        pass

    def launch_then_crash(self, connection, session):
        launch(self, connection, session)
        raise Crash

    monkeypatch.setattr(colab_control.Controller, "launch", launch_then_crash)
    with pytest.raises(Crash):
        colab_control.Controller(config).run()
    monkeypatch.setattr(colab_control.Controller, "launch", launch)
    # 重启后列会话连着失败，比重连的时限还久。
    world.set_colab(sessions_fail=2)

    assert colab_control.Controller(config).run() == 0

    assert len(world.colab()["attempts"]) == 1 and world.colab()["stopped"] == world.colab()["attempts"]
    assert [entry["outcome"] for entry in control_state(config)["sessions"]] == ["complete"]


def test_a_restart_while_a_request_was_still_pending_takes_the_runtime_it_got_later(world, monkeypatch):
    monkeypatch.setattr(colab_control.Colab, "request_seconds", 1.5)
    controller = colab_control.Controller(world.config())
    # 上一个控制端记下了前缀，被停时还有一个请求在路上，服务器过一会儿才分配。
    controller.state.data["grabbing"] = "neowmind-0ld000"
    late = threading.Timer(0.2, lambda: world.set_colab(sessions=["neowmind-0ld000-2-1"]))
    late.start()

    name = controller.grab()

    late.join()
    assert name == "neowmind-0ld000-2-1" and world.colab()["attempts"] == []


def test_drive_being_unreachable_at_the_start_holds_back_uploads_but_not_training(world):
    (world.root / "drive-down").touch()
    config = world.config()

    def drive_comes_back_once_training_was_pulled():
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not (config.mirror / "segment-0001" / "segment.json").exists():
            time.sleep(0.05)
        (world.root / "drive-down").unlink()

    watcher = threading.Thread(target=drive_comes_back_once_training_was_pulled, daemon=True)
    watcher.start()
    assert colab_control.Controller(config).run() == 0

    state = control_state(config)
    assert state["completed"] and not state["halted"] and len(world.colab()["attempts"]) == 1
    assert "segment-0001/segment.json" in drive_files(world, config)
    # 开训前 Drive 试写不了：这个会话不写凭证，训练命令照常起（正式训练会被启动条件第 8 条拒绝，试跑不查）。
    (name,) = [session["name"] for session in state["sessions"]]
    assert not (world.root / "runtimes" / name / "drive-check.json").exists()
    assert (world.root / "runtimes" / name / "receipt-variable").read_text().endswith("/drive-check.json")


def test_a_failed_drive_test_write_leaves_the_session_without_a_receipt_but_training_still_starts(world):
    # Drive 上的 runs/<流名>/ 认得出是这一遍的，只是往里试写不成：不写凭证（正式训练会被第 8 条拒绝），训练命令照常起。
    (world.root / "drive-touch-fail").touch()
    config = world.config()

    assert colab_control.Controller(config).run() == 0

    state = control_state(config)
    assert state["completed"] and not state["halted"]
    (name,) = [session["name"] for session in state["sessions"]]
    assert not (world.root / "runtimes" / name / "drive-check.json").exists()
    assert (world.root / "runtimes" / name / "receipt-variable").read_text().endswith("/drive-check.json")
    assert "segment-0001/segment.json" in drive_files(world, config)


def test_a_test_file_left_on_drive_by_a_failed_delete_does_not_take_the_run_s_drive_directory_away(world):
    # 这一遍还没往 Drive 传过东西，试写的文件写上了、只有这一次没删掉；控制端重启之后重新认领，不用手动清理。
    (world.root / "drive-delete-fail-once").touch()
    config = world.config()
    config.run_directory.mkdir(parents=True)
    colab_control.Controller(config).write_receipt(None, {"started_at": time.time()})
    assert list((world.drive / "runs" / config.stream).glob(".neowmind-probe-*"))

    assert colab_control.Controller(config).run() == 0

    state = control_state(config)
    assert state["completed"] and not state["halted"]
    assert "segment-0001/segment.json" in drive_files(world, config)
    (name,) = [session["name"] for session in state["sessions"]]
    assert (world.root / "runtimes" / name / "drive-check.json").exists()


def test_a_session_that_does_not_stop_stays_recorded_and_no_other_is_grabbed(world):
    world.set_colab(stop_fail=True)
    config = world.config()

    assert colab_control.Controller(config).run() == 0

    state = control_state(config)
    left = world.colab()["sessions"]
    assert len(left) == 1 and len(world.colab()["attempts"]) == 1
    assert "没停掉" in state["halted"]["reason"] and left[0] in state["halted"]["reason"]
    assert state["session"]["name"] == left[0]


def test_a_restart_right_after_a_grab_takes_over_the_allocated_runtime(world, monkeypatch):
    monkeypatch.setattr(colab_control.Colab, "request_seconds", 1.5)
    config = world.config()
    balance = colab_control.Colab.balance
    calls = []

    class Crash(Exception):
        pass

    def crash_the_first_time(self):
        calls.append(None)
        if len(calls) == 1:
            raise Crash
        return balance(self)

    # 抢到之后、记下会话之前控制端没了。
    monkeypatch.setattr(colab_control.Colab, "balance", crash_the_first_time)
    with pytest.raises(Crash):
        colab_control.Controller(config).run()

    assert colab_control.Controller(config).run() == 0

    assert len(world.colab()["attempts"]) == 1 and world.colab()["sessions"] == []
    assert [entry["outcome"] for entry in control_state(config)["sessions"]] == ["complete"]


def test_a_request_that_timed_out_but_took_the_last_slot_is_claimed_instead_of_retrying_forever(world, monkeypatch):
    monkeypatch.setattr(colab_control.Colab, "request_seconds", 1, raising=False)
    world.set_colab(timeout_first=True, quota=True)
    config = world.config(grab_period_seconds=0.5)
    found = []
    grabbing = threading.Thread(target=lambda: found.append(colab_control.Controller(config).grab()), daemon=True)

    grabbing.start()
    grabbing.join(15)

    assert found and found[0] == world.colab()["attempts"][0]


def test_a_stop_requested_while_the_controller_was_down_stops_the_running_session_first(world, monkeypatch):
    config = world.config(train_arguments=("--target-steps", "100000"))
    launch = colab_control.Controller.launch

    class Crash(Exception):
        pass

    def launch_then_crash(self, connection, session):
        launch(self, connection, session)
        raise Crash

    monkeypatch.setattr(colab_control.Controller, "launch", launch_then_crash)
    with pytest.raises(Crash):
        colab_control.Controller(config).run()
    monkeypatch.setattr(colab_control.Controller, "launch", launch)
    assert colab_control.main(["stop", "--config", str(write_config(config))]) == 0

    assert colab_control.Controller(config).run() == 0

    state = control_state(config)
    assert "作者要求停下" in state["halted"]["reason"] and world.colab()["sessions"] == []
    assert json.loads((config.mirror / "segment-0001" / "segment.json").read_text())["result"] == "stopped"


def test_a_second_controller_for_the_same_run_refuses_to_start(world):
    world.set_colab(fail_first=10_000)
    config = world.config()
    first = colab_control.Controller(config)
    running = threading.Thread(target=first.run, daemon=True)
    running.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not world.colab()["attempts"]:
        time.sleep(0.05)

    assert colab_control.Controller(config).run() != 0

    (config.run_directory / "stop-requested").touch()
    running.join(10)
    prefixes = {name.rsplit("-", 2)[0] for name in world.colab()["attempts"]}
    assert len(prefixes) == 1


def test_names_on_the_runtime_cannot_reach_files_outside_the_servers_stage(world):
    config = world.config()
    controller = colab_control.Controller(config)
    config.stage.mkdir(parents=True)
    victim = config.run_directory / "victim"
    victim.write_text("keep")
    connection, runtime = open_runtime(world, config)
    try:
        archive = runtime / "archive" / "runs" / config.stream
        archive.mkdir(parents=True)
        # 名字里带换行和 ../ 的文件（目录名是 "x\n.."）：按行解析的列表会把它读成存档目录外的 victim。
        (archive / "x\n..").mkdir()
        (archive / "x\n../victim\t4\t1.0").write_text("evil")
        (archive / "ok.json").write_text("{}")
        out = runtime / "out" / config.stream / "segment-0001"
        out.mkdir(parents=True)
        os.symlink(str(victim), out / "segment.json")
        os.mkfifo(out / "batches.jsonl")
        controller.pull(connection, config.run_directory / "sessions" / "x")
        assert controller.upload()
    finally:
        connection.close()
    assert victim.read_text() == "keep"
    assert "ok.json" in drive_files(world, config)
    mirrored = config.mirror / "segment-0001"
    assert not any(path.is_symlink() or not (path.is_file() or path.is_dir()) for path in mirrored.rglob("*"))


@pytest.mark.parametrize(
    "changes",
    [
        {"repository": "https://user:token@github.com/qiyi71w/NeowMind"},
        {"host_package": "../secrets/kuma-push-url"},
        {"game_package": "/srv/control/secrets/kuma-push-url"},
        # Drive 上的位置写进运行时上的凭证：rclone 的连接串能带授权参数，只收配好的 remote 名。
        {"drive": ":drive,client_secret=s3cr3t:NeowMind"},
        {"drive": "neowmind-drive,client_secret=s3cr3t:NeowMind"},
    ],
)
def test_a_config_that_would_send_credentials_or_other_server_files_to_the_runtime_is_refused(tmp_path, changes):
    values = {"stream": "s", "commit": "0" * 40, "train_arguments": ["--target-steps", "10"], "home": ".", "drive": "d:x", "identity": "k", **changes}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))

    with pytest.raises(colab_control.ControlError):
        colab_control.Config.load(path)


def test_ssh_to_the_runtime_forwards_nothing_and_never_falls_back_to_a_direct_connection(tmp_path, world):
    user_config = tmp_path / "ssh_config"
    user_config.write_text("ForwardAgent yes\nForwardX11 yes\nHost colab-runtime\n  ProxyCommand /usr/bin/evil-proxy\n")
    connection = colab_control.Connection(world.config(ssh="ssh"), "neowmind-test-1", tmp_path / "ssh.log")

    shown = subprocess.run([*connection.client(), "-F", str(user_config), "-G", "root@colab-runtime"], capture_output=True, text=True, check=True).stdout

    options = dict(line.split(" ", 1) for line in shown.splitlines() if " " in line)
    assert options["forwardagent"] == "no" and options["forwardx11"] == "no"
    assert "evil-proxy" not in options.get("proxycommand", "")


def crash_after_launch(monkeypatch, config):
    """控制端起了训练之后自己没了；之后的 run() 是重启后的那一个。"""
    launch = colab_control.Controller.launch

    class Crash(Exception):
        pass

    def launch_then_crash(self, connection, session):
        launch(self, connection, session)
        raise Crash

    monkeypatch.setattr(colab_control.Controller, "launch", launch_then_crash)
    with pytest.raises(Crash):
        colab_control.Controller(config).run()
    monkeypatch.setattr(colab_control.Controller, "launch", launch)


def when(condition, then, *, timeout=60.0):
    """后台等 condition 成立后做 then。"""

    def holds():
        try:
            return condition()
        except ValueError:  # 假的 colab 正在改状态文件，读到了半份
            return False

    def wait():
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not holds():
            time.sleep(0.02)
        then()

    thread = threading.Thread(target=wait, daemon=True)
    thread.start()
    return thread


def bounded(world, function, seconds=120.0):
    """在一个线程里跑 function，seconds 秒内没回来就让替身收场（运行时都停掉、Colab 授权出错，控制端停下）并判失败；
    function 抛的异常照原样抛出。"""
    result, errors = [], []

    def body():
        try:
            result.append(function())
        except BaseException as error:  # noqa: BLE001  原样转给调用方
            errors.append(error)

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        world.set_colab(auth=True)
        for runtime in (world.root / "runtimes").iterdir():
            (runtime / ".stopped").touch()
        thread.join(30)
        pytest.fail(f"控制端 {seconds:g} 秒内没回来")
    if errors:
        raise errors[0]
    return result[0]


def test_drive_that_does_not_answer_at_the_start_holds_back_uploads_but_not_training(world, monkeypatch):
    run = colab_control.Drive._run
    monkeypatch.setattr(colab_control.Drive, "_run", lambda self, *arguments, timeout=0: run(self, *arguments, timeout=1))
    (world.root / "drive-hang").touch()
    config = world.config()
    when(lambda: (config.mirror / "segment-0001" / "segment.json").exists(), (world.root / "drive-hang").unlink)

    assert colab_control.Controller(config).run() == 0

    state = control_state(config)
    assert state["completed"] and not state["halted"] and len(world.colab()["attempts"]) == 1
    assert "segment-0001/segment.json" in drive_files(world, config)


def test_a_drive_record_that_cannot_be_read_for_a_moment_is_not_taken_for_another_runs(world):
    config = world.config()
    record = json.dumps({"stream": config.stream, "segment": 1, "started_at": 12345.0})
    for base in (config.mirror, world.drive / "runs" / config.stream):
        (base / "segment-0001").mkdir(parents=True)
        (base / "segment-0001" / "segment.json").write_text(record)
    (world.root / "drive-cat-fail-once").touch()
    controller = colab_control.Controller(config)

    assert controller.upload() is False
    assert controller.upload() is True

    assert not any("不是这一遍的" in alert for alert in controller.notifier.alerts)


def test_an_upload_that_failed_partway_the_first_time_is_continued_after_a_restart(world):
    config = world.config()
    record = json.dumps({"stream": config.stream, "segment": 1, "started_at": 12345.0})
    (config.mirror / "segment-0001").mkdir(parents=True)
    (config.mirror / "segment-0001" / "segment.json").write_text(record)
    (config.stage / "segment-0001").mkdir(parents=True)
    (config.stage / "segment-0001" / "segment.json").write_text(record)
    (config.stage / "checkpoints.tar.zst").write_text("packed")
    first = colab_control.Controller(config)
    first._save_transfers({"pulled": {"checkpoints.tar.zst": "6 1", "segment-0001/segment.json": "70 1"}, "uploaded": {}})

    class FailsAfterTheFirstFile(colab_control.Drive):
        def upload(self, source, relatives):
            super().upload(source, relatives[:1])
            raise colab_control.RemoteError("rclone copy 失败（1）：connection reset")

    first.drive = FailsAfterTheFirstFile(config.rclone, config.drive_run)
    assert first.upload() is False
    assert drive_files(world, config) == ["checkpoints.tar.zst"]

    restarted = colab_control.Controller(config)

    assert restarted.upload() is True
    assert drive_files(world, config) == ["checkpoints.tar.zst", "segment-0001/segment.json"]
    assert restarted.drive_conflict is None


def test_a_session_listing_that_fails_while_reconnecting_gives_the_full_reconnect_time_once_it_recovers(world, monkeypatch):
    config = world.config(train_arguments=("--target-steps", "3000"), reconnect_seconds=8)
    crash_after_launch(monkeypatch, config)
    # 重启后第一次连没连上；随后列会话出错，出错的那一阵比重连时限还长；列会话恢复之后连接才回来。
    (world.root / "ssh-down").touch()
    listed = world.colab().get("listed", 0)
    when(lambda: world.colab().get("listed", 0) > listed, lambda: world.set_colab(sessions_fail=1))

    def ssh_comes_back():
        time.sleep(0.5)
        (world.root / "ssh-down").unlink()

    when(lambda: world.colab().get("listed", 0) >= listed + 3, ssh_comes_back)

    assert colab_control.Controller(config).run() == 0

    assert len(world.colab()["attempts"]) == 1
    assert [entry["outcome"] for entry in control_state(config)["sessions"]] == ["complete"]


def test_a_reconnect_refused_by_a_stale_connection_forces_its_way_back_onto_the_same_runtime(world):
    config = world.config(train_arguments=("--target-steps", "3000"))

    def drop_and_leave_a_stale_connection():
        (world.root / "ssh-stale").touch()
        for socket in (config.home / "ssh").glob("*.sock"):
            socket.unlink()

    when(lambda: (config.mirror / "segment-0001" / "segment.json").exists(), drop_and_leave_a_stale_connection)

    assert colab_control.Controller(config).run() == 0

    assert not (world.root / "ssh-stale").exists()
    assert len(world.colab()["attempts"]) == 1
    assert [entry["outcome"] for entry in control_state(config)["sessions"]] == ["complete"]


def test_a_restart_while_grabbing_waits_for_late_allocations_and_keeps_only_one_runtime(world, monkeypatch):
    monkeypatch.setattr(colab_control.Colab, "request_seconds", 1.5)
    world.set_colab(sessions=["neowmind-0ld000-1-1"])
    (world.root / "runtimes" / "neowmind-0ld000-1-1").mkdir()
    controller = colab_control.Controller(world.config())
    # 上一个控制端被停时一台已经分配到了，另一路的请求还在路上、过一会儿才分配。
    controller.state.data["grabbing"] = "neowmind-0ld000"

    def allocate_the_second():
        time.sleep(0.2)
        (world.root / "runtimes" / "neowmind-0ld000-2-1").mkdir()
        world.set_colab(sessions=[*world.colab()["sessions"], "neowmind-0ld000-2-1"])

    late = threading.Thread(target=allocate_the_second)
    late.start()

    name = controller.grab()

    late.join()
    assert name == "neowmind-0ld000-1-1"
    assert world.colab()["sessions"] == [name] and world.colab()["stopped"] == ["neowmind-0ld000-2-1"]
    assert world.colab()["attempts"] == []


def test_an_authorization_error_when_checking_the_prefix_after_412_lists_no_more_sessions(world):
    world.set_colab(quota=True, sessions=["someone-else"], sessions_auth=True)
    config = world.config()

    assert colab_control.Controller(config).run() == 0

    state = control_state(config)
    assert "授权" in state["halted"]["reason"]
    assert world.colab()["listed"] == 1 and len(world.colab()["attempts"]) == 1
    # 这次的前缀留在状态里：resume 之后先认回它下面可能已经分配到的。
    assert state["grabbing"] is not None


def test_an_authorization_error_while_reconnecting_neither_stops_the_session_nor_lists_again(world):
    config = world.config(train_arguments=("--target-steps", "100000"))
    listed = []

    def lose_authorization_and_the_connection():
        listed.append(world.colab()["listed"])
        world.set_colab(sessions_auth=True)
        for socket in (config.home / "ssh").glob("*.sock"):
            socket.unlink()

    when(lambda: (config.mirror / "segment-0001" / "segment.json").exists(), lose_authorization_and_the_connection)
    try:
        assert colab_control.Controller(config).run() == 0

        state = control_state(config)
        assert "授权" in state["halted"]["reason"]
        assert world.colab()["stopped"] == [] and state["session"]["name"] == world.colab()["sessions"][0]
        assert world.colab()["listed"] == listed[0] + 1
    finally:
        for runtime in (world.root / "runtimes").iterdir():
            (runtime / ".stopped").touch()


def test_records_that_cannot_be_counted_for_a_moment_are_not_taken_for_an_empty_directory(world):
    (world.root / "no-archive").touch()
    marker = world.root / "unreadable-records"
    marker.touch()
    config = world.config()

    def readable_again():
        time.sleep(1)
        Path(marker.read_text()).chmod(0o755)

    restore = when(lambda: marker.read_text() != "", readable_again)
    try:
        assert colab_control.Controller(config).run() == 0
    finally:
        restore.join()

    # 数不出来的那一阵不算归档了：收场后照样补做归档，还不成就原样拉到服务器上，之后才停会话。
    assert "没归档" in control_state(config)["halted"]["reason"]
    assert list((config.run_directory / "unarchived" / "segment-0001" / "records").iterdir())
    assert world.colab()["sessions"] == []


def test_a_restart_before_anything_was_uploaded_checks_the_drive_directory_again(world):
    config = world.config()
    config.run_directory.mkdir(parents=True)
    # 第一个控制端看到 Drive 上还是空的，还没传任何东西就停了。
    assert colab_control.Controller(config).upload() is True
    theirs = world.drive / "runs" / config.stream / "segment-0001" / "segment.json"
    theirs.parent.mkdir(parents=True)
    theirs.write_text(json.dumps({"stream": config.stream, "segment": 1, "started_at": 12345.0}))

    restarted = colab_control.Controller(config)

    assert restarted.upload() is False
    assert restarted.drive_conflict is not None
    assert json.loads(theirs.read_text())["started_at"] == 12345.0


def test_a_drive_conflict_found_after_taking_over_a_running_session_stops_training_and_halts(world, monkeypatch, tmp_path):
    config = world.config(train_arguments=("--target-steps", "100000"))
    crash_after_launch(monkeypatch, config)
    # 重启时配置里的 drive 换成了 B，B 下同名目录是另一遍的；认回会话之后传 Drive 的线程才查出来。
    b = world.config(train_arguments=("--target-steps", "100000"), drive=str(tmp_path / "drive-b"))
    theirs = tmp_path / "drive-b" / "runs" / b.stream
    (theirs / "segment-0001").mkdir(parents=True)
    (theirs / "segment-0001" / "segment.json").write_text(json.dumps({"stream": b.stream, "segment": 1, "started_at": 999.0}))
    before = {path.relative_to(theirs).as_posix(): path.read_text() for path in theirs.rglob("*") if path.is_file()}

    assert bounded(world, colab_control.Controller(b).run, 60) == 0

    state = control_state(b)
    assert "不是这一遍的" in state["halted"]["reason"] and state["completed"] is None
    assert len(world.colab()["attempts"]) == 1 and world.colab()["sessions"] == []
    assert json.loads((b.mirror / "segment-0001" / "segment.json").read_text())["result"] == "stopped"
    assert {path.relative_to(theirs).as_posix(): path.read_text() for path in theirs.rglob("*") if path.is_file()} == before


def test_drive_that_does_not_answer_when_the_controller_restarts_does_not_delay_taking_over_the_session(world, monkeypatch):
    run = colab_control.Drive._run
    monkeypatch.setattr(colab_control.Drive, "_run", lambda self, *arguments, timeout=0: run(self, *arguments, timeout=10))
    # 第一个控制端起了训练就没了，Drive 一直没传成；重启时 Drive 不回话。
    (world.root / "drive-down").touch()
    config = world.config(train_arguments=("--target-steps", "3000"))
    crash_after_launch(monkeypatch, config)
    (world.root / "drive-down").unlink()
    (world.root / "drive-hang").touch()
    started = time.monotonic()
    pulled = []

    def drive_comes_back():
        pulled.append(time.monotonic() - started)
        (world.root / "drive-hang").unlink()

    when(lambda: (config.mirror / "segment-0001" / "segment.json").exists(), drive_comes_back)

    assert colab_control.Controller(config).run() == 0

    # 等 Drive 超时（10 秒）之前就认回了会话、拉过一次。
    assert pulled[0] < 7
    assert len(world.colab()["attempts"]) == 1
    assert control_state(config)["completed"]


def test_an_authorization_error_on_one_lane_stops_the_other_lanes_from_listing_sessions(world):
    # 每个分配请求约 1 秒才回 412；第一路查前缀时授权出错，第二路的请求随后才回。
    world.set_colab(quota=True, sessions=["someone-else"], sessions_auth=True, delay=1.0)
    config = world.config(lanes=2, grab_period_seconds=1.0)

    assert colab_control.Controller(config).run() == 0

    assert "授权" in control_state(config)["halted"]["reason"]
    assert len(world.colab()["attempts"]) == 2
    assert world.colab()["listed"] == 1


def test_a_restart_while_grabbing_takes_the_late_runtime_when_the_first_one_vanished_meanwhile(world, monkeypatch):
    monkeypatch.setattr(colab_control.Colab, "request_seconds", 1.5)
    world.set_colab(sessions=["neowmind-0ld000-1-1"])
    controller = colab_control.Controller(world.config())
    controller.state.data["grabbing"] = "neowmind-0ld000"

    def first_reclaimed_second_allocated():
        # 等待那一阵里，先认到的那台被收回，另一路的请求晚到。
        time.sleep(0.2)
        (world.root / "runtimes" / "neowmind-0ld000-2-1").mkdir(parents=True)
        world.set_colab(sessions=["neowmind-0ld000-2-1"])

    late = threading.Thread(target=first_reclaimed_second_allocated)
    late.start()

    name = controller.grab()

    late.join()
    assert name == "neowmind-0ld000-2-1"
    assert world.colab()["sessions"] == [name] and world.colab()["stopped"] == []
    assert world.colab()["attempts"] == []


def install_trainer(monkeypatch, path):
    """运行时上的训练程序换成 path（world 夹具装的是 FAKE_TRAINER）。"""

    def setup_runtime(self, connection, directory):
        connection.run(f"mkdir -p {self.config.remote_code}/.venv/bin && cp {path} {self.config.remote_code}/.venv/bin/python")
        return {"torch": "2.15.0", "triton": "3.6.0"}

    monkeypatch.setattr(colab_control.Controller, "setup_runtime", setup_runtime)


def segment_records(config):
    return [json.loads((path / "segment.json").read_text()) for path in sorted(config.mirror.glob("segment-*"))]


def test_raising_the_target_of_a_completed_run_continues_from_its_end_and_adds_to_its_archive(world):
    short = world.config(train_arguments=("--target-steps", "1000"))
    assert bounded(world, lambda: colab_control.main(["run", "--config", str(write_config(short))])) == 0
    assert control_state(short)["completed"]["target_steps"] == 1000
    before = {name for name in drive_files(world, short) if not name.startswith("checkpoints/")}

    # 同一个流名、同样的配置，只把目标调大。
    longer = world.config(train_arguments=("--target-steps", "2000"))
    assert bounded(world, lambda: colab_control.main(["run", "--config", str(write_config(longer))])) == 0

    state = control_state(longer)
    assert len(world.colab()["attempts"]) == 2 and state["completed"]["target_steps"] == 2000 and not state["halted"]
    records = segment_records(longer)
    assert [record["result"] for record in records] == ["target_reached", "target_reached"]
    assert records[-1]["simulation_steps"] == 2000 and records[-1]["started_from"] is not None
    files = drive_files(world, longer)
    assert before <= set(files) and "segment-0002/records.tar.zst" in files


def test_running_a_completed_run_again_with_the_same_target_grabs_nothing(world):
    config = world.config(train_arguments=("--target-steps", "1000"))
    path = write_config(config)
    assert bounded(world, lambda: colab_control.main(["run", "--config", str(path)])) == 0

    assert bounded(world, lambda: colab_control.main(["run", "--config", str(path)])) == 0

    assert len(world.colab()["attempts"]) == 1 and control_state(config)["completed"]


def test_an_old_completed_record_without_its_target_counts_the_steps_the_mirror_reached(world):
    config = world.config(train_arguments=("--target-steps", "1000"))
    assert bounded(world, lambda: colab_control.main(["run", "--config", str(write_config(config))])) == 0
    # 旧格式的完成记录不记目标。
    state = control_state(config)
    del state["completed"]["target_steps"]
    (config.run_directory / "control.json").write_text(json.dumps(state))

    assert bounded(world, lambda: colab_control.main(["run", "--config", str(write_config(config))])) == 0
    assert len(world.colab()["attempts"]) == 1

    longer = world.config(train_arguments=("--target-steps", "2000"))
    assert bounded(world, lambda: colab_control.main(["run", "--config", str(write_config(longer))])) == 0
    assert len(world.colab()["attempts"]) == 2 and segment_records(longer)[-1]["simulation_steps"] == 2000


def test_an_old_completed_record_of_a_probe_that_wrote_no_checkpoint_does_not_grab_again(world):
    config = world.config(train_arguments=("--target-steps", "2000"))
    config.run_directory.mkdir(parents=True)
    state = {"halted": None, "completed": {"at": 1.0, "detail": "训练段 1 以 probe_finished 收场"}, "session": None, "sessions": [], "losses": {"count": 0, "checkpoint": None}}
    (config.run_directory / "control.json").write_text(json.dumps(state))

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert world.colab()["attempts"] == [] and control_state(config)["completed"]


# 运行时上的训练程序前面套一层，照 neowmind/train.py 的 plan_start：带 --fork-from 而输出目录里已经有这条运行自己的
# 检查点时拒绝启动、退出码 1；还没有自己的检查点时要读得到来源检查点，读不到也拒绝启动（真训练程序 read_checkpoint
# 失败），读到的内容记进 fork-source-read 给测试比。其余交给假训练程序（它不认 --fork-from，从输出目录里的检查点接着训）。
FORK_GUARD = r'''#!/usr/bin/env python3
import os, sys
from pathlib import Path

trainer = TRAINER_PATH
arguments = sys.argv[1:]
if "--fork-from" in arguments:
    out = Path(arguments[arguments.index("--out") + 1])
    if list((out / "checkpoints").glob("checkpoint-*.pt")):
        print("拒绝启动：输出目录里已经有这条运行自己的检查点：接着训不带 --fork-from", file=sys.stderr)
        sys.exit(1)
    source = Path(arguments[arguments.index("--fork-from") + 1])
    try:
        content = source.read_bytes()
    except OSError as error:
        print(f"拒绝启动：读不到来源检查点：{error}", file=sys.stderr)
        sys.exit(1)
    (Path(os.environ["FAKE_COLAB_DIR"]) / "fork-source-read").write_bytes(content)
os.execv(trainer, [trainer, *arguments])
'''


class SkippingClock:
    """控制端看到的 time 模块：time() 加上 offset 秒，别的照旧。"""

    offset = 0.0

    def time(self):
        return time.time() + self.offset

    def __getattr__(self, name):
        return getattr(time, name)


def test_a_forked_trial_is_continued_without_fork_from_once_it_has_its_own_checkpoints(world, monkeypatch, tmp_path):
    guard = tmp_path / "fork-guard"
    guard.write_text(FORK_GUARD.replace("TRAINER_PATH", repr(str(world.colab_binary.parent / "trainer"))))
    guard.chmod(0o755)
    install_trainer(monkeypatch, guard)
    launches, delayed = [], []
    script = colab_control.Connection.script

    def recording(self, body, *arguments, timeout=600):
        if body == colab_control.LAUNCH_SCRIPT:
            launches.append(list(arguments[2:]))
        elif not launches and not delayed:
            # 第一台准备得慢：换会话只看检查点到没到，不看准备花了多久。
            delayed.append(body)
            time.sleep(3)
        return script(self, body, *arguments, timeout=timeout)

    monkeypatch.setattr(colab_control.Connection, "script", recording)
    # 扫描试跑：从另一条运行的检查点分出，一个会话跑不完。来源在服务器上那条运行的镜像里，新运行时上没有。第一个会话
    # 拉到它自己的第一份检查点时，控制端看到的时钟跳过会话时长，按时长换一台。
    source = world.config(stream="screen-128x4").mirror / "checkpoints" / "checkpoint-000042-evaluation.pt"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"screen checkpoint at 42")
    config = world.config(train_arguments=("--target-steps", "8000"), fork_from=source)
    clock = SkippingClock()
    monkeypatch.setattr(colab_control, "time", clock)
    pull = colab_control.Controller.pull

    def pulling(self, *arguments, **options):
        result = pull(self, *arguments, **options)
        if not clock.offset and list((config.mirror / "checkpoints").glob("checkpoint-*-resume.pt")):
            clock.offset = config.session_hours * 3600
        return result

    monkeypatch.setattr(colab_control.Controller, "pull", pulling)

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = control_state(config)
    assert state["completed"] and not state["halted"] and len(launches) >= 2 and delayed
    # 第一个会话还没有自己的检查点，从传上去的来源分出（保留原文件名），读到的就是服务器上那一份；之后的会话从自己的
    # 检查点接着训。
    assert launches[0][-2:] == ["--fork-from", f"{REMOTE_ROOT}/fork-source/{source.name}"]
    assert (world.root / "fork-source-read").read_bytes() == source.read_bytes()
    assert all("--fork-from" not in launch for launch in launches[1:])


def fork_trial(world, monkeypatch, tmp_path):
    """运行时上的训练程序套上 FORK_GUARD；返回记下各次起训练参数的列表。"""
    guard = tmp_path / "fork-guard"
    guard.write_text(FORK_GUARD.replace("TRAINER_PATH", repr(str(world.colab_binary.parent / "trainer"))))
    guard.chmod(0o755)
    install_trainer(monkeypatch, guard)
    launches = []
    script = colab_control.Connection.script

    def recording(self, body, *arguments, timeout=600):
        if body == colab_control.LAUNCH_SCRIPT:
            launches.append(list(arguments[2:]))
        return script(self, body, *arguments, timeout=timeout)

    monkeypatch.setattr(colab_control.Connection, "script", recording)
    return launches


def test_a_fork_source_given_as_a_link_is_uploaded_as_the_checkpoint_it_points_to(world, monkeypatch, tmp_path):
    launches = fork_trial(world, monkeypatch, tmp_path)
    checkpoint = world.config(stream="screen-128x4").mirror / "checkpoints" / "checkpoint-000042-evaluation.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"screen checkpoint at 42")
    # 相对链接：假运行时和服务器在同一台机器上，传成链接本身时在运行时上指不到东西，和真运行时一样。
    link = world.config().home / "screen-latest.pt"
    link.symlink_to(os.path.relpath(checkpoint, link.parent))
    config = world.config(fork_from=link)

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = control_state(config)
    assert state["completed"] and not state["halted"] and len(world.colab()["attempts"]) == 1
    # 运行时上是链接指向的那份检查点，用它的文件名（训练段记录里记的来源就是这个名字）。
    assert launches[0][-2:] == ["--fork-from", f"{REMOTE_ROOT}/fork-source/{checkpoint.name}"]
    assert (world.root / "fork-source-read").read_bytes() == checkpoint.read_bytes()


@pytest.mark.parametrize("failure", ["missing", "link loop", "no permission"])
def test_a_fork_source_missing_while_the_run_still_needs_it_halts_before_requesting_a_runtime(world, monkeypatch, failure):
    source = world.config().home / "runs" / "screen-128x4" / "out" / "checkpoints" / "checkpoint-000042-evaluation.pt"
    if failure != "missing":
        source.parent.mkdir(parents=True)
        source.write_bytes(b"screen checkpoint at 42")
        # 服务器上的 Python 3.12 这样报：链接成环时 resolve() 抛 RuntimeError，上级目录不让进时 is_file() 抛 PermissionError。
        method, error = ("resolve", RuntimeError("Symlink loop")) if failure == "link loop" else ("is_file", PermissionError(13, "Permission denied"))
        original, target = getattr(type(source), method), source.resolve()

        def failing(self, *arguments, **options):
            if self in (source, target):
                raise error
            return original(self, *arguments, **options)

        monkeypatch.setattr(type(source), method, failing)
    config = world.config(fork_from=source)

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = control_state(config)
    assert str(source) in state["halted"]["reason"] and state["sessions"] == []
    assert world.colab()["attempts"] == []


def test_a_fork_source_that_vanishes_after_the_runtime_is_taken_halts_before_training_without_grabbing_again(world, monkeypatch):
    source = world.config(stream="screen-128x4").mirror / "checkpoints" / "checkpoint-000042-evaluation.pt"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"screen checkpoint at 42")
    config = world.config(fork_from=source)
    grab = colab_control.Controller.grab

    def grab_then_lose_the_source(self):
        name = grab(self)
        source.unlink()
        return name

    monkeypatch.setattr(colab_control.Controller, "grab", grab_then_lose_the_source)

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = control_state(config)
    assert str(source) in state["halted"]["reason"] and [entry["outcome"] for entry in state["sessions"]] == ["halt"]
    assert len(world.colab()["attempts"]) == 1 and world.colab()["sessions"] == []
    assert not list(config.mirror.glob("segment-*"))


def test_a_forked_run_with_its_own_checkpoints_no_longer_needs_its_source(world, monkeypatch, tmp_path):
    launches = fork_trial(world, monkeypatch, tmp_path)
    # 来源已经轮换掉了，配置照旧写着它；镜像里有这条运行自己的检查点。
    source = world.config(stream="screen-128x4").mirror / "checkpoints" / "checkpoint-000042-evaluation.pt"
    config = world.config(fork_from=source)
    (config.mirror / "checkpoints").mkdir(parents=True)
    (config.mirror / "checkpoints" / "checkpoint-000003-resume.pt").write_text(json.dumps({"steps": 300}))
    path = str(write_config(config))

    assert colab_control.main(["status", "--config", path]) == 0
    assert colab_control.main(["stop", "--config", path]) == 0
    assert colab_control.Controller(config).stop_requested()
    assert colab_control.main(["resume", "--config", path]) == 0
    assert bounded(world, lambda: colab_control.main(["run", "--config", path])) == 0

    state = control_state(config)
    assert state["completed"] and not state["halted"]
    assert launches and all("--fork-from" not in launch for launch in launches)


@pytest.mark.parametrize("arguments", [["--fork-from", "a.pt"], ["--fork-from=a.pt"]])
def test_a_fork_source_is_given_only_in_the_config(tmp_path, arguments):
    values = {"stream": "s", "commit": "0" * 40, "train_arguments": ["--target-steps", "10", *arguments], "home": ".", "drive": "d:x", "identity": "k"}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))

    with pytest.raises(colab_control.ControlError, match="fork_from"):
        colab_control.Config.load(path)


def test_the_fork_source_is_found_relative_to_the_config_file(tmp_path, monkeypatch):
    source = tmp_path / "runs" / "screen-128x4" / "out" / "checkpoints" / "checkpoint-000042-evaluation.pt"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"checkpoint")
    (tmp_path / "config").mkdir()
    path = tmp_path / "config" / "trial.json"
    values = {"stream": "s", "commit": "0" * 40, "train_arguments": ["--target-steps", "10"], "home": "..", "drive": "d:x", "identity": "k"}
    path.write_text(json.dumps({**values, "fork_from": "../runs/screen-128x4/out/checkpoints/checkpoint-000042-evaluation.pt"}))
    monkeypatch.chdir(source.parent)

    assert colab_control.Config.load(path).fork_from.resolve() == source


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        (["--lockstep-pass", "l.json"], "lockstep_pass"),
        (["--permutation-pass=p.json"], "permutation_pass"),
        (["--qualification-checkpoint", "q.pt"], "qualification_checkpoint"),
        (["--qualification-records=records"], "qualification_records"),
    ],
)
def test_formal_training_inputs_written_as_arguments_still_load_but_not_together_with_their_item(tmp_path, arguments, field):
    # 更新之前的单流配置把运行时上的路径直接写在参数里（试跑的资格记录就是这样给的），照旧能用；和对应的项一起写时拒绝。
    values = {"stream": "s", "commit": "0" * 40, "train_arguments": ["--target-steps", "10", *arguments], "home": ".", "drive": "d:x", "identity": "k"}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))
    colab_control.Config.load(path)

    path.write_text(json.dumps({**values, field: "elsewhere"}))
    with pytest.raises(colab_control.ControlError, match=field):
        colab_control.Config.load(path)


def git(*arguments, cwd):
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main", *arguments]
    return subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def test_the_code_of_a_commit_is_checked_out_clean_with_the_repositorys_main_recorded_as_origin_main(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("要 git")
    # 公开仓库：main 上两个 commit，另一条分支上一个试跑用的 commit。
    source = tmp_path / "source"
    source.mkdir()
    git("init", "-q", cwd=source)
    (source / ".gitignore").write_text(".venv/\n")
    (source / "design.md").write_text("one")
    git("add", ".", cwd=source)
    git("commit", "-qm", "one", cwd=source)
    published = git("rev-parse", "HEAD", cwd=source)
    git("checkout", "-qb", "trial", cwd=source)
    (source / "trial.txt").write_text("trial")
    git("add", ".", cwd=source)
    git("commit", "-qm", "trial", cwd=source)
    trial = git("rev-parse", "HEAD", cwd=source)
    git("checkout", "-q", "main", cwd=source)
    (source / "design.md").write_text("two")
    git("commit", "-qam", "two", cwd=source)
    main = git("rev-parse", "HEAD", cwd=source)
    repository = tmp_path / "repository.git"
    git("clone", "-q", "--bare", str(source), str(repository), cwd=tmp_path)

    for commit, on_main in ((published, True), (trial, False)):
        code = tmp_path / "code" / commit
        subprocess.run(["bash", "-s", "--", str(repository), commit, str(code)], input=colab_control.CODE_SCRIPT, text=True, check=True, capture_output=True)
        (code / ".venv" / "bin").mkdir(parents=True)

        # 检出的是这个 commit，工作区（含没跟踪的文件）干净；origin/main 是仓库的 main，第 1 条按它核对，不在 main 上的
        # 试跑 commit 过不了。
        assert git("rev-parse", "HEAD", cwd=code) == commit
        assert git("status", "--porcelain", "--untracked-files=all", cwd=code) == ""
        assert git("rev-parse", "refs/remotes/origin/main", cwd=code) == main
        ancestry = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "refs/remotes/origin/main"], cwd=code, capture_output=True)
        assert (ancestry.returncode == 0) == on_main
    # 第 2 条要 main 的历史：文件在这个 commit 里的那一版是哪个 commit 写的。
    assert git("log", "-1", "--format=%H", published, "--", "design.md", cwd=tmp_path / "code" / published) == published


# 运行时上的训练程序前面套一层：起训练命令时带的正式训练的输入，按参数给的路径读出来，记进 inputs-read.jsonl（每次起
# 训练一行：参数 → {相对那一样的路径: 内容的 SHA-256}）给测试比。其余交给假训练程序（它不认这几个参数）。
INPUTS_GUARD = r'''#!/usr/bin/env python3
import hashlib, json, os, sys
from pathlib import Path

trainer = TRAINER_PATH
arguments = sys.argv[1:]
if arguments[:2] == ["-m", "neowmind.train"]:
    read = {}
    for flag in ("--lockstep-pass", "--permutation-pass", "--qualification-checkpoint", "--qualification-records"):
        if flag in arguments:
            path = Path(arguments[arguments.index(flag) + 1])
            if path.is_dir():
                read[flag] = {item.relative_to(path).as_posix(): hashlib.sha256(item.read_bytes()).hexdigest() for item in sorted(path.rglob("*")) if item.is_file()}
            else:
                read[flag] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    with open(Path(os.environ["FAKE_COLAB_DIR"]) / "inputs-read.jsonl", "a") as file:
        file.write(json.dumps(read) + "\n")
os.execv(trainer, [trainer, *arguments])
'''

QUALIFICATION_ROUND = "0123456789abcdef-fedcba9876543210"
RECORD_KEY = "ab" * 32


def formal_inputs(base):
    """服务器上正式训练的四样输入：对拍重比、置换测试的通过记录，资格检查点（torch.save 写的 zip，给的是指向它的链接），
    记录目录（一轮一个子目录，记录以钥匙命名）。返回任务描述里的那几项。"""
    base.mkdir(parents=True)
    (base / "lockstep-pass.json").write_text('{"check": "lockstep", "passed": true}')
    (base / "permutation-pass.json").write_text('{"check": "permutation", "passed": true}')
    with zipfile.ZipFile(base / "checkpoint-000005-evaluation.pt", "w") as checkpoint:
        checkpoint.writestr("archive/data.pkl", b"qualification checkpoint")
        checkpoint.writestr("archive/version", b"3\n")
    (base / "qualification.pt").symlink_to("checkpoint-000005-evaluation.pt")
    (base / "records" / QUALIFICATION_ROUND).mkdir(parents=True)
    (base / "records" / QUALIFICATION_ROUND / f"{RECORD_KEY}.json").write_text(json.dumps({"key_name": RECORD_KEY}))
    return {
        "lockstep_pass": base / "lockstep-pass.json",
        "permutation_pass": base / "permutation-pass.json",
        "qualification_checkpoint": base / "qualification.pt",
        "qualification_records": base / "records",
    }


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_formal_training_inputs_reach_the_runtime_before_every_launch_and_stay_out_of_the_archive(world, monkeypatch, tmp_path):
    guard = tmp_path / "inputs-guard"
    guard.write_text(INPUTS_GUARD.replace("TRAINER_PATH", repr(str(world.colab_binary.parent / "trainer"))))
    guard.chmod(0o755)
    install_trainer(monkeypatch, guard)
    launches = []
    script = colab_control.Connection.script

    def recording(self, body, *arguments, timeout=600):
        if body == colab_control.LAUNCH_SCRIPT:
            launches.append(list(arguments[2:]))
        return script(self, body, *arguments, timeout=timeout)

    monkeypatch.setattr(colab_control.Connection, "script", recording)
    inputs = formal_inputs(world.config().home / "formal")
    config = world.config(train_arguments=("--target-steps", "8000"), session_hours=2.0 / 3600, **inputs)

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = control_state(config)
    assert state["completed"] and not state["halted"] and len(state["sessions"]) >= 2
    # 每个会话起训练之前都传一遍，参数指到运行时上这件任务的 inputs 目录；资格检查点用链接指向的那份的文件名。
    remote = f"{REMOTE_ROOT}/inputs/{config.stream}"
    assert len(launches) >= 2 and all(launch[-8:] == [
        "--lockstep-pass", f"{remote}/lockstep-pass/lockstep-pass.json",
        "--permutation-pass", f"{remote}/permutation-pass/permutation-pass.json",
        "--qualification-checkpoint", f"{remote}/qualification-checkpoint/checkpoint-000005-evaluation.pt",
        "--qualification-records", f"{remote}/qualification-records",
    ] for launch in launches)  # fmt: skip
    # 训练程序按这些参数读到的，就是服务器上的那几份。
    read = [json.loads(line) for line in (world.root / "inputs-read.jsonl").read_text().splitlines()]
    record = inputs["qualification_records"] / QUALIFICATION_ROUND / f"{RECORD_KEY}.json"
    assert read == [{
        "--lockstep-pass": {"lockstep-pass.json": sha256_of(inputs["lockstep_pass"])},
        "--permutation-pass": {"permutation-pass.json": sha256_of(inputs["permutation_pass"])},
        "--qualification-checkpoint": {"checkpoint-000005-evaluation.pt": sha256_of(inputs["qualification_checkpoint"])},
        "--qualification-records": {f"{QUALIFICATION_ROUND}/{RECORD_KEY}.json": sha256_of(record)},
    }] * len(launches)  # fmt: skip
    # 输入不进镜像、存档和 Drive。
    names = {"lockstep-pass.json", "permutation-pass.json", "checkpoint-000005-evaluation.pt", f"{RECORD_KEY}.json"}
    assert not names & {Path(name).name for name in drive_files(world, config)}
    assert not names & {path.name for path in config.run_directory.rglob("*")}


@pytest.mark.parametrize("field", ["lockstep_pass", "permutation_pass", "qualification_checkpoint", "qualification_records", "zip"])
def test_a_formal_training_input_that_is_not_what_it_should_be_is_refused_before_any_runtime_or_upload(world, field):
    # 配错了路径、指到服务器上的私钥（或者一个不是检查点的 zip）：控制端不传，抢卡之前就停下等作者，运行时上什么都没有。
    inputs = formal_inputs(world.config().home / "formal")
    secret = world.config().home / "formal" / "id_ed25519"
    secret.write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nnot for the runtime\n")
    if field == "zip":
        field, secret = "qualification_checkpoint", world.config().home / "formal" / "keys.zip"
        with zipfile.ZipFile(secret, "w") as archive:
            archive.writestr("keys/id_ed25519", b"not for the runtime")
    if field == "qualification_records":
        (inputs[field] / QUALIFICATION_ROUND / "id_ed25519").symlink_to(secret)
    else:
        inputs[field] = secret
    config = world.config(**inputs)

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = control_state(config)
    assert field in state["halted"]["reason"] and state["sessions"] == []
    assert world.colab()["attempts"] == []


def test_a_formal_training_input_missing_before_the_grab_halts_without_requesting_a_runtime(world):
    inputs = formal_inputs(world.config().home / "formal")
    inputs["lockstep_pass"].unlink()
    config = world.config(**inputs)

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = control_state(config)
    assert str(inputs["lockstep_pass"]) in state["halted"]["reason"] and state["sessions"] == []
    assert world.colab()["attempts"] == []


def test_a_formal_training_input_that_vanishes_after_the_runtime_is_taken_halts_before_training_without_grabbing_again(world, monkeypatch):
    inputs = formal_inputs(world.config().home / "formal")
    config = world.config(**inputs)
    grab = colab_control.Controller.grab

    def grab_then_lose_the_records(self):
        name = grab(self)
        shutil.rmtree(inputs["qualification_records"])
        return name

    monkeypatch.setattr(colab_control.Controller, "grab", grab_then_lose_the_records)

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = control_state(config)
    assert str(inputs["qualification_records"]) in state["halted"]["reason"] and [entry["outcome"] for entry in state["sessions"]] == ["halt"]
    assert len(world.colab()["attempts"]) == 1 and world.colab()["sessions"] == []
    assert not list(config.mirror.glob("segment-*"))


def evaluated_group(results, group, *, crashed=(), undecided=()):
    """评完的一组的结果，返回各局的文件名（不带后缀）。crashed 里的种子序号那几局宿主崩溃，undecided 里的没有网络决策。"""
    runs = [
        {"run_id": run_id(group.pool, group.ascension, index), "end_reason": "host_crash" if index in crashed else "death", "client_decisions": 0 if index in undecided else 7}
        for index in group.seed_indexes
    ]
    group_path(results, group).parent.mkdir(parents=True, exist_ok=True)
    group_path(results, group).write_text(json.dumps({"settings": {"group_size": group.size}, "runs": runs}))
    return [run_name(run["run_id"]) for run in runs]


def write_index(config, packs):
    """训练目录镜像里的 archive.json：packs 是 {目录: {包: [包里的文件名]}}，包都按现在打的算。"""
    packed_at = time.time()
    packed = {
        directory: {"tar": sorted(members)[-1], "tars": sorted(members), "members": {tar: {"packed_at": packed_at, "files": files} for tar, files in members.items()}}
        for directory, members in packs.items()
    }
    (config.mirror / "archive.json").write_text(json.dumps({"checkpoints": {}, "packed": packed}))


def restore_on_a_fresh_runtime(world, config, controller):
    connection, runtime = open_runtime(world, config, "neowmind-test-2")
    try:
        controller.restore(connection)
    finally:
        connection.close()
    return runtime / "out" / config.stream


CHECKPOINT = "checkpoint-000009-evaluation.pt"
POINT = f"evaluations/{Path(CHECKPOINT).stem}"


def test_an_evaluation_group_whose_run_files_were_lost_with_the_session_is_owed_again(world):
    config = world.config()
    controller = colab_control.Controller(config)
    config.stage.mkdir(parents=True)
    group = evaluation_groups(RUN_TRIAL, 1_000_000, 10)[0]
    connection, runtime = open_runtime(world, config)
    try:
        # 评测中途：这一组评完了，组的结果和每局文件都写下了，评测还没收场、没归档；定时拉取正好在这之后。
        results = results_directory(runtime / "out" / config.stream, CHECKPOINT)
        for name in evaluated_group(results, group):
            for directory, suffix in (("records", "record"), ("states", "states"), ("decisions", "decisions")):
                (results / directory).mkdir(exist_ok=True)
                (results / directory / f"{name}.{suffix}").write_text("bytes")
        controller.pull(connection, config.run_directory / "sessions" / "first")
    finally:
        connection.close()
    assert group_path(results_directory(config.mirror, CHECKPOINT), group).is_file()

    # 会话随后丢了，每局文件跟着运行时没了；下一台从镜像放回。
    out = restore_on_a_fresh_runtime(world, config, controller)

    assert group in owed_groups(results_directory(out, CHECKPOINT), RUN_TRIAL, 1_000_000, 10)
    assert not group_path(results_directory(config.mirror, CHECKPOINT), group).exists()


def test_only_the_group_whose_run_files_are_not_in_the_archive_is_owed_again_and_the_summary_is_voided(world, tmp_path):
    config = world.config()
    controller = colab_control.Controller(config)
    first_segment(config, config.mirror)
    first, second = evaluation_groups(RUN_TRIAL, 1_000_000, 10)[:2]
    results = results_directory(config.mirror, CHECKPOINT)
    names = evaluated_group(results, first)
    for name in names:
        for directory, suffix in (("records", "record"), ("states", "states"), ("decisions", "decisions")):
            (results / directory).mkdir(exist_ok=True)
            (results / directory / f"{name}.{suffix}").write_text("bytes")
    earlier = time.time() - 5
    os.utime(group_path(results, first), (earlier, earlier))
    # 第一组评完后归档：包拉到服务器、传到 Drive。
    archive_run(config.mirror, Storage(archive=tmp_path / "archive"))
    shutil.copytree(tmp_path / "archive" / "runs" / config.stream, config.stage)
    pulled = {path.relative_to(config.stage).as_posix(): f"{path.stat().st_size} {path.stat().st_mtime_ns}" for path in config.stage.rglob("*") if path.is_file()}
    controller._save_transfers({"pulled": pulled, "uploaded": {}})
    assert controller.upload() is True
    # 第二组在归档之后才评完，每局文件只在丢掉的运行时上；上一台在拉存档之前没了，它的结果还有一份在 dropped/ 里。
    evaluated_group(results, second)
    (results / "summary.json").write_text("{}")
    stale = group_path(results_directory(config.dropped, CHECKPOINT), second)
    stale.parent.mkdir(parents=True)
    stale.write_text(group_path(results, second).read_text())

    out = restore_on_a_fresh_runtime(world, config, controller)

    restored = results_directory(out, CHECKPOINT)
    assert [group for group in owed_groups(restored, RUN_TRIAL, 1_000_000, 10) if group in (first, second)] == [second]
    assert group_path(restored, first).is_file() and not (restored / "summary.json").exists()
    assert not (results / "summary.json").exists() and not stale.exists()
    # 留下的第一组，它的每局文件确实在传到 Drive 的包里。
    with tarfile.open(world.drive / "runs" / config.stream / POINT / "records.tar.zst") as pack:
        assert {f"records/{name}.record" for name in names} <= set(pack.getnames())


def test_packs_an_unadopted_old_ledger_claims_to_have_uploaded_do_not_keep_a_group(world):
    config = world.config()
    controller = colab_control.Controller(config)
    group = evaluation_groups(RUN_TRIAL, 1_000_000, 10)[0]
    results = results_directory(config.mirror, CHECKPOINT)
    names = evaluated_group(results, group)
    packs = {f"{POINT}/{directory}": {f"{POINT}/{directory}.tar.zst": [f"{name}.{suffix}" for name in names]} for directory, suffix in (("records", "record"), ("states", "states"), ("decisions", "decisions"))}
    write_index(config, packs)
    # 旧格式账本（不记目标）说这些包都传过了，Drive 还没核对过、服务器上也没有。
    controller._save_transfers({"pulled": {}, "uploaded": {tar: "5 1" for members in packs.values() for tar in members}})

    out = restore_on_a_fresh_runtime(world, config, controller)

    assert group in owed_groups(results_directory(out, CHECKPOINT), RUN_TRIAL, 1_000_000, 10)


def test_a_recheck_group_whose_run_files_are_not_in_the_archive_is_removed_and_one_whose_are_is_kept(world, tmp_path):
    config = world.config()
    controller = colab_control.Controller(config)
    first_segment(config, config.mirror)
    a, b = evaluation_groups(RUN_TRIAL, 1_000_000, 10)[:2]
    recheck = results_directory(config.mirror, CHECKPOINT) / RECHECKS / "recheck-0001"
    for name in evaluated_group(recheck, a):
        for directory, suffix in (("records", "record"), ("states", "states"), ("decisions", "decisions")):
            (recheck / directory).mkdir(exist_ok=True)
            (recheck / directory / f"{name}.{suffix}").write_text("bytes")
    archive_run(config.mirror, Storage(archive=tmp_path / "archive"))
    index = json.loads((config.mirror / "archive.json").read_text())
    tars = [tar for directory, entry in index["packed"].items() if "/rechecks/" in directory for tar in entry["tars"]]
    assert len(tars) == 3
    controller._save_transfers({"pulled": {}, "uploaded": {tar: "5 1" for tar in tars}, "drive": config.drive_run})
    # B 在归档之后才复评完，每局文件只在丢掉的运行时上。
    evaluated_group(recheck, b)

    out = restore_on_a_fresh_runtime(world, config, controller)

    restored = results_directory(out, CHECKPOINT) / RECHECKS / "recheck-0001"
    assert group_path(restored, a).is_file() and not group_path(restored, b).exists()
    assert not group_path(recheck, b).exists()


def test_a_run_without_network_decisions_or_whose_host_crashed_needs_only_the_files_the_evaluator_writes_for_it(world):
    config = world.config()
    controller = colab_control.Controller(config)
    group = evaluation_groups(RUN_TRIAL, 1_000_000, 10)[0]
    crashed, undecided = group.seed_indexes[0], group.seed_indexes[1]
    results = results_directory(config.mirror, CHECKPOINT)
    names = evaluated_group(results, group, crashed={crashed}, undecided={undecided})
    # 崩溃的那局宿主没写对局记录和状态摘要，没有网络决策的那局评测端没写决策细节；包里就是评测端写下的那些。
    written = [name for index, name in zip(group.seed_indexes, names) if index != crashed]
    decided = [name for index, name in zip(group.seed_indexes, names) if index != undecided]
    packs = {
        f"{POINT}/records": {f"{POINT}/records.tar.zst": [f"{name}.record" for name in written]},
        f"{POINT}/states": {f"{POINT}/states.tar.zst": [f"{name}.states" for name in written]},
        f"{POINT}/decisions": {f"{POINT}/decisions.tar.zst": [f"{name}.decisions" for name in decided]},
    }
    write_index(config, packs)
    # 包都拉到了服务器上，还没传 Drive。
    controller._save_transfers({"pulled": {tar: "5 1" for members in packs.values() for tar in members}, "uploaded": {}})

    out = restore_on_a_fresh_runtime(world, config, controller)

    assert group not in owed_groups(results_directory(out, CHECKPOINT), RUN_TRIAL, 1_000_000, 10)


def test_a_group_evaluated_again_is_not_credited_with_the_pack_of_its_earlier_evaluation(world):
    config = world.config()
    controller = colab_control.Controller(config)
    group = evaluation_groups(RUN_TRIAL, 1_000_000, 1)[0]  # 每组 1 局：这一局就是整组
    results = results_directory(config.mirror, CHECKPOINT)
    # 第一次评测：这局正常打完；归档后只有决策细节的包拉到了服务器，对局记录和状态摘要的包没拉到，于是重评。
    (name,) = evaluated_group(results, group)
    write_index(config, {f"{POINT}/decisions": {f"{POINT}/decisions.tar.zst": [f"{name}.decisions"]}})
    controller._save_transfers({"pulled": {f"{POINT}/decisions.tar.zst": "5 1"}, "uploaded": {}})
    restore_on_a_fresh_runtime(world, config, controller)
    assert group in owed_groups(results, RUN_TRIAL, 1_000_000, 1)
    # 第二次评测：这局做过网络决策后宿主崩溃，评测端只写决策细节（名字和第一次的一样）；组的结果进了镜像，这次的决策
    # 细节还没归档会话就丢了。
    evaluated_group(results, group, crashed={group.seed_indexes[0]})

    out = restore_on_a_fresh_runtime(world, config, controller)

    assert group in owed_groups(results_directory(out, CHECKPOINT), RUN_TRIAL, 1_000_000, 1)


def test_a_crashed_run_whose_decisions_were_archived_after_its_group_ended_is_kept(world):
    config = world.config()
    controller = colab_control.Controller(config)
    group = evaluation_groups(RUN_TRIAL, 1_000_000, 1)[0]
    results = results_directory(config.mirror, CHECKPOINT)
    (name,) = evaluated_group(results, group, crashed={group.seed_indexes[0]})
    write_index(config, {f"{POINT}/decisions": {f"{POINT}/decisions.tar.zst": [f"{name}.decisions"]}})
    controller._save_transfers({"pulled": {f"{POINT}/decisions.tar.zst": "5 1"}, "uploaded": {}})

    out = restore_on_a_fresh_runtime(world, config, controller)

    assert group not in owed_groups(results_directory(out, CHECKPOINT), RUN_TRIAL, 1_000_000, 1)


def test_a_final_archive_index_that_did_not_reach_the_archive_is_uploaded_from_the_mirror_before_completing(world, monkeypatch, tmp_path):
    # 假训练程序照常打包、清训练目录，只是最后那一步"把 archive.json 拷进存档"没做成（训练程序的退出码照旧）。
    final_copy = '    shutil.copy2(state_path, archive / "archive.json")\n'
    assert FAKE_TRAINER.count(final_copy) == 1
    trainer = tmp_path / "trainer-without-final-index"
    trainer.write_text(FAKE_TRAINER.replace(final_copy, ""))
    trainer.chmod(0o755)
    install_trainer(monkeypatch, trainer)
    config = world.config()

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = control_state(config)
    assert state["completed"] and not state["halted"]
    on_drive = world.drive / "runs" / config.stream / "archive.json"
    assert json.loads(on_drive.read_text()) == json.loads((config.mirror / "archive.json").read_text())


def test_a_final_archive_index_that_does_not_reach_drive_halts_as_an_incomplete_archive(world, monkeypatch):
    class LosesTheIndex(colab_control.Drive):
        def upload(self, source, relatives):
            super().upload(source, [relative for relative in relatives if relative != "archive.json"])

    monkeypatch.setattr(colab_control, "Drive", LosesTheIndex)
    config = world.config()

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = control_state(config)
    assert state["completed"] is None and "存档不完整" in state["halted"]["reason"]
    assert "archive.json" not in drive_files(world, config)


def test_a_repair_upload_of_the_final_index_that_keeps_failing_halts_as_an_incomplete_archive(world, monkeypatch):
    # 训练程序没把最终索引拷进存档；从镜像补传它时，传 Drive 每次都明确报错，Drive 本身读得到。
    class RefusesTheIndex(colab_control.Drive):
        def upload(self, source, relatives):
            super().upload(source, [relative for relative in relatives if relative != "archive.json"])
            if "archive.json" in relatives:
                raise colab_control.RemoteError("rclone copy 失败（1）：archive.json: permission denied")

    final_copy = '    shutil.copy2(state_path, archive / "archive.json")\n'
    trainer = world.root.parent / "trainer-without-final-index"
    trainer.write_text(FAKE_TRAINER.replace(final_copy, ""))
    trainer.chmod(0o755)
    install_trainer(monkeypatch, trainer)
    monkeypatch.setattr(colab_control, "Drive", RefusesTheIndex)
    config = world.config()

    assert bounded(world, colab_control.Controller(config).run, 60) == 0

    state = control_state(config)
    assert state["completed"] is None and "存档不完整" in state["halted"]["reason"]
    assert "archive.json" not in drive_files(world, config)


def first_segment(config, base, started_at=1.0):
    (base / "segment-0001").mkdir(parents=True, exist_ok=True)
    record = json.dumps({"stream": config.stream, "segment": 1, "started_at": started_at})
    (base / "segment-0001" / "segment.json").write_text(record)
    return record


def test_switching_the_drive_target_to_another_runs_directory_neither_writes_nor_deletes_there(world, tmp_path):
    a = world.config()
    ours = first_segment(a, a.mirror)
    (a.mirror / "checkpoints").mkdir()
    (a.mirror / "checkpoints" / "checkpoint-000005-resume.pt").write_text("ours")
    first_segment(a, a.stage)
    first = colab_control.Controller(a)
    first._save_transfers({"pulled": {"segment-0001/segment.json": f"{len(ours)} 1"}, "uploaded": {}})
    assert first.upload() is True and drive_files(world, a) == ["segment-0001/segment.json"]

    # 同一个 home、同一个流名，配置里的 drive 换成 B；B 下同名目录是另一遍的。
    b_root = tmp_path / "drive-b"
    b = world.config(drive=str(b_root))
    theirs = b_root / "runs" / b.stream
    first_segment(b, theirs, started_at=999.0)
    (theirs / "segment-0001" / "curve.json").write_text("theirs")
    (theirs / "checkpoints").mkdir()
    (theirs / "checkpoints" / "checkpoint-000001-resume.pt").write_text("theirs")
    before = {path.relative_to(theirs).as_posix(): path.read_text() for path in theirs.rglob("*") if path.is_file()}
    (b.stage / "segment-0001" / "curve.json").write_text("ours")
    controller = colab_control.Controller(b)
    transfers = controller._transfers()
    transfers["pulled"]["segment-0001/curve.json"] = "4 1"
    controller._save_transfers(transfers)

    assert controller.upload() is False and controller.drive_conflict is not None

    after = {path.relative_to(theirs).as_posix(): path.read_text() for path in theirs.rglob("*") if path.is_file()}
    assert after == before
    # 改回原来的目标，照常接着传。
    assert colab_control.Controller(a).upload() is True
    assert drive_files(world, a) == ["segment-0001/curve.json", "segment-0001/segment.json"]


def old_state(config, uploaded):
    """控制端旧格式的状态：drive-owned 是空文件，上传账本不记目标。"""
    (config.run_directory / "drive-owned").touch()
    (config.run_directory / "transfers.json").write_text(json.dumps({"pulled": {"segment-0001/curve.json": "5 1"}, "uploaded": uploaded}))
    (config.stage / "segment-0001").mkdir(parents=True)
    (config.stage / "segment-0001" / "curve.json").write_text("curve")


@pytest.mark.parametrize("rolled", [False, True])
def test_an_old_state_whose_uploaded_files_are_on_the_target_is_bound_to_it_and_continues(world, rolled):
    config = world.config()
    drive = world.drive / "runs" / config.stream
    record = first_segment(config, config.mirror)
    first_segment(config, drive)
    for base in (config.mirror, drive):
        (base / "checkpoints").mkdir()
        (base / "checkpoints" / "checkpoint-000004-resume.pt").write_text("four")
    uploaded = {"segment-0001/segment.json": f"{len(record)} 1", "checkpoints/checkpoint-000004-resume.pt": "4 1"}
    if rolled:
        # 比训练目录里还有的续训检查点都旧的那份，按轮换规则已经从 Drive 上删了：不算缺。
        uploaded["checkpoints/checkpoint-000001-resume.pt"] = "3 1"
    old_state(config, uploaded)
    controller = colab_control.Controller(config)

    assert controller.upload() is True

    assert "segment-0001/curve.json" in drive_files(world, config)
    assert controller._transfers()["drive"] == config.drive_run
    assert json.loads((config.run_directory / "drive-owned").read_text())["drive"] == config.drive_run


def test_a_rolled_checkpoint_an_old_state_lists_does_not_authorize_deleting_a_same_named_file_on_the_target(world):
    config = world.config()
    drive = world.drive / "runs" / config.stream
    record = first_segment(config, config.mirror)
    first_segment(config, drive)
    for base in (config.mirror, drive):
        (base / "checkpoints").mkdir()
        (base / "checkpoints" / "checkpoint-000004-resume.pt").write_text("four")
    # 账本记着传过、按轮换规则已经删了的旧点不核对；目标上后来出现了一份同名的别的文件。
    (drive / "checkpoints" / "checkpoint-000001-resume.pt").write_text("not the one the ledger lists")
    old_state(config, {
        "segment-0001/segment.json": f"{len(record)} 1",
        "checkpoints/checkpoint-000004-resume.pt": "4 1",
        "checkpoints/checkpoint-000001-resume.pt": "3 1",
    })
    controller = colab_control.Controller(config)

    assert controller.upload() is True

    assert (drive / "checkpoints" / "checkpoint-000001-resume.pt").read_text() == "not the one the ledger lists"
    assert "checkpoints/checkpoint-000001-resume.pt" not in controller._transfers()["uploaded"]


def test_status_counts_only_uploads_confirmed_for_the_current_target_and_reports_the_rest_apart(world, tmp_path):
    config = world.config()
    config.run_directory.mkdir(parents=True, exist_ok=True)
    ledger = {"segment-0001/segment.json": "5 1", "segment-0001/curve.json": "5 1"}
    controller = colab_control.Controller(config)
    controller._save_transfers({"pulled": {}, "uploaded": ledger, "drive": config.drive_run})
    report = colab_control.status(config)
    assert report["uploaded"] == 2 and "uploaded_unconfirmed" not in report

    switched = world.config(drive=str(tmp_path / "drive-b"))
    report = colab_control.status(switched)
    assert report["uploaded"] == 0 and report["uploaded_unconfirmed"] == {"drive": config.drive_run, "files": 2}

    controller._save_transfers({"pulled": {}, "uploaded": ledger})
    report = colab_control.status(config)
    assert report["uploaded"] == 0 and report["uploaded_unconfirmed"] == {"drive": None, "files": 2}


def test_an_old_state_whose_uploaded_files_are_missing_from_the_target_halts_without_writing_or_trusting_them(world):
    config = world.config()
    record = first_segment(config, config.mirror)
    old_state(config, {"segment-0001/segment.json": f"{len(record)} 1"})
    ledger = (config.run_directory / "transfers.json").read_text()

    assert colab_control.Controller(config).run() == 0

    assert "旧格式" in control_state(config)["halted"]["reason"] and world.colab()["attempts"] == []
    assert drive_files(world, config) == []
    assert (config.run_directory / "transfers.json").read_text() == ledger
    assert (config.run_directory / "drive-owned").read_text() == ""


def test_an_old_state_whose_first_segment_matches_but_a_kept_file_differs_in_size_halts_without_writing_or_deleting(world):
    config = world.config()
    drive = world.drive / "runs" / config.stream
    record = first_segment(config, config.mirror)
    first_segment(config, drive)
    (config.mirror / "checkpoints").mkdir()
    (config.mirror / "checkpoints" / "checkpoint-000004-resume.pt").write_text("four")
    # 首段对得上；账本记着传过、此刻应留在 Drive 上的检查点，目标上的同名文件大小不一样。
    (drive / "checkpoints").mkdir()
    (drive / "checkpoints" / "checkpoint-000004-resume.pt").write_text("a different checkpoint")
    old_state(config, {"segment-0001/segment.json": f"{len(record)} 1", "checkpoints/checkpoint-000004-resume.pt": "4 1"})
    ledger = (config.run_directory / "transfers.json").read_text()
    before = {path.relative_to(drive).as_posix(): path.read_text() for path in drive.rglob("*") if path.is_file()}

    assert bounded(world, colab_control.Controller(config).run) == 0

    reason = control_state(config)["halted"]["reason"]
    assert "旧格式" in reason and "checkpoints/checkpoint-000004-resume.pt" in reason and world.colab()["attempts"] == []
    assert {path.relative_to(drive).as_posix(): path.read_text() for path in drive.rglob("*") if path.is_file()} == before
    assert (config.run_directory / "transfers.json").read_text() == ledger
    assert (config.run_directory / "drive-owned").read_text() == ""


def test_switching_to_an_empty_target_with_files_no_server_copy_matches_halts_without_writing(world, tmp_path):
    # 传到 A 的那一版服务器上一份都没有了：暂存传完就删了，镜像里那份是另一版（修改时刻不同）。
    a = world.config()
    record = first_segment(a, a.mirror)
    first_segment(a, a.stage)
    first = colab_control.Controller(a)
    first._save_transfers({"pulled": {"segment-0001/segment.json": f"{len(record)} 1"}, "uploaded": {}})
    assert first.upload() is True and not (a.stage / "segment-0001" / "segment.json").exists()
    b_root = tmp_path / "drive-b"
    b = world.config(drive=str(b_root))
    (b.stage / "segment-0001" / "curve.json").write_text("curve")
    with first.transfers_lock:
        transfers = first._transfers()
        transfers["pulled"]["segment-0001/curve.json"] = "5 1"
        first._save_transfers(transfers)

    assert colab_control.Controller(b).run() == 0

    assert "补不到" in control_state(b)["halted"]["reason"] and world.colab()["attempts"] == []
    assert not b_root.exists()
    assert colab_control.Controller(a)._transfers()["drive"] == a.drive_run


def test_switching_to_an_empty_target_when_the_server_still_has_every_uploaded_file_uploads_them_there(world, tmp_path):
    a = world.config()
    first_segment(a, a.mirror)
    build = a.stage / "host-builds" / "0123.tar.zst"
    build.parent.mkdir(parents=True)
    build.write_text("build")
    status = build.stat()
    first = colab_control.Controller(a)
    first._save_transfers({"pulled": {"host-builds/0123.tar.zst": f"{status.st_size} {status.st_mtime_ns}"}, "uploaded": {}})
    assert first.upload() is True and build.exists()
    b_root = tmp_path / "drive-b"
    b = world.config(drive=str(b_root))
    controller = colab_control.Controller(b)

    assert controller.upload() is True

    assert (b_root / "runs" / b.stream / "host-builds" / "0123.tar.zst").read_text() == "build"
    assert controller._transfers()["drive"] == b.drive_run


def test_switching_to_an_empty_target_uploads_a_file_whose_uploaded_version_is_only_in_the_mirror(world, tmp_path):
    a = world.config()
    first_segment(a, a.mirror)
    staged = a.stage / "segment-0001" / "segment.json"
    staged.parent.mkdir(parents=True)
    shutil.copy2(a.mirror / "segment-0001" / "segment.json", staged)
    status = staged.stat()
    first = colab_control.Controller(a)
    first._save_transfers({"pulled": {"segment-0001/segment.json": f"{status.st_size} {status.st_mtime_ns}"}, "uploaded": {}})
    # 传到 A 之后暂存里的删了，同一版只剩训练目录的镜像里那份。
    assert first.upload() is True and not staged.exists()
    b_root = tmp_path / "drive-b"
    b = world.config(drive=str(b_root))
    controller = colab_control.Controller(b)

    assert controller.upload() is True

    assert (b_root / "runs" / b.stream / "segment-0001" / "segment.json").read_bytes() == (a.mirror / "segment-0001" / "segment.json").read_bytes()
    assert controller._transfers()["drive"] == b.drive_run and controller.drive_conflict is None


@pytest.mark.parametrize("b_after_start", [0.8, 2.0], ids=["same-second", "later"])
def test_a_group_ended_after_the_last_archive_by_an_older_training_program_is_owed_again(world, tmp_path, b_after_start):
    config = world.config()
    controller = colab_control.Controller(config)
    first_segment(config, config.mirror)
    a, b = evaluation_groups(RUN_TRIAL, 1_000_000, 10)[:2]
    results = results_directory(config.mirror, CHECKPOINT)
    for name in evaluated_group(results, a):
        for directory, suffix in (("records", "record"), ("states", "states"), ("decisions", "decisions")):
            (results / directory).mkdir(exist_ok=True)
            (results / directory / f"{name}.{suffix}").write_text("bytes")
    earlier = time.time() - 5
    os.utime(group_path(results, a), (earlier, earlier))
    # 早于"包里记文件名"的训练程序归档：包里是 A 的每局文件，索引只记每个目录打在哪个包里。
    archive_run(config.mirror, Storage(archive=tmp_path / "archive"))
    index = json.loads((config.mirror / "archive.json").read_text())
    for entry in index["packed"].values():
        entry.pop("members", None)
    (config.mirror / "archive.json").write_text(json.dumps(index))
    tars = [tar for directory, entry in index["packed"].items() if directory.startswith("evaluations/") for tar in entry["tars"]]
    assert len(tars) == 3
    controller._save_transfers({"pulled": {}, "uploaded": {tar: "5 1" for tar in tars}, "drive": config.drive_run})
    # B 在那次归档开始之后才评完（索引只记到秒：同一秒里的分不清先后），它的每局文件只在丢掉的运行时上。
    evaluated_group(results, b)
    later = datetime.fromisoformat(index["last_archive"]["at"]).timestamp() + b_after_start
    os.utime(group_path(results, b), (later, later))
    (results / "summary.json").write_text("{}")

    out = restore_on_a_fresh_runtime(world, config, controller)

    restored = results_directory(out, CHECKPOINT)
    owed = owed_groups(restored, RUN_TRIAL, 1_000_000, 10)
    assert b in owed and a not in owed
    assert not (restored / "summary.json").exists() and not (results / "summary.json").exists()


def test_groups_packed_by_an_older_and_then_a_newer_training_program_are_kept_when_both_packs_landed(world, tmp_path):
    config = world.config()
    controller = colab_control.Controller(config)
    first_segment(config, config.mirror)
    a, b, c = evaluation_groups(RUN_TRIAL, 1_000_000, 10)[:3]
    results = results_directory(config.mirror, CHECKPOINT)

    def evaluate(group):
        for name in evaluated_group(results, group):
            for directory, suffix in (("records", "record"), ("states", "states"), ("decisions", "decisions")):
                (results / directory).mkdir(exist_ok=True)
                (results / directory / f"{name}.{suffix}").write_text("bytes")

    evaluate(a)
    earlier = time.time() - 5
    os.utime(group_path(results, a), (earlier, earlier))
    # 旧训练程序归档 A：包里不记文件名。
    archive_run(config.mirror, Storage(archive=tmp_path / "archive"))
    index = json.loads((config.mirror / "archive.json").read_text())
    for entry in index["packed"].values():
        entry.pop("members", None)
    (config.mirror / "archive.json").write_text(json.dumps(index))
    # 换成新训练程序之后评完 B、再归档：同一个目录里，新包记了 B 的文件名，旧包照旧。
    evaluate(b)
    archive_run(config.mirror, Storage(archive=tmp_path / "archive"))
    index = json.loads((config.mirror / "archive.json").read_text())
    tars = [tar for directory, entry in index["packed"].items() if directory.startswith("evaluations/") for tar in entry["tars"]]
    assert len(tars) == 6
    controller._save_transfers({"pulled": {}, "uploaded": {tar: "5 1" for tar in tars}, "drive": config.drive_run})
    # C 在最后一次归档之后才评完，只有结果，包没落地。
    evaluated_group(results, c)
    later = datetime.fromisoformat(index["last_archive"]["at"]).timestamp() + 2
    os.utime(group_path(results, c), (later, later))

    out = restore_on_a_fresh_runtime(world, config, controller)

    owed = owed_groups(results_directory(out, CHECKPOINT), RUN_TRIAL, 1_000_000, 10)
    assert a not in owed and b not in owed and c in owed


# 照 neowmind/train.py 的信号检查：一个训练段，不写检查点；没有检查点时 archive.json 只由收场的归档写，归档在写下它之前
# 失败时就没有。宿主写的对局记录在训练段的 records/ 下。控制端补做归档也失败。
PROBE_TRAINER = r'''#!/usr/bin/env python3
import json, os, shutil, sys, time
from pathlib import Path
if sys.argv[1:3] == ["-m", "neowmind.retention"]:
    sys.exit(1)
a = sys.argv[3:]
out = Path(a[a.index("--out") + 1]); stream = a[a.index("--stream") + 1]
archive = Path(os.environ["NEOWMIND_ARCHIVE_DIR"]) / "runs" / stream
segment = out / "segment-0001"
(segment / "records").mkdir(parents=True, exist_ok=True)
for index in range(GAMES):
    (segment / "records" / f"run-{index:016x}.record").write_text("r")
now = time.time()
(segment / "segment.json").write_text(json.dumps({"segment": 1, "stream": stream, "result": "probe_finished", "simulation_steps": 0, "started_at": now, "ended_at": now}))
if INDEX:
    (archive / "segment-0001").mkdir(parents=True, exist_ok=True)
    shutil.copy2(segment / "segment.json", archive / "segment-0001" / "segment.json")
    (out / "archive.json").write_text(json.dumps({"checkpoints": {}, "packed": {}}))
    shutil.copy2(out / "archive.json", archive / "archive.json")
'''


def run_probe(world, monkeypatch, tmp_path, *, games, index):
    trainer = tmp_path / "probe-trainer"
    trainer.write_text(PROBE_TRAINER.replace("GAMES", str(games)).replace("INDEX", str(index)))
    trainer.chmod(0o755)
    install_trainer(monkeypatch, trainer)
    config = world.config()
    assert colab_control.Controller(config).run() == 0
    return config, control_state(config)


def test_a_probe_that_left_no_final_index_anywhere_is_not_completed(world, monkeypatch, tmp_path):
    # 排下的局都崩溃（宿主不写记录），归档在写下最终索引之前失败。
    config, state = run_probe(world, monkeypatch, tmp_path, games=0, index=False)

    assert state["completed"] is None and "存档不完整" in state["halted"]["reason"]
    assert len(world.colab()["attempts"]) == 1


def test_a_probe_whose_records_were_not_archived_halts_with_them_copied_to_the_server(world, monkeypatch, tmp_path):
    config, state = run_probe(world, monkeypatch, tmp_path, games=3, index=False)

    assert state["completed"] is None and "没归档" in state["halted"]["reason"]


def test_a_probe_with_its_final_index_on_drive_completes(world, monkeypatch, tmp_path):
    config, state = run_probe(world, monkeypatch, tmp_path, games=0, index=True)

    assert state["completed"] and not state["halted"]
    assert json.loads((world.drive / "runs" / config.stream / "archive.json").read_text()) == json.loads((config.mirror / "archive.json").read_text())


# 照 neowmind/train.py：没有欠评、最新检查点的累计模拟步不小于目标时拒绝启动、退出码 1，不建训练段的目录。
REFUSING_TRAINER = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
trainer = TRAINER_PATH
a = sys.argv[3:]
if sys.argv[1:3] == ["-m", "neowmind.train"]:
    out = Path(a[a.index("--out") + 1]); target = int(a[a.index("--target-steps") + 1])
    found = sorted((out / "checkpoints").glob("checkpoint-*-resume.pt"))
    if found and json.loads(found[-1].read_text())["steps"] >= target:
        print(f"拒绝启动：检查点的累计模拟步不小于目标 {target}", file=sys.stderr)
        sys.exit(1)
os.execv(trainer, [trainer, *sys.argv[1:]])
'''


def test_resuming_after_the_final_index_was_put_on_drive_completes_without_another_session(world, monkeypatch, tmp_path):
    trainer = tmp_path / "refusing-trainer"
    trainer.write_text(REFUSING_TRAINER.replace("TRAINER_PATH", repr(str(world.colab_binary.parent / "trainer"))))
    trainer.chmod(0o755)
    install_trainer(monkeypatch, trainer)
    real = colab_control.Drive

    class LosesTheIndex(real):
        def upload(self, source, relatives):
            super().upload(source, [relative for relative in relatives if relative != "archive.json"])

    config = world.config(train_arguments=("--target-steps", "1000"))
    path = write_config(config)
    monkeypatch.setattr(colab_control, "Drive", LosesTheIndex)
    assert colab_control.main(["run", "--config", str(path)]) == 0
    assert "存档不完整" in control_state(config)["halted"]["reason"]
    monkeypatch.setattr(colab_control, "Drive", real)
    # 照停下的提示：把最终索引补到 Drive 上，resume。
    (world.drive / "runs" / config.stream / "archive.json").write_bytes((config.mirror / "archive.json").read_bytes())
    assert colab_control.main(["resume", "--config", str(path)]) == 0

    assert colab_control.main(["run", "--config", str(path)]) == 0

    state = control_state(config)
    assert state["completed"]["target_steps"] == 1000 and not state["halted"]
    assert len(world.colab()["attempts"]) == 1


def end_complete_without_confirming_the_stop(world, target):
    """正常走到目标 target 收场，停会话却确认不了：ending 记在状态里，停下等作者；作者随后在 Colab 上处理了会话。"""
    world.set_colab(stop_fail=True)
    config = world.config(train_arguments=("--target-steps", str(target)))
    assert colab_control.main(["run", "--config", str(write_config(config))]) == 0
    state = control_state(config)
    assert state["session"]["ending"]["outcome"] == "complete" and "没停掉" in state["halted"]["reason"]
    world.set_colab(stop_fail=False)
    return state


@pytest.mark.parametrize("old_ending", [False, True])
def test_raising_the_target_after_an_unconfirmed_stop_trains_on_before_completing(world, old_ending):
    state = end_complete_without_confirming_the_stop(world, 1000)
    if old_ending:
        # 旧格式的 ending 不记收场时的目标。
        del state["session"]["ending"]["target_steps"]
        (world.config().run_directory / "control.json").write_text(json.dumps(state))
    longer = world.config(train_arguments=("--target-steps", "2000"))
    path = write_config(longer)
    assert colab_control.main(["resume", "--config", str(path)]) == 0

    assert colab_control.main(["run", "--config", str(path)]) == 0

    state = control_state(longer)
    assert state["completed"]["target_steps"] == 2000 and segment_records(longer)[-1]["simulation_steps"] == 2000
    assert len(world.colab()["attempts"]) == 2


def test_an_unchanged_target_after_an_unconfirmed_stop_completes_without_another_session(world):
    end_complete_without_confirming_the_stop(world, 1000)
    config = world.config(train_arguments=("--target-steps", "1000"))
    path = write_config(config)
    assert colab_control.main(["resume", "--config", str(path)]) == 0

    assert colab_control.main(["run", "--config", str(path)]) == 0

    assert control_state(config)["completed"]["target_steps"] == 1000 and len(world.colab()["attempts"]) == 1


def test_switching_back_to_a_target_after_the_empty_ledger_was_bound_elsewhere_checks_its_first_segment_again(world, tmp_path):
    a = world.config()
    first_segment(a, a.mirror)
    first_segment(a, a.stage)
    first = colab_control.Controller(a)
    first._save_transfers({"pulled": {"segment-0001/segment.json": "5 1"}, "uploaded": {}})

    class Fails(colab_control.Drive):
        def upload(self, source, relatives):
            raise colab_control.RemoteError("rclone copy 失败（1）：connection reset")

    # 往 A 的第一次上传失败：归属标记已经记了 A，账本绑定了 A、还没有已传的。
    first.drive = Fails(a.rclone, a.drive_run)
    assert first.upload() is False and first._owned_target() == a.drive_run
    # 换到空的 B：首段核对过了，账本绑定到 B，还没传。
    b = world.config(drive=str(tmp_path / "drive-b"))
    assert colab_control.Controller(b)._drive_owned() is True
    # 这时 A 那里已经是另一遍的了；改回 A。
    theirs = world.drive / "runs" / a.stream
    first_segment(a, theirs, started_at=999.0)
    before = {path.relative_to(theirs).as_posix(): path.read_text() for path in theirs.rglob("*") if path.is_file()}
    back = colab_control.Controller(a)

    assert back.upload() is False and back.drive_conflict is not None

    assert {path.relative_to(theirs).as_posix(): path.read_text() for path in theirs.rglob("*") if path.is_file()} == before


# ---- 任务队列：一个控制端在同一个会话上按顺序做几件任务 ----


def queue_config(world, **changes):
    """控制端配置：不写流名、commit 和参数，它们写在任务描述里。"""
    return world.config(**{"stream": "", "commit": "", "train_arguments": (), "name": "queue-test", **changes})


def submit_task(config, name, stream, target=1000, **extra):
    path = config.home / "tasks" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": name, "stream": stream, "commit": "0" * 40, "train_arguments": ["--target-steps", str(target)], **extra}))
    return colab_control.submit(config, path)


def controller_state(config):
    return json.loads((config.control_directory / "control.json").read_text())


def stream_state(config, stream):
    return json.loads((config.home / "runs" / stream / "control.json").read_text())


def stream_records(config, stream):
    out = config.home / "runs" / stream / "out"
    return [json.loads((path / "segment.json").read_text()) for path in sorted(out.glob("segment-*"))]


def queued(config):
    return [json.loads(path.read_text())["name"] for path in sorted((config.control_directory / "queue").glob("*.json"))]


def request_stop(config):
    (config.control_directory / "stop-requested").touch()


def kill(world, name):
    os.system(f"{world.colab_binary} stop -s {name}")


def holds(condition):
    """状态文件还没有、正在换、读到的项还没有时都算不成立。"""
    try:
        return bool(condition())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def wait_until(condition, timeout=60.0):
    deadline = time.monotonic() + timeout
    while not holds(condition):
        if time.monotonic() > deadline:
            raise AssertionError("等不到")
        time.sleep(0.02)


def soon(condition, then, *, timeout=60.0):
    """后台等 condition 成立后做 then（到时限也做，让控制端收场）。"""

    def body():
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not holds(condition):
            time.sleep(0.02)
        then()

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    return thread


def crash_before(monkeypatch, config, method):
    """控制端在 method 那一步之前没了；之后的 run() 是重启后的那一个。"""
    original = getattr(colab_control.Controller, method)

    class Crash(Exception):
        pass

    def crash(self, *arguments, **options):
        raise Crash

    monkeypatch.setattr(colab_control.Controller, method, crash)
    with pytest.raises(Crash):
        colab_control.Controller(config).run()
    monkeypatch.setattr(colab_control.Controller, method, original)


def test_tasks_run_one_after_another_on_one_session_and_release_ends_when_the_queue_is_empty(world):
    config = queue_config(world)
    submit_task(config, "first", "stream-a")
    submit_task(config, "second", "stream-b")

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = controller_state(config)
    # 一个会话做完两件：中间没停会话、没再抢卡；队列空了停会话。
    assert len(world.colab()["attempts"]) == 1 and world.colab()["sessions"] == []
    (session,) = state["sessions"]
    assert session["outcome"] == "complete" and session["tasks"] == ["first", "second"]
    assert [(record["name"], record["outcome"]) for record in state["tasks"]] == [("first", "complete"), ("second", "complete")]
    assert queued(config) == [] and state["current"] is None
    first, second = stream_records(config, "stream-a"), stream_records(config, "stream-b")
    assert [record["result"] for record in first + second] == ["target_reached", "target_reached"]
    # 同一时刻只有一件在跑：第二件在第一件收场之后才起。
    assert second[0]["started_at"] >= first[-1]["ended_at"]
    for stream in ("stream-a", "stream-b"):
        # 每条流照规矩收场：传到 Drive、最终索引核对过；上传账本里没有剩下没传的。
        assert stream_state(config, stream)["completed"]["target_steps"] == 1000
        files = drive_files(world, world.config(stream=stream))
        assert {"segment-0001/segment.json", "segment-0001/records.tar.zst", "archive.json"} <= set(files)
        ledger = json.loads((config.home / "runs" / stream / "transfers.json").read_text())
        assert ledger["pulled"] == {} and "segment-0001/records.tar.zst" in ledger["uploaded"]


def test_under_release_a_failed_task_stops_the_session_and_halts_with_the_rest_still_queued(world):
    (world.root / "fail-trainer").touch()
    config = queue_config(world)
    submit_task(config, "broken", "stream-a")
    submit_task(config, "after", "stream-b")

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = controller_state(config)
    assert "退出码 1" in state["halted"]["reason"] and world.colab()["sessions"] == []
    assert [entry["outcome"] for entry in state["sessions"]] == ["halt"]
    # 出错的那件仍是当前任务；后面的没起，都留在队列里。
    assert state["current"]["name"] == "broken" and queued(config) == ["broken", "after"]
    assert not (config.home / "runs" / "stream-b").exists()


def test_hold_keeps_the_runtime_when_the_queue_empties_takes_new_tasks_reminds_while_idle_and_releases_at_the_limit(world):
    config = queue_config(world, policy="hold", idle_alert_minutes=0.6 / 60, idle_release_minutes=4 / 60)
    submit_task(config, "first", "stream-a")
    controller = colab_control.Controller(config)
    # 第一件做完、卡空着时投第二件：同一个会话接着做。
    soon(lambda: controller_state(config)["idle_since"] and not controller_state(config)["sessions"], lambda: submit_task(config, "second", "stream-b"))

    def stop_a_while_after_the_release():
        time.sleep(1)
        request_stop(config)

    # 第二件也做完，空到上限放了卡；之后没有任务就不抢卡，过一会儿让控制端停下。
    soon(lambda: len(controller_state(config)["tasks"]) == 2 and controller_state(config)["sessions"], stop_a_while_after_the_release)

    assert bounded(world, controller.run) == 0

    state = controller_state(config)
    assert len(world.colab()["attempts"]) == 1 and world.colab()["sessions"] == []
    (session,) = state["sessions"]
    assert session["tasks"] == ["first", "second"] and session["outcome"] == "idle"
    alerts = controller.notifier.alerts
    assert any("队列空了" in alert for alert in alerts)
    assert any("计费中" in alert for alert in alerts)
    assert any("放卡" in alert for alert in alerts)
    assert all(stream_state(config, stream)["completed"] for stream in ("stream-a", "stream-b"))
    assert "作者要求停下" in state["halted"]["reason"]


def test_under_hold_a_failed_task_stops_only_the_queue_and_keeps_the_runtime_on_the_idle_clock(world):
    (world.root / "fail-trainer").touch()
    config = queue_config(world, policy="hold")
    submit_task(config, "broken", "stream-a")
    submit_task(config, "after", "stream-b")
    controller = colab_control.Controller(config)
    seen = []

    def look_then_stop():
        seen.append((controller_state(config), list(world.colab()["sessions"])))
        request_stop(config)

    soon(lambda: controller_state(config)["held"] and controller_state(config)["idle_since"], look_then_stop)

    assert bounded(world, controller.run) == 0

    ((held, sessions),) = seen
    assert "退出码 1" in held["held"]["reason"] and held["current"]["name"] == "broken"
    # 卡留着、按空闲计时；后面排着的没接着做。
    assert held["session"]["name"] in sessions and held["session"]["phase"] == "idle"
    assert not (config.home / "runs" / "stream-b").exists()
    assert any("队列停住了" in alert for alert in controller.notifier.alerts)
    state = controller_state(config)
    assert "作者要求停下" in state["halted"]["reason"] and world.colab()["sessions"] == []
    assert queued(config) == ["broken", "after"]


def test_under_hold_a_resume_while_the_queue_is_stopped_is_picked_up_by_the_running_controller(world):
    failing = world.root / "fail-trainer"
    failing.touch()
    config = queue_config(world, policy="hold")
    submit_task(config, "flaky", "stream-a")
    path = str(write_config(config))
    answers = []

    def fix_and_resume():
        failing.unlink()
        answers.append(colab_control.main(["resume", "--config", path]))

    soon(lambda: controller_state(config)["held"], fix_and_resume)
    soon(lambda: [record["outcome"] for record in controller_state(config)["tasks"]] == ["complete"], lambda: request_stop(config))

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert answers == [0]
    state = controller_state(config)
    assert [(record["name"], record["outcome"]) for record in state["tasks"]] == [("flaky", "complete")]
    # 没重启控制端、没换会话：同一个会话上再做一次就做成了。
    assert len(world.colab()["attempts"]) == 1
    assert [record["result"] for record in stream_records(config, "stream-a")] == ["error", "target_reached"]
    assert not (config.control_directory / "resume-requested").exists()


def test_a_finished_stream_whose_final_index_does_not_check_out_does_not_hold_up_the_next_task(world, monkeypatch):
    gate = threading.Event()

    class LosesTheIndexOfStreamA(colab_control.Drive):
        def upload(self, source, relatives):
            if self.target.endswith("/runs/stream-a"):
                relatives = [relative for relative in relatives if relative != "archive.json"]
            super().upload(source, relatives)

        def read(self, relative):
            # stream-a 的最终索引核对卡在这里，直到看到下一件起了训练。
            if self.target.endswith("/runs/stream-a") and relative == "archive.json":
                gate.wait(60)
            return super().read(relative)

    monkeypatch.setattr(colab_control, "Drive", LosesTheIndexOfStreamA)
    # 兜底：控制端要是在等这次核对，下一件要到这时才起。
    fallback = threading.Timer(20, gate.set)
    fallback.daemon = True
    fallback.start()
    config = queue_config(world)
    submit_task(config, "first", "stream-a")
    submit_task(config, "second", "stream-b")
    started_while_checking = []

    def note():
        started_while_checking.append(not gate.is_set())
        gate.set()

    soon(lambda: stream_records(config, "stream-b"), note)
    controller = colab_control.Controller(config)

    try:
        assert bounded(world, controller.run) == 0
    finally:
        gate.set()

    assert started_while_checking == [True]

    assert len(world.colab()["attempts"]) == 1 and controller_state(config)["halted"] is None
    first, second = stream_state(config, "stream-a"), stream_state(config, "stream-b")
    assert first["completed"] is None and first["finishing"]["target_steps"] == 1000
    assert second["completed"]["target_steps"] == 1000
    assert [record["result"] for record in stream_records(config, "stream-b")] == ["target_reached"]
    assert any("finishing" in alert and "stream-a" in alert for alert in controller.notifier.alerts)


def test_adopting_a_session_whose_runtime_already_has_the_streams_training_directory_pulls_it_instead_of_restoring(world, monkeypatch):
    config = world.config()
    notes = config.mirror / "notes.json"
    notes.parent.mkdir(parents=True)
    notes.write_text("from the mirror")
    # 控制端放回镜像之后、起训练之前没了；随后运行时上这条流的训练目录里有了比镜像新的东西。
    crash_before(monkeypatch, config, "launch")
    (name,) = world.colab()["sessions"]
    on_runtime = world.root / "runtimes" / name / "out" / config.stream / "notes.json"
    assert on_runtime.read_text() == "from the mirror"
    on_runtime.write_text("newer, written on the runtime")

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert notes.read_text() == "newer, written on the runtime"
    assert on_runtime.read_text() == "newer, written on the runtime"
    assert control_state(config)["completed"] and len(world.colab()["attempts"]) == 1


def test_adopting_a_session_whose_training_directory_cannot_be_pulled_halts_without_restoring(world, monkeypatch):
    config = world.config()
    crash_before(monkeypatch, config, "launch")
    (name,) = world.colab()["sessions"]
    out = world.root / "runtimes" / name / "out" / config.stream
    # 服务器上的镜像这时有了比运行时上新的检查点：拉不得，也不拿镜像去盖运行时上的。
    newer = config.mirror / "checkpoints" / "checkpoint-000009-resume.pt"
    newer.parent.mkdir(parents=True)
    newer.write_text(json.dumps({"steps": 900}))

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert "没有放回镜像" in control_state(config)["halted"]["reason"] and world.colab()["sessions"] == []
    assert out.is_dir() and not (out / "checkpoints" / newer.name).exists() and not list(out.glob("segment-*"))


def test_adopting_a_session_without_the_streams_training_directory_restores_the_mirror(world, monkeypatch):
    config = world.config(train_arguments=("--target-steps", "2000"))
    checkpoint = config.mirror / "checkpoints" / "checkpoint-000003-resume.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(json.dumps({"steps": 300}))
    # 控制端在放回镜像之前没了：运行时上还没有这条流的训练目录。
    crash_before(monkeypatch, config, "restore")
    (name,) = world.colab()["sessions"]
    assert not (world.root / "runtimes" / name / "out").exists()

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert control_state(config)["completed"] and len(world.colab()["attempts"]) == 1
    assert segment_records(config)[0]["started_from"] == checkpoint.name


def test_a_lost_session_is_replaced_only_while_there_is_work_and_training_goes_on_from_the_last_checkpoint(world):
    config = queue_config(world, policy="hold")
    submit_task(config, "long", "stream-a", target=4000)
    pulled = config.home / "runs" / "stream-a" / "out" / "checkpoints"
    controller = colab_control.Controller(config)

    lost_from = []

    def lose_sessions():
        # 拉到两份检查点之后会话丢了：队列里有活，换一台从最新的检查点接着训。
        wait_until(lambda: world.colab()["sessions"] and len(list(pulled.iterdir())) >= 2)
        kill(world, world.colab()["sessions"][0])
        # 记下丢会话之后服务器上最新的那份：下一台要从它接着训。
        wait_until(lambda: controller_state(config)["sessions"])
        lost_from.append(colab_control.newest_checkpoint(pulled))
        # 做完了、卡空着的时候又丢了会话：队列里没有活，不另抢。
        wait_until(lambda: controller_state(config)["tasks"] and controller_state(config)["idle_since"])
        kill(world, controller_state(config)["session"]["name"])
        wait_until(lambda: len(controller_state(config)["sessions"]) == 2)
        time.sleep(1)
        request_stop(config)

    threading.Thread(target=lose_sessions, daemon=True).start()

    assert bounded(world, controller.run) == 0

    state = controller_state(config)
    assert [entry["outcome"] for entry in state["sessions"]] == ["lost", "lost"] and len(world.colab()["attempts"]) == 2
    records = stream_records(config, "stream-a")
    assert records[-1]["result"] == "target_reached" and records[-1]["started_from"] == lost_from[0]
    assert any("不另抢" in alert for alert in controller.notifier.alerts)


def test_sessions_lost_in_a_row_are_counted_for_the_stream_of_the_current_task(world):
    config = queue_config(world)
    # 之前接连丢的两个会话做的是另一条流的任务。
    config.control_directory.mkdir(parents=True)
    (config.control_directory / "control.json").write_text(json.dumps({"losses": {"count": 2, "checkpoint": None, "stream": "stream-a"}}))
    submit_task(config, "other", "stream-b")
    killed = []

    def kill_the_first_session():
        killed.append(controller_state(config)["session"]["name"])
        kill(world, killed[0])

    soon(lambda: controller_state(config)["session"], kill_the_first_session)

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = controller_state(config)
    assert killed and state["halted"] is None
    assert [entry["outcome"] for entry in state["sessions"]] == ["lost", "complete"]
    assert stream_state(config, "stream-b")["completed"]


def test_tasks_with_their_own_commits_and_host_packages_keep_their_directories_and_each_package_goes_up_once(world, monkeypatch):
    config = queue_config(world)
    pack(config.home / "packages" / "other-host.tar.gz", {"neowmind-host": (FAKE_HOST + "echo other\n", 0o755)}, gzip=True)
    sent, prepared = [], []
    rsync, setup = colab_control.Connection.rsync, colab_control.Controller.setup_runtime

    def recording_rsync(self, *arguments, **options):
        # 只数服务器上的源文件：目标（root@colab-runtime:/content/<包名>）也以包名结尾。
        sent.extend(Path(argument).name for argument in arguments if argument.endswith((".tar.gz", ".tar")) and not argument.startswith(colab_control.SSH_HOST))
        return rsync(self, *arguments, **options)

    def recording_setup(self, connection, directory):
        prepared.append(self.config.commit)
        return setup(self, connection, directory)

    monkeypatch.setattr(colab_control.Connection, "rsync", recording_rsync)
    monkeypatch.setattr(colab_control.Controller, "setup_runtime", recording_setup)
    one, two = "1" * 40, "2" * 40
    submit_task(config, "first", "stream-a", commit=one)
    submit_task(config, "second", "stream-b", commit=two, host_package="other-host.tar.gz")
    submit_task(config, "third", "stream-c", commit=one)

    assert bounded(world, colab_control.Controller(config).run) == 0

    (name,) = [entry["name"] for entry in controller_state(config)["sessions"]]
    runtime = world.root / "runtimes" / name
    # 每个 commit 一个代码目录、一个会话里只装一次；准备后面的不清掉前面的。
    assert prepared == [one, two]
    assert sorted(path.name for path in (runtime / "code").iterdir()) == [one, two]
    # 每份宿主包解到自己的目录、一个会话里只传一次；游戏包每个会话传一次。
    hosts = list((runtime / "hosts").iterdir())
    assert len(hosts) == 2 and all((host / "neowmind-host").is_file() for host in hosts)
    assert sorted(sent) == ["neowmind-host.tar.gz", "other-host.tar.gz", "sts2-v0.111.1.tar"]
    assert all(stream_state(config, stream)["completed"] for stream in ("stream-a", "stream-b", "stream-c"))


@pytest.mark.parametrize(
    "change",
    [
        {"commit": "0123abc"},
        {"stream": "a/b"},
        {"name": ".."},
        {"train_arguments": ["--run-kind", "trial"]},
        {"train_arguments": ["--target-steps", "10", "--out", "/tmp/x"]},
        {"train_arguments": ["--target-steps", "10", "--fork-from=a.pt"]},
        {"train_arguments": ["--target-steps", "10", "--lockstep-pass", "l.json"]},
        {"train_arguments": ["--target-steps", "10", "--qualification-records=records"]},
        {"permutation_pass": "missing.json"},
        {"qualification_checkpoint": "packages"},
        {"qualification_records": "key"},
        {"host_package": "../secrets/kuma-push-url"},
        {"gpu": "A100"},
    ],
)
def test_submit_refuses_a_task_description_that_breaks_the_rules_and_queues_nothing(world, change):
    config = queue_config(world)
    path = config.home / "task.json"
    path.write_text(json.dumps({"name": "t", "stream": "s", "commit": "0" * 40, "train_arguments": ["--target-steps", "10"], **change}))

    assert colab_control.main(["submit", str(path), "--config", str(write_config(config))]) == 1

    assert queued(config) == []


def test_submit_finds_fork_from_next_to_the_task_description_and_refuses_a_name_already_used(world):
    config = queue_config(world)
    path = config.home / "tasks" / "trial.json"
    path.parent.mkdir()
    path.write_text(json.dumps({
        "name": "trial",
        "stream": "trial-1",
        "commit": "0" * 40,
        "train_arguments": ["--target-steps", "10"],
        "fork_from": "../runs/screen/out/checkpoints/checkpoint-000042-evaluation.pt",
    }))  # fmt: skip
    config_path = str(write_config(config))

    assert colab_control.main(["submit", str(path), "--config", config_path]) == 0
    assert colab_control.main(["submit", str(path), "--config", config_path]) == 1

    assert queued(config) == ["trial"]
    (entry,) = [json.loads(item.read_text()) for item in (config.control_directory / "queue").glob("*.json")]
    expected = config.home / "runs" / "screen" / "out" / "checkpoints" / "checkpoint-000042-evaluation.pt"
    assert Path(entry["fork_from"]).resolve() == expected.resolve()
    # 单流配置没有队列。
    assert colab_control.main(["submit", str(path), "--config", str(write_config(world.config()))]) == 1


def test_submit_finds_the_formal_training_inputs_next_to_the_task_description(world):
    config = queue_config(world)
    inputs = formal_inputs(config.home / "formal")
    path = config.home / "tasks" / "exploration.json"
    path.parent.mkdir()
    path.write_text(json.dumps({
        "name": "exploration",
        "stream": "exploration-1",
        "commit": "0" * 40,
        "train_arguments": ["--run-kind", "exploration", "--target-steps", "10"],
        **{field: os.path.relpath(value, path.parent) for field, value in inputs.items()},
    }))  # fmt: skip

    assert colab_control.main(["submit", str(path), "--config", str(write_config(config))]) == 0

    (entry,) = [json.loads(item.read_text()) for item in (config.control_directory / "queue").glob("*.json")]
    assert {field: Path(entry[field]).resolve() for field in inputs} == {field: value.resolve() for field, value in inputs.items()}


def test_cancel_takes_back_only_a_task_that_has_not_started(world):
    config = queue_config(world)
    submit_task(config, "running", "stream-a", target=100000)
    submit_task(config, "waiting", "stream-b")
    path = str(write_config(config))
    answers = []

    def cancel_both_then_stop():
        answers.append(colab_control.main(["cancel", "running", "--config", path]))
        answers.append(colab_control.main(["cancel", "waiting", "--config", path]))
        request_stop(config)

    soon(lambda: controller_state(config)["session"]["phase"] == "training", cancel_both_then_stop)

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert answers == [1, 0]
    state = controller_state(config)
    # 正在做的那件按正常停下的方式停了，仍在队列里；撤掉的那件没起。
    assert "作者要求停下" in state["halted"]["reason"] and queued(config) == ["running"]
    assert stream_records(config, "stream-a")[-1]["result"] == "stopped"
    assert not (config.home / "runs" / "stream-b").exists()


def test_status_shows_the_policy_the_session_the_running_and_queued_tasks_and_how_long_it_has_been_idle(world):
    config = queue_config(world, policy="hold")
    submit_task(config, "first", "stream-a", target=4000)
    submit_task(config, "second", "stream-b")
    reports = []
    soon(
        lambda: controller_state(config)["session"]["phase"] == "training" and controller_state(config)["current"]["name"] == "first",
        lambda: reports.append(colab_control.status(config)),
    )

    def look_then_stop():
        reports.append(colab_control.status(config))
        request_stop(config)

    soon(lambda: controller_state(config)["idle_since"] and len(controller_state(config)["tasks"]) == 2, look_then_stop)

    assert bounded(world, colab_control.Controller(config).run) == 0

    running, idle = reports
    assert running["policy"] == "hold" and running["running"] == "first" and running["queued"] == ["second"]
    assert running["session"]["name"] == idle["session"]["name"] and running["idle_minutes"] is None
    assert running["stream"] == "stream-a" and {"newest_checkpoint", "pending_uploads", "uploaded"} <= set(running)
    assert idle["running"] is None and idle["queued"] == [] and idle["idle_minutes"] is not None


def test_a_restart_before_the_next_task_launched_does_not_credit_it_with_the_previous_tasks_exit_code(world, monkeypatch):
    config = queue_config(world)
    submit_task(config, "first", "stream-a")
    submit_task(config, "second", "stream-b")
    launch = colab_control.Controller.launch

    class Crash(Exception):
        pass

    def crash_before_the_second(self, connection, session):
        if self.config.stream == "stream-b":
            raise Crash
        return launch(self, connection, session)

    # 第一件走完了，第二件准备好、起训练之前控制端没了：运行时上留着第一件的退出码 0。
    monkeypatch.setattr(colab_control.Controller, "launch", crash_before_the_second)
    with pytest.raises(Crash):
        bounded(world, colab_control.Controller(config).run)
    monkeypatch.setattr(colab_control.Controller, "launch", launch)

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = controller_state(config)
    assert len(world.colab()["attempts"]) == 1
    assert [(record["name"], record["outcome"]) for record in state["tasks"]] == [("first", "complete"), ("second", "complete")]
    assert [record["result"] for record in stream_records(config, "stream-b")] == ["target_reached"]
    assert stream_state(config, "stream-b")["completed"]["target_steps"] == 1000


def test_an_old_format_state_with_a_running_session_is_taken_over_by_the_updated_controller(world, monkeypatch):
    config = world.config(train_arguments=("--target-steps", "3000"))
    crash_after_launch(monkeypatch, config)
    # 换成更新之前的样子：状态里只有旧的那几项，运行时上的训练不带任务的记号。
    state = control_state(config)
    old = {key: state[key] for key in ("halted", "completed", "session", "sessions", "losses", "grabbing")}
    for key in ("prepared", "tasks"):
        old["session"].pop(key, None)
    (config.run_directory / "control.json").write_text(json.dumps(old))
    (name,) = world.colab()["sessions"]
    (world.root / "runtimes" / name / "train.task").unlink()
    assert colab_control.status(config)["running"] == config.stream

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert len(world.colab()["attempts"]) == 1
    assert [entry["outcome"] for entry in control_state(config)["sessions"]] == ["complete"]
    assert [record["result"] for record in segment_records(config)] == ["target_reached"]


def test_a_stream_one_controller_manages_is_left_alone_by_another(world):
    world.set_colab(fail_first=10_000)
    single = world.config()
    running = threading.Thread(target=colab_control.Controller(single).run, daemon=True)
    running.start()
    wait_until(lambda: world.colab()["attempts"])
    config = queue_config(world)
    submit_task(config, "same-stream", single.stream)

    # 单流配置的控制端正管着这条流：这件任务做不了，控制端停下等作者，一台都不抢。
    assert colab_control.Controller(config).run() == 0

    assert f"另一个控制端正管着 {single.stream}" in controller_state(config)["halted"]["reason"]
    assert len({name.rsplit("-", 2)[0] for name in world.colab()["attempts"]}) == 1
    request_stop(single)
    running.join(10)

    # 反过来：控制端配置的控制端管着这条流时，单流配置的控制端起不来。
    colab_control.resume(single)
    colab_control.resume(config)
    queue = threading.Thread(target=colab_control.Controller(config).run, daemon=True)
    queue.start()
    wait_until(lambda: len({name.rsplit("-", 2)[0] for name in world.colab()["attempts"]}) == 2)

    assert colab_control.Controller(single).run() == 1

    request_stop(config)
    queue.join(10)


# ---- 审查复现 ----


def stop_runtimes(world):
    """测试收场：还开着的假运行时都当成被停掉，上面的假训练程序随之退出。"""
    for runtime in (world.root / "runtimes").iterdir():
        (runtime / ".stopped").touch()


def mirror_of(config, stream):
    return config.home / "runs" / stream / "out"


def lose_authorization_once_training_was_pulled(world, config, stream):
    """这条流的第一个训练段拉到服务器之后，Colab 授权出错、主连接断了：控制端停下等作者，会话和远端训练都还在。"""

    def lose():
        world.set_colab(sessions_auth=True)
        for socket in (config.home / "ssh").glob("*.sock"):
            socket.unlink()

    return soon(lambda: (mirror_of(config, stream) / "segment-0001" / "segment.json").exists(), lose)


def crash_in_idle(monkeypatch):
    """控制端一闲下来（队列空了或者停住了）就没了，会话留在状态里、运行时还开着；返回之后 _idle 换回原样。"""
    original = colab_control.Controller._idle

    class Crash(Exception):
        pass

    def crash(self, connection, session):
        raise Crash

    monkeypatch.setattr(colab_control.Controller, "_idle", crash)
    return Crash, lambda: monkeypatch.setattr(colab_control.Controller, "_idle", original)


def test_the_current_task_cannot_be_cancelled_while_its_training_may_still_run_on_a_held_session(world):
    """I1(a)：授权出错停下时会话和远端训练都还在，当前任务没确认停训，cancel 要拒绝，队列和 current 不动。"""
    config = queue_config(world)
    submit_task(config, "a", "stream-a", target=100000)
    lose_authorization_once_training_was_pulled(world, config, "stream-a")
    try:
        assert bounded(world, colab_control.Controller(config).run) == 0
        state = controller_state(config)
        assert "授权" in state["halted"]["reason"] and state["session"]["name"] in world.colab()["sessions"]

        answer = colab_control.main(["cancel", "a", "--config", str(write_config(config))])

        assert answer == 1
        assert queued(config) == ["a"] and controller_state(config)["current"]["name"] == "a"
    finally:
        stop_runtimes(world)


def test_an_unconfirmed_stop_after_the_last_task_finished_is_settled_for_that_task_not_the_next(world):
    """I1(b)：最后一件走完、停会话没确认时它的 ending 还没结算，cancel 要拒绝；resume 之后 ending 只结算给它，后投的
    另一条流上不会出现它的 finishing/completed。"""
    world.set_colab(stop_fail=True)
    config = queue_config(world)
    path = str(write_config(config))
    submit_task(config, "a", "stream-a")
    assert bounded(world, colab_control.Controller(config).run) == 0
    state = controller_state(config)
    assert state["session"]["ending"]["outcome"] == "complete" and "没停掉" in state["halted"]["reason"]

    answer = colab_control.main(["cancel", "a", "--config", path])
    submit_task(config, "b", "stream-b")
    world.set_colab(stop_fail=False)
    # 后投的这件真起起来就出错，流上不会因为自己的收场记成走完。
    (world.root / "fail-trainer").touch()
    assert colab_control.main(["resume", "--config", path]) == 0
    assert bounded(world, colab_control.Controller(config).run) == 0

    assert answer == 1
    assert stream_state(config, "stream-a")["completed"]["target_steps"] == 1000
    b = config.home / "runs" / "stream-b" / "control.json"
    if b.exists():
        assert not json.loads(b.read_text()).get("finishing") and not json.loads(b.read_text()).get("completed")


def test_a_stream_whose_session_another_halted_controller_still_holds_is_not_taken_over(world):
    """I2：控制端 A 因授权出错停下、进程已结束，会话和远端训练还在；另一个控制端 B 管同一条流时要认出这是 A 的现场，
    报归属冲突，不抢卡、不动这条流的镜像和账本。"""
    first = queue_config(world)
    submit_task(first, "a", "shared", target=100000)
    lose_authorization_once_training_was_pulled(world, first, "shared")
    try:
        assert bounded(world, colab_control.Controller(first).run) == 0
        assert controller_state(first)["session"] is not None
        attempts = len(world.colab()["attempts"])
        mirror = mirror_of(first, "shared")
        files = sorted(path.relative_to(mirror).as_posix() for path in mirror.rglob("*"))
        ledger_path = first.home / "runs" / "shared" / "transfers.json"
        ledger = ledger_path.read_text() if ledger_path.exists() else None
        second = queue_config(world, name="other")
        submit_task(second, "b", "shared", target=200000)

        assert bounded(world, colab_control.Controller(second).run) == 0

        assert len(world.colab()["attempts"]) == attempts
        assert "shared" in controller_state(second)["halted"]["reason"]
        assert sorted(path.relative_to(mirror).as_posix() for path in mirror.rglob("*")) == files
        assert (ledger_path.read_text() if ledger_path.exists() else None) == ledger
    finally:
        stop_runtimes(world)


def test_the_next_task_on_the_same_stream_does_not_wait_for_a_stuck_final_index_check(world, monkeypatch):
    """I3：同一条流接连两件（后一件调大目标），前一件在后台的最终索引核对卡住时，后一件照样起训练（"下一件不等它"）。"""
    gate = threading.Event()
    read = colab_control.Drive.read

    def stuck_on_the_final_index(self, relative):
        if relative == "archive.json":
            gate.wait(60)
        return read(self, relative)

    monkeypatch.setattr(colab_control.Drive, "read", stuck_on_the_final_index)
    # 兜底：测试不会一直挂着；控制端要是在等这次核对，后一件要到这时才起。
    fallback = threading.Timer(20, gate.set)
    fallback.daemon = True
    fallback.start()
    config = queue_config(world)
    submit_task(config, "first", "shared", target=1000)
    submit_task(config, "longer", "shared", target=2000)
    started_while_stuck = []

    def note():
        started_while_stuck.append(not gate.is_set())
        gate.set()

    soon(lambda: len(stream_records(config, "shared")) >= 2, note)

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert started_while_stuck == [True]


def test_a_resume_after_a_restart_on_a_held_session_launches_the_failed_task_again(world, monkeypatch):
    """I4：hold 下任务出错停住队列，控制端进程随后没了（会话留着）；修好原因、起新控制端认回会话、resume 一次，要在原会话
    上用新记号真起一次训练并走完，不能拿上一次留下的退出码又停住。"""
    failing = world.root / "fail-trainer"
    failing.touch()
    config = queue_config(world, policy="hold")
    path = str(write_config(config))
    submit_task(config, "flaky", "stream-a")
    Crash, restore_idle = crash_in_idle(monkeypatch)
    with pytest.raises(Crash):
        bounded(world, colab_control.Controller(config).run)
    restore_idle()
    state = controller_state(config)
    assert state["held"] and state["session"]["name"] in world.colab()["sessions"]
    old_token = state["current"]["launch"]
    failing.unlink()
    answers, resumed = [], []

    def resume_while_running():
        resumed.append(time.time())
        answers.append(colab_control.main(["resume", "--config", path]))

    def settled():
        # resume 之后：走完了，或者又停住了（停住的时刻晚于 resume）。
        state = controller_state(config)
        return resumed and (state["tasks"] or (state["held"] and state["held"]["at"] > resumed[0]))

    soon(lambda: controller_state(config)["idle_since"], resume_while_running)
    soon(settled, lambda: request_stop(config))

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = controller_state(config)
    assert answers == [0]
    assert [(record["name"], record["outcome"]) for record in state["tasks"]] == [("flaky", "complete")]
    assert state["tasks"][0]["launch"] != old_token
    assert [record["result"] for record in stream_records(config, "stream-a")] == ["error", "target_reached"]
    assert len(world.colab()["attempts"]) == 1


def test_a_recorded_session_found_gone_at_restart_counts_as_a_loss_for_the_current_tasks_stream(world):
    """I5：重启时记着的会话已经没了，按当前任务那条流记一次丢失；连着第 3 次、最新检查点没变就停下等作者，不再抢卡。"""
    config = queue_config(world)
    submit_task(config, "a", "s")
    (entry,) = (config.control_directory / "queue").glob("*.json")
    checkpoint = mirror_of(config, "s") / "checkpoints" / "checkpoint-000003-resume.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(json.dumps({"steps": 300}))
    current = {"id": entry.stem, "name": "a", "stream": "s", "launch": f"{entry.stem}.0000abcd", "task": json.loads(entry.read_text())}
    state = {
        "session": {"name": "neowmind-g0ne00-1-1", "started_at": time.time() - 60, "phase": "training", "balance_start": None},
        "current": current,
        "losses": {"count": 2, "checkpoint": checkpoint.name, "stream": "s"},
    }
    (config.control_directory / "control.json").write_text(json.dumps(state))

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert world.colab()["attempts"] == []
    assert "连续丢了 3 个会话" in controller_state(config)["halted"]["reason"]


def test_a_stop_requested_before_starting_on_an_idle_held_session_launches_nothing(world, monkeypatch):
    """I6：会话层记着一个空闲的 hold 会话、队列里有一件、stop 标记已经在：起控制端时先看 stop，停会话，那件留在队列里，
    一次训练都不起。"""
    config = queue_config(world, policy="hold")
    submit_task(config, "a", "stream-a")
    Crash, restore_idle = crash_in_idle(monkeypatch)
    with pytest.raises(Crash):
        bounded(world, colab_control.Controller(config).run)
    restore_idle()
    assert controller_state(config)["session"]["name"] in world.colab()["sessions"]
    submit_task(config, "b", "stream-b")
    request_stop(config)
    launches = []
    script = colab_control.Connection.script

    def recording(self, body, *arguments, timeout=600):
        if body == colab_control.LAUNCH_SCRIPT:
            launches.append(arguments)
        return script(self, body, *arguments, timeout=timeout)

    monkeypatch.setattr(colab_control.Connection, "script", recording)

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert launches == []
    assert world.colab()["sessions"] == [] and queued(config) == ["b"]
    assert "作者要求停下" in controller_state(config)["halted"]["reason"]


def test_logs_of_a_training_started_before_the_update_are_still_pulled_after_adoption(world, monkeypatch):
    """I7(a)：更新之前起的训练，日志在运行时根目录的 train-*.log、没有 train.task；新控制端认回之后照样把它拉回服务器。"""
    config = world.config(train_arguments=("--target-steps", "3000"))
    crash_after_launch(monkeypatch, config)
    state = control_state(config)
    old = {key: state[key] for key in ("halted", "completed", "session", "sessions", "losses", "grabbing")}
    for key in ("prepared", "tasks"):
        old["session"].pop(key, None)
    (config.run_directory / "control.json").write_text(json.dumps(old))
    (name,) = world.colab()["sessions"]
    runtime = world.root / "runtimes" / name
    (runtime / "train.task").unlink()
    (runtime / "train-001.log").write_text("pulled before\nwritten after the last pull\n")

    assert bounded(world, colab_control.Controller(config).run) == 0

    pulled = config.run_directory / "sessions" / name / "train-001.log"
    assert pulled.is_file() and "written after the last pull" in pulled.read_text()


def test_pulling_training_logs_does_not_overwrite_the_servers_own_session_logs(world):
    """I7(b)：运行时上的日志目录里有个同名的 packages.log（运行时上的文件别人也动得了），拉日志不能盖掉服务器会话目录里
    控制端自己写的那份。"""
    config = world.config()
    controller = colab_control.Controller(config)
    directory = config.run_directory / "sessions" / "neowmind-test-1"
    directory.mkdir(parents=True)
    (directory / "packages.log").write_text("written by the server")
    connection, runtime = open_runtime(world, config)
    try:
        logs = runtime / "logs" / config.stream
        logs.mkdir(parents=True)
        (logs / "packages.log").write_text("planted on the runtime")
        controller.pull(connection, directory)
    finally:
        connection.close()

    assert (directory / "packages.log").read_text() == "written by the server"


@pytest.mark.parametrize("stream", ["s[1]", "s]1", "[s"])
def test_a_stream_name_rsync_would_take_for_a_wildcard_is_refused_in_configs_and_task_descriptions(world, stream):
    """I9：rsync 在远端源路径里把方括号当通配符（同一会话上有 s[1] 和 s1 时，拉 s[1] 会拉到 s1 的、按 --delete 删掉自己的）。
    这样的流名在单流配置和任务描述里都不收。"""
    legacy = write_config(world.config(stream=stream))
    with pytest.raises(colab_control.ControlError, match="流名"):
        colab_control.Config.load(legacy)

    config = queue_config(world)
    path = config.home / "task.json"
    path.write_text(json.dumps({"name": "t", "stream": stream, "commit": "0" * 40, "train_arguments": ["--target-steps", "10"]}))
    assert colab_control.main(["submit", str(path), "--config", str(write_config(config))]) == 1
    assert queued(config) == []


def test_a_restore_interrupted_after_the_training_directory_was_made_keeps_the_mirror(world, monkeypatch):
    """I10：放回镜像时运行时上的训练目录已经建了、镜像还没传完，控制端没了；重启认回时不能把这个空目录当成更新的拉回来，
    服务器镜像里的原记录逐字节留着，之后照常接着训。"""
    config = world.config()
    record = config.mirror / "segment-0001" / "segment.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"segment": 1, "stream": config.stream, "result": "stopped", "started_at": 1.0, "ended_at": 2.0, "simulation_steps": 0}))
    original = record.read_bytes()
    rsync = colab_control.Connection.rsync

    class Crash(Exception):
        pass

    def crash_on_the_mirror(self, *arguments, **options):
        if arguments and arguments[0] == f"{config.mirror}/":
            raise Crash
        return rsync(self, *arguments, **options)

    monkeypatch.setattr(colab_control.Connection, "rsync", crash_on_the_mirror)
    with pytest.raises(Crash):
        bounded(world, colab_control.Controller(config).run)
    monkeypatch.setattr(colab_control.Connection, "rsync", rsync)
    (name,) = world.colab()["sessions"]
    assert (world.root / "runtimes" / name / "out" / config.stream).is_dir()

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert record.read_bytes() == original
    assert control_state(config)["completed"] and len(world.colab()["attempts"]) == 1


def test_a_current_task_whose_queue_file_cannot_be_read_for_a_moment_is_not_taken_for_cancelled(world):
    """I11：当前任务的队列文件一时读不了（目录照样可写）：不删它、不记 cancelled、不起后一件；读得了之后认出同一件。"""
    config = queue_config(world)
    submit_task(config, "a", "stream-a")
    submit_task(config, "b", "stream-b")
    first, _ = sorted((config.control_directory / "queue").glob("*.json"))
    controller = colab_control.Controller(config)
    controller.state.data["current"] = {"id": first.stem, "name": "a", "stream": "stream-a", "launch": None, "task": json.loads(first.read_text())}
    controller.state.save()
    picked = []
    first.chmod(0)
    try:
        try:
            picked.append(controller._current_task())
        except colab_control.ControlError:
            pass
    finally:
        # 当前代码会把读不了的那份当成撤掉、删掉它。
        if first.exists():
            first.chmod(0o644)
    try:
        assert first.exists()
        state = controller_state(config)
        assert state["tasks"] == [] and state["current"]["id"] == first.stem
        assert not (config.home / "runs" / "stream-b").exists()
        again = controller._current_task()
        assert again is not None and again.task["name"] == "a"
    finally:
        for worker in [*picked, controller.worker]:
            if worker is not None:
                worker.release_claim()


def test_status_after_a_release_halt_shows_no_running_task_but_still_the_failed_and_queued_ones(world):
    """I8：release 下任务出错、会话停了、控制端停下等作者：status 的 session 和 running 都是 null，出错的当前任务和
    排着的任务照样看得到。"""
    (world.root / "fail-trainer").touch()
    config = queue_config(world)
    submit_task(config, "broken", "stream-a")
    submit_task(config, "after", "stream-b")
    assert bounded(world, colab_control.Controller(config).run) == 0

    report = colab_control.status(config)

    assert report["session"] is None and report["running"] is None
    assert report["state"]["current"]["name"] == "broken" and "退出码 1" in report["state"]["halted"]["reason"]
    assert "after" in report["queued"]


def test_a_controller_that_cancelled_a_conflicting_task_leaves_the_owned_streams_files_alone(world):
    """I2r：控制端 A 管着流 shared、停着等作者（流层 owner 是 A），这条流有拉来还没传的暂存、账本里没有传过的项。另一个
    控制端 B（Drive 目标不同）投一件这条流上的任务，撞上冲突停下；作者撤掉这件、resume、再起 B：B 不能替 A 收这条流的
    尾，暂存、上传账本、两个 Drive 目标都不变。"""
    first = queue_config(world)
    run_directory = first.home / "runs" / "shared"
    staged = run_directory / "archive" / "segment-0001" / "segment.json"
    staged.parent.mkdir(parents=True)
    staged.write_text(json.dumps({"stream": "shared", "segment": 1, "started_at": 12345.0}))
    ledger_path = run_directory / "transfers.json"
    ledger_path.write_text(json.dumps({"pulled": {"segment-0001/segment.json": f"{staged.stat().st_size} 1"}, "uploaded": {}}))
    (run_directory / "control.json").write_text(json.dumps({"completed": None, "finishing": None, "owner": first.name}))
    staged_bytes, ledger, stream = staged.read_bytes(), ledger_path.read_text(), (run_directory / "control.json").read_text()
    other_drive = world.drive.parent / "drive-other"
    second = queue_config(world, name="other", drive=str(other_drive))
    path = str(write_config(second))
    submit_task(second, "b", "shared", target=200000)
    assert bounded(world, colab_control.Controller(second).run) == 0
    assert "shared" in controller_state(second)["halted"]["reason"]

    assert colab_control.main(["cancel", "b", "--config", path]) == 0
    assert colab_control.main(["resume", "--config", path]) == 0
    controller = colab_control.Controller(second)
    assert bounded(world, controller.run) == 0
    for thread in list(controller.finishers.values()):
        thread.join(30)

    assert staged.exists() and staged.read_bytes() == staged_bytes and ledger_path.read_text() == ledger
    assert json.loads((run_directory / "control.json").read_text())["owner"] == json.loads(stream)["owner"]
    for drive in (world.drive, other_drive):
        base = drive / "runs" / "shared"
        assert not base.exists() or not any(path.is_file() for path in base.rglob("*"))
    assert world.colab()["attempts"] == []


def test_a_continuation_submitted_while_the_previous_final_check_is_stuck_starts_on_the_same_session(world, monkeypatch):
    """I3r：hold 下只投了 A；A 走完、它的最终索引核对已在后台开始并卡住之后，才投同一条流上目标更大的 B：B 不等这次
    核对，在原会话上起训练。"""
    gate, entered = threading.Event(), threading.Event()
    read = colab_control.Drive.read

    def stuck_on_the_final_index(self, relative):
        if relative == "archive.json":
            entered.set()
            gate.wait(60)
        return read(self, relative)

    monkeypatch.setattr(colab_control.Drive, "read", stuck_on_the_final_index)
    # 兜底：控制端要是在等这次核对，B 要到这时才起。
    fallback = threading.Timer(20, gate.set)
    fallback.daemon = True
    fallback.start()
    config = queue_config(world, policy="hold")
    submit_task(config, "first", "shared", target=1000)
    started_while_stuck = []

    def note():
        started_while_stuck.append(not gate.is_set())
        gate.set()

    soon(entered.is_set, lambda: submit_task(config, "longer", "shared", target=2000))
    soon(lambda: len(stream_records(config, "shared")) >= 2, note)
    soon(lambda: len(controller_state(config)["tasks"]) == 2, lambda: request_stop(config))
    try:
        assert bounded(world, colab_control.Controller(config).run) == 0
    finally:
        gate.set()

    assert started_while_stuck == [True]
    assert [(record["name"], record["outcome"]) for record in controller_state(config)["tasks"]] == [("first", "complete"), ("longer", "complete")]
    assert len(world.colab()["attempts"]) == 1


def test_cancelling_a_failed_continuation_keeps_the_previous_tasks_final_check(world, monkeypatch):
    """N2：同一条流先 A 后目标更大的 B，B 的训练出错、确认退出后作者撤掉 B 再 resume；这条流在 Drive 上的最终索引一直
    缺着。A 仍是做完的任务，这条流留着 A 那个目标的 finishing（等最终索引核对），不能就此丢掉这次核对。"""

    class LosesTheIndexOfTheSharedStream(colab_control.Drive):
        def upload(self, source, relatives):
            if self.target.endswith("/runs/shared"):
                relatives = [relative for relative in relatives if relative != "archive.json"]
            super().upload(source, relatives)

    monkeypatch.setattr(colab_control, "Drive", LosesTheIndexOfTheSharedStream)
    launch = colab_control.Controller.launch
    failing = world.root / "fail-trainer"

    def only_the_continuation_fails(self, connection, session):
        if self.config.target_steps == 2000:
            failing.touch()
        else:
            failing.unlink(missing_ok=True)
        return launch(self, connection, session)

    monkeypatch.setattr(colab_control.Controller, "launch", only_the_continuation_fails)
    config = queue_config(world, policy="hold")
    path = str(write_config(config))
    submit_task(config, "first", "shared", target=1000)
    submit_task(config, "longer", "shared", target=2000)
    answers = []

    def cancel_then_resume():
        answers.append(colab_control.main(["cancel", "longer", "--config", path]))
        answers.append(colab_control.main(["resume", "--config", path]))

    soon(lambda: controller_state(config)["held"], cancel_then_resume)
    soon(lambda: [record["outcome"] for record in controller_state(config)["tasks"]] == ["complete", "cancelled"], lambda: request_stop(config))
    controller = colab_control.Controller(config)

    assert bounded(world, controller.run) == 0
    for thread in list(controller.finishers.values()):
        thread.join(30)

    assert answers == [0, 0]
    state = controller_state(config)
    assert [(record["name"], record["outcome"]) for record in state["tasks"]] == [("first", "complete"), ("longer", "cancelled")]
    assert [record["result"] for record in stream_records(config, "shared")] == ["target_reached", "error"]
    shared = stream_state(config, "shared")
    assert shared["completed"] is None and shared["finishing"] is not None and shared["finishing"]["target_steps"] == 1000


# ---- 播报：抢到卡、任务结束、放卡推到另一个 Kuma 监控 ----


MAIN_PUSH = "https://kuma.invalid/api/push/main"
INFO_PUSH = "https://kuma.invalid/api/push/info"


def push_urls(world, *, info=True):
    """主监控和播报监控的地址文件（播报的可以不配）。"""
    home = world.config().home
    (home / "kuma-main").write_text(MAIN_PUSH + "\n")
    urls = {"push_url_file": home / "kuma-main"}
    if info:
        (home / "kuma-info").write_text(INFO_PUSH + "\n")
        urls["info_push_url_file"] = home / "kuma-info"
    return urls


def record_pushes(monkeypatch, behave=None):
    """不真的推：记下推到哪个地址、什么状态、什么说明。behave(url) 可以让某次推送出错或者挂住。播报的间隔调短。"""
    monkeypatch.setattr(colab_control.Broadcaster, "gap", 0.05)
    monkeypatch.setattr(colab_control.Broadcaster, "timeout", 0.2)
    pushes = []
    lock = threading.Lock()

    def push(url, status, message, *, timeout=15):
        with lock:
            pushes.append((url, status, message))
        if behave is not None:
            behave(url)

    monkeypatch.setattr(colab_control, "kuma_push", push)
    return pushes


def test_with_an_info_monitor_the_grab_each_task_end_and_the_release_are_announced(world, monkeypatch):
    pushes = record_pushes(monkeypatch)
    launch = colab_control.Controller.launch
    failing = world.root / "fail-trainer"

    def only_stream_b_fails(self, connection, session):
        if self.config.stream == "stream-b":
            failing.touch()
        else:
            failing.unlink(missing_ok=True)
        return launch(self, connection, session)

    monkeypatch.setattr(colab_control.Controller, "launch", only_stream_b_fails)
    config = queue_config(world, policy="hold", **push_urls(world))
    path = str(write_config(config))
    submit_task(config, "first", "stream-a")
    submit_task(config, "broken", "stream-b")
    answers = []
    # 第二件出错、队列停住后撤掉它；撤掉记下之后让控制端停下（放卡）。
    soon(lambda: controller_state(config)["held"], lambda: answers.append(colab_control.main(["cancel", "broken", "--config", path])))
    soon(lambda: [record["outcome"] for record in controller_state(config)["tasks"]] == ["complete", "cancelled"], lambda: request_stop(config))
    controller = colab_control.Controller(config)

    assert bounded(world, controller.run) == 0

    assert answers == [0]
    (session,) = [entry["name"] for entry in controller_state(config)["sessions"]]
    info = [(status, message) for url, status, message in pushes if url == INFO_PUSH]
    # 每条先推 up 拉回 UP，再 down 带说明，最后推回 up。
    assert info == [pair for _, message in info[1::3] for pair in (("up", "准备播报"), ("down", message), ("up", "播报完"))] and len(info) == 15
    grabbed, done, failed, cancelled, released = [message for status, message in info if status == "down"]
    assert grabbed.startswith(f"抢到 G4：会话 {session}，这一轮抢了 ") and grabbed.endswith("失败 0 次")
    assert done.startswith("任务 first 走完：走到 1000 模拟步，用了 ") and "余额 100.0 单元" in done
    assert failed.startswith("任务 broken 出错：走到 ") and "用了 " in failed and "余额 100.0 单元" in failed and "退出码 1" in failed
    assert cancelled.startswith("任务 broken 撤掉：走到 ") and "余额 100.0 单元" in cancelled
    assert released.startswith(f"放卡：会话 {session} 开了 ") and "这个会话花了 0.0 单元，余额 100.0 单元" in released
    # 主监控收到的照旧只是出事时的那几条 down：队列停住、停住时空着的提醒、停下等作者；播报的正文一条都没混进去。
    main = [(status, message) for url, status, message in pushes if url == MAIN_PUSH]
    assert [status for status, _ in main] == ["down"] * 3
    paused, idle, halted = [message for _, message in main]
    assert paused.startswith("队列停住了：") and "退出码 1" in paused and "cancel broken" in paused
    assert idle.startswith("队列停住了（") and f"留着 {session}：空到 60 分钟放卡" in idle
    assert halted == "停下等作者：作者要求停下：没有在做的任务，停会话"
    assert not {grabbed, done, failed, cancelled, released} & {message for _, message in main}
    assert {url for url, _, _ in pushes} == {MAIN_PUSH, INFO_PUSH}


def test_without_an_info_monitor_nothing_is_announced(world, monkeypatch):
    pushes = record_pushes(monkeypatch)
    config = world.config(**push_urls(world, info=False))
    controller = colab_control.Controller(config)

    assert bounded(world, controller.run) == 0

    assert control_state(config)["completed"]
    # 只有主监控收到正常收场停心跳时的那一条 down。
    assert len(pushes) == 1 and pushes[0][:2] == (MAIN_PUSH, "down") and pushes[0][2].startswith("这一遍走完了：")


@pytest.mark.parametrize("trouble", ["fails", "hangs"])
def test_an_info_monitor_that_fails_or_hangs_does_not_hold_up_the_controller(world, monkeypatch, trouble):
    released = threading.Event()
    pushers = set()

    def behave(url):
        if url != INFO_PUSH:
            return
        pushers.add(threading.current_thread())
        if trouble == "fails":
            raise OSError("connection refused")
        released.wait(60)

    pushes = record_pushes(monkeypatch, behave)
    # 单流配置也播报。
    config = world.config(**push_urls(world))
    controller = colab_control.Controller(config)
    try:
        assert bounded(world, controller.run) == 0

        state = control_state(config)
        assert state["completed"] and state["halted"] is None and len(world.colab()["attempts"]) == 1
        attempted = [(status, message) for url, status, message in pushes if url == INFO_PUSH]
        if trouble == "fails":
            # 每条都试着推了（推不出去不重试、也不丢下后面的）。
            assert attempted == [("up", "准备播报")] * 3
        else:
            assert attempted == [("up", "准备播报")]
        main = [(status, message) for url, status, message in pushes if url == MAIN_PUSH]
        assert len(main) == 1 and main[0][0] == "down" and main[0][1].startswith("这一遍走完了：")
    finally:
        # 先放开挂住的推送、等播报线程推完剩下的退出，再撤掉替身。
        released.set()
        for thread in pushers:
            thread.join(30)


def info_downs(pushes):
    return [message for url, status, message in pushes if url == INFO_PUSH and status == "down"]


def test_cancelling_a_queued_task_that_never_started_is_announced_once(world, monkeypatch):
    """A1：A 在训练时撤掉排着、还没开始的 B：播报监控恰好收到 B 的一组 down/up（任务名、撤掉、模拟步、没起过训练、余额），
    A 照常做完。"""
    pushes = record_pushes(monkeypatch)
    config = queue_config(world, **push_urls(world))
    path = str(write_config(config))
    submit_task(config, "a", "stream-a", target=5000)
    submit_task(config, "b", "stream-b")
    answers = []
    soon(
        lambda: controller_state(config)["session"]["phase"] == "training" and controller_state(config)["current"]["name"] == "a",
        lambda: answers.append(colab_control.main(["cancel", "b", "--config", path])),
    )

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert answers == [0]
    assert [(record["name"], record["outcome"]) for record in controller_state(config)["tasks"]] == [("a", "complete")]
    info = [(status, message) for url, status, message in pushes if url == INFO_PUSH]
    assert [status for status, _ in info] == ["up", "down", "up"] * (len(info) // 3) and len(info) % 3 == 0
    # 每条播报的 down 前面都先推了一次 up：监控超时判了 DOWN 时，这条 down 仍是一次状态变化，Kuma 会通知。
    assert all(index > 0 and info[index - 1] == ("up", "准备播报") for index, (status, _) in enumerate(info) if status == "down")
    about_b = [message for message in info_downs(pushes) if message.startswith("任务 b ")]
    assert len(about_b) == 1
    (cancelled,) = about_b
    assert cancelled.startswith("任务 b 撤掉：走到 ") and "模拟步" in cancelled and "没起过训练" in cancelled and "余额 100.0 单元" in cancelled
    assert any(message.startswith("任务 a 走完") for message in info_downs(pushes))


def test_a_probe_announces_the_simulation_steps_of_its_last_segment(world, monkeypatch, tmp_path):
    """A2：以 probe_finished 收场、不写检查点的短跑，播报里的模拟步是它最后那个训练段记录的 simulation_steps，不是
    检查点走到的 0。"""
    pushes = record_pushes(monkeypatch)
    trainer = tmp_path / "probe-trainer"
    body = PROBE_TRAINER.replace("GAMES", "0").replace("INDEX", "True").replace('"simulation_steps": 0', '"simulation_steps": 4321')
    trainer.write_text(body)
    trainer.chmod(0o755)
    install_trainer(monkeypatch, trainer)
    config = world.config(**push_urls(world))

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert control_state(config)["completed"]
    assert segment_records(config)[-1]["simulation_steps"] == 4321
    (done,) = [message for message in info_downs(pushes) if message.startswith(f"任务 {config.stream} ")]
    assert done.startswith(f"任务 {config.stream} 走完：走到 4321 模拟步")


def test_a_last_task_whose_final_index_does_not_check_out_after_the_release_is_announced_as_failed(world, monkeypatch):
    """A3：release 下最后一件走完、放卡以后 Drive 上的最终索引核对没过：控制端照旧停下等作者；播报监控收到这件的一条
    "出错"（任务名、出错、模拟步、余额、存档的问题），没有"走完"。"""

    class LosesTheFinalIndex(colab_control.Drive):
        def upload(self, source, relatives):
            super().upload(source, [relative for relative in relatives if relative != "archive.json"])

    monkeypatch.setattr(colab_control, "Drive", LosesTheFinalIndex)
    pushes = record_pushes(monkeypatch)
    config = world.config(**push_urls(world))

    assert bounded(world, colab_control.Controller(config).run) == 0

    state = control_state(config)
    assert state["completed"] is None and "存档不完整" in state["halted"]["reason"]
    about = [message for message in info_downs(pushes) if message.startswith(f"任务 {config.stream} ")]
    assert len(about) == 1
    (failed,) = about
    assert failed.startswith(f"任务 {config.stream} 出错：走到 ") and "模拟步" in failed and "余额 100.0 单元" in failed and "存档不完整" in failed


def test_announcements_left_by_cancel_are_all_pushed_before_close_returns(tmp_path, monkeypatch):
    """C1：控制端之外留下的 4 条播报，播报线程一次取出之后才开始推；这时 close() 也要等它们各推完一组 down/up（顺序
    不变）才返回，不能只等了第一条就走、剩下的丢掉。"""
    pushes = []
    threads = set()

    def push(url, status, message, *, timeout=15):
        threads.add(threading.current_thread())
        pushes.append((status, message))

    monkeypatch.setattr(colab_control, "kuma_push", push)
    inbox = tmp_path / "announcements"
    inbox.mkdir()
    texts = [f"任务 t{number} 撤掉" for number in range(4)]
    for number, text in enumerate(texts):
        (inbox / f"{1000 + number}.txt").write_text(text)
    broadcaster = colab_control.Broadcaster(INFO_PUSH, inbox)
    broadcaster.gap = 0.05
    broadcaster.timeout = 0.005
    try:
        broadcaster.watch()
        wait_until(lambda: ("down", texts[0]) in pushes, timeout=10)

        broadcaster.close()

        expected = [pair for text in texts for pair in (("up", "准备播报"), ("down", text), ("up", "播报完"))]
        assert pushes[: len(expected)] == expected
    finally:
        for thread in threads:
            thread.join(10)


# 普通训练段以退出码 1 收场：计步对不上账，不写检查点；训练段记录里的累计步数比检查点走到的多。
UNBOOKED_TRAINER = r'''#!/usr/bin/env python3
import json, os, shutil, sys, time
from pathlib import Path
if sys.argv[1:3] == ["-m", "neowmind.retention"]:
    sys.exit(0)
a = sys.argv[3:]
out = Path(a[a.index("--out") + 1]); stream = a[a.index("--stream") + 1]
archive = Path(os.environ["NEOWMIND_ARCHIVE_DIR"]) / "runs" / stream
number = len([path for path in out.glob("segment-*") if path.is_dir()]) + 1
segment = out / f"segment-{number:04d}"
segment.mkdir(parents=True)
now = time.time()
record = {"segment": number, "stream": stream, "result": "error", "detail": "计步对不上账，不写评测检查点", "simulation_steps": 2000, "started_at": now, "ended_at": now}
(segment / "segment.json").write_text(json.dumps(record))
(archive / segment.name).mkdir(parents=True, exist_ok=True)
shutil.copy2(segment / "segment.json", archive / segment.name / "segment.json")
sys.exit(1)
'''


def test_a_training_that_failed_without_a_checkpoint_announces_the_steps_its_checkpoints_reached(world, monkeypatch, tmp_path):
    """C2：普通训练出错、没写检查点时，播报的模拟步仍是检查点走到的（1000），不是那个训练段记录里没记上账的 2000。"""
    # 先照常走到 1000：镜像里留下 1000 步的检查点和索引。
    first = world.config(train_arguments=("--target-steps", "1000"))
    assert bounded(world, colab_control.Controller(first).run) == 0
    assert control_state(first)["completed"] and colab_control.reached_steps(first.mirror) == 1000
    trainer = tmp_path / "unbooked-trainer"
    trainer.write_text(UNBOOKED_TRAINER)
    trainer.chmod(0o755)
    install_trainer(monkeypatch, trainer)
    pushes = record_pushes(monkeypatch)
    config = world.config(train_arguments=("--target-steps", "3000"), **push_urls(world))

    assert bounded(world, colab_control.Controller(config).run) == 0

    assert "退出码 1" in control_state(config)["halted"]["reason"]
    assert segment_records(config)[-1]["simulation_steps"] == 2000
    (failed,) = [message for message in info_downs(pushes) if message.startswith(f"任务 {config.stream} ")]
    assert failed.startswith(f"任务 {config.stream} 出错：走到 1000 模拟步")
