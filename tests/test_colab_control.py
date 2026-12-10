"""从服务器管 Colab 训练的控制端：用假的 colab CLI、ssh 和训练程序在本机走一遍。

假的 colab 把每台运行时当成一个本地目录；假的 ssh 只认控制端起的那条主连接，在那个目录里执行命令（命令里的运行时
根目录换成这个目录）；假的训练程序照训练程序的约定写训练段、检查点，收场时照留存的约定归档并清训练目录。Drive 是
rclone 写的一个本地目录。
"""

import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import colab_control  # noqa: E402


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
        path.write_text(json.dumps(state))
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
# drive-cat-fail-once 时下一次读文件失败一次；带着 drive-touch-fail 时试写失败（别的照常）。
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
exec rclone "$@"
'''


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
    (home / "packages" / "neowmind-host.tar.gz").write_bytes(b"host package")
    (home / "packages" / "sts2-v0.111.1.tar").write_bytes(b"game package" * 1000)
    (home / "key").write_text("key")
    trainer = tools / "trainer"

    def setup_runtime(self, connection, directory):
        connection.run(f"mkdir -p {REMOTE_ROOT}/src/.venv/bin && cp {trainer} {REMOTE_ROOT}/src/.venv/bin/python")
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
                (fake / "colab.json").write_text(json.dumps(state))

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
    assert controller._transfers() == {"pulled": {"run.json": "5 2"}, "uploaded": {}}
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


def test_a_drive_archive_of_another_run_under_the_same_stream_name_is_not_overwritten(world):
    config = world.config()
    theirs = world.drive / "runs" / config.stream / "segment-0001" / "segment.json"
    theirs.parent.mkdir(parents=True)
    theirs.write_text(json.dumps({"stream": config.stream, "segment": 1, "started_at": 12345.0}))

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
