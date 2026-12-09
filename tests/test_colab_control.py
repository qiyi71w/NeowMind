"""从服务器管 Colab 训练的控制端：用假的 colab CLI、ssh 和训练程序在本机走一遍。

假的 colab 把每台运行时当成一个本地目录；假的 ssh 只认控制端起的那条主连接，在那个目录里执行命令（命令里的运行时
根目录换成这个目录）；假的训练程序照训练程序的约定写训练段、检查点，收场时照留存的约定归档并清训练目录。Drive 是
rclone 写的一个本地目录。
"""

import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import colab_control  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("rclone") is None or shutil.which("rsync") is None, reason="要 rclone 和 rsync")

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
        if len(state["attempts"]) <= state.get("fail_first", 0):
            return "busy"
        state["sessions"].append(name)
        (root / "runtimes" / name).mkdir(parents=True)
        return "ok"
    result = update(change)
    if result == "ok":
        print(f"[colab] Session '{name}' created")
        sys.exit(0)
    if result == "auth":
        print("[colab] HTTP 401 Enter the authorization code")
        sys.exit(1)
    print("[colab] HTTP 503: no capacity; accept the Terms of Service")
    sys.exit(1)
if command == "sessions":
    for name in json.loads((root / "colab.json").read_text())["sessions"]:
        print(f"[{name}] endpoint-{name} G4 GPU")
    sys.exit(0)
if command == "stop":
    name = arguments[arguments.index("-s") + 1]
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
    if not alive(name):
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

arguments = sys.argv[3:]
def option(name):
    return arguments[arguments.index(name) + 1]
out = Path(option("--out"))
stream = option("--stream")
target = int(option("--target-steps"))
runtime = Path(os.environ["NWM_ROOT"])
archive = Path(os.environ["NEOWMIND_ARCHIVE_DIR"]) / "runs" / stream
fail = (runtime.parent.parent / "fail-trainer").exists()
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
record = {"segment": number, "stream": stream, "result": None, "simulation_steps": steps, "started_from": found[-1].name if found else None}
write(segment / "segment.json", record)

stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(True))

def archive_and_prune():
    # 像留存那样在训练目录的 archive.json 里记下打过的包：包还在存档里就不再打，不在了就另打一个带序号的。
    state_path = out / "archive.json"
    packed = read(state_path) if state_path.exists() else {}
    for path in sorted(out.rglob("*")):
        relative = path.relative_to(out)
        if path.is_dir() and (path.name in BULK or relative.parent.name == "host-builds"):
            tars = packed.get(str(relative), [])
            if tars and (archive / tars[-1]).exists():
                continue
            name = f"{relative}.tar.zst" if not tars else f"{relative}.{len(tars) + 1}.tar.zst"
            (archive / name).parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive / name, "w") as file:
                file.add(path, arcname=path.name)
            packed[str(relative)] = [*tars, name]
        elif path.is_file() and not set(relative.parts) & {*BULK, "host-builds"} and path != state_path:
            target = archive / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    write(state_path, packed)
    for directory in sorted(out.glob("segment-*")):
        for name in BULK:
            shutil.rmtree(directory / name, ignore_errors=True)

def finish(result, code):
    write(segment / "segment.json", {**record, "result": result, "simulation_steps": steps, "ended_at": time.time()})
    archive_and_prune()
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


@pytest.fixture
def world(tmp_path, monkeypatch):
    """假的 Colab、服务器上的目录和配置。"""
    fake = tmp_path / "colab"
    (fake / "runtimes").mkdir(parents=True)
    (fake / "colab.json").write_text(json.dumps({"attempts": [], "sessions": [], "stopped": []}))
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, body in (("colab", FAKE_COLAB), ("ssh", FAKE_SSH), ("trainer", FAKE_TRAINER)):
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
            )
            values.update(changes)
            return colab_control.Config(**values)

        def colab(self):
            return json.loads((fake / "colab.json").read_text())

        def set_colab(self, **changes):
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
    for path in segments:
        for name in ("segment.json", "records.tar.zst", "ledgers.tar.zst", "logs.tar.zst"):
            assert f"{path.name}/{name}" in files
    assert [name for name in files if name.startswith("host-builds/")] == ["host-builds/0123456789abcdef.tar.zst"]
    kept = sorted(path.name for path in (config.mirror / "checkpoints").iterdir())
    assert [name for name in files if name.startswith("checkpoints/")] == [f"checkpoints/{name}" for name in kept]
    # 服务器上只留宿主构建的包，其余传完就删了。
    staged = sorted(path.relative_to(config.stage).as_posix() for path in config.stage.rglob("*") if path.is_file())
    assert staged == ["host-builds/0123456789abcdef.tar.zst"]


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
    # 已经在路上的请求不算；授权出错之后哪一路都没再发新的。
    assert all(name.endswith("-1") for name in world.colab()["attempts"])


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
    ("code", "record", "requested", "outcome"),
    [
        (0, {"segment": 3, "result": "target_reached"}, None, "complete"),
        (0, {"segment": 3, "result": "stopped"}, "rotate", "continue"),
        (0, {"segment": 3, "result": "stopped"}, None, "continue"),
        (0, {"segment": 3, "result": "stopped", "stop_reason": "训练目录所在的盘只剩 9.0 GiB"}, "rotate", "halt"),
        (3, {"segment": 3, "result": "ambiguous_step", "detail": "宿主 4 退出"}, None, "halt"),
        (1, {"segment": 3, "result": "checkpoint_refused"}, "rotate", "halt"),
        (4, {"segment": 3, "result": "target_reached"}, None, "halt"),
        # 停下的信号和走到目标撞在一起：走到了目标就是走完了，不再起一台。
        (0, {"segment": 3, "result": "target_reached"}, "rotate", "complete"),
        (0, {"checkpoint": "<out>/checkpoints/checkpoint-000009-evaluation.pt", "result": "stopped"}, "rotate", "continue"),
        (0, {"checkpoint": "<out>/checkpoints/checkpoint-000009-evaluation.pt", "result": "completed"}, "rotate", "complete"),
    ],
)
def test_what_happens_after_the_training_command_exits(code, record, requested, outcome):
    assert colab_control.judge_exit(code, record, requested)[0] == outcome


def test_the_judged_record_is_the_one_that_ended_last_among_segments_and_evaluation_sessions(tmp_path):
    (tmp_path / "segment-0002").mkdir()
    (tmp_path / "segment-0002" / "segment.json").write_text(json.dumps({"segment": 2, "result": "target_reached", "ended_at": 10}))
    (tmp_path / "evaluations" / "checkpoint-000009-evaluation").mkdir(parents=True)
    session = tmp_path / "evaluations" / "checkpoint-000009-evaluation" / "session-0001.json"
    session.write_text(json.dumps({"checkpoint": "checkpoint-000009-evaluation.pt", "result": "stopped", "ended_at": 20}))

    assert colab_control.judge_exit(0, colab_control.newest_record(tmp_path), "rotate")[0] == "continue"
