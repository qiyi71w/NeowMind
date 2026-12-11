"""评测：三个种子池、评测点上停下训练留评测检查点、评测模式按齐步走评完再接着训、按组补评、最终那一遍的放行。

进程是真的（主控、采样端、学习端、评测端），宿主是假宿主（tests/fake_host.py），都在 CPU 上。评测点用只给测试的
--evaluation-interval-steps 挪到 600 步；开发池前 500 个种子、两个进阶共 1,000 局照真的数。假宿主只对进程、协议、
文件这一层算证据：真宿主和显卡上的评测不在这里。常规评测要过准入：命令都带上测试用的资格检查点和通过记录
（tests/qualified.py）；准入、复评和资格生成本身的验收在 tests/test_qualification.py。
"""

import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from fake_host import make_fake_host
from qualified import Qualified
from neowmind import train as train_module
from neowmind.checkpoint import list_checkpoints, read_checkpoint, write_checkpoint
from neowmind.evaluation import (
    ADMITTED_BY,
    RUN_EXPLORATION,
    RUN_FINAL,
    RUN_FIXING,
    RUN_TRIAL,
    action_seed,
    evaluation_pools,
    next_stop,
    run_id,
    summarize,
)
from neowmind.evaluation_pools import (
    DEVELOPMENT,
    EXPLORATION,
    POOL_SHA256,
    POOL_SIZES,
    SEALED,
    PoolError,
    derive_pools,
    load_pools,
    pool_file,
)
from neowmind.host_protocol import SEED_ALPHABET
from neowmind.qualification import keep_round
from neowmind.step_account import read_ledger
from neowmind.training_seeds import TrainingSeeds, training_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
HOSTS = 4
GROUP = 4
INTERVAL = 600
POOLS = load_pools()
QUALIFIED: Qualified  # 下面的夹具填上：这个模块的命令都用它的资格检查点、通过记录和假游戏目录


@pytest.fixture(scope="module", autouse=True)
def qualification(qualified: Qualified) -> None:
    global QUALIFIED
    QUALIFIED = qualified


def command(module: str, fake_host: Path, *extra: str) -> list[str]:
    return [
        sys.executable, "-m", f"neowmind.{module}", "--host", str(fake_host),
        "--hosts", str(HOSTS), "--group-size", str(GROUP), "--device", "cpu", "--no-fp16", "--min-free-gb", "0",
        *QUALIFIED.arguments(), *extra,
    ]  # fmt: skip


def train_command(fake_host: Path, out: Path, target: int, *extra: str) -> list[str]:
    return command(
        "train", fake_host,
        "--out", str(out), "--stream", "eval-stream", "--target-steps", str(target),
        "--no-compile", "--network", "128x4", "--batch-decisions", "256", "--common-length", "10", "--evaluation-interval-steps", str(INTERVAL), *extra,
    )  # fmt: skip


def environment(**behaviour: object) -> dict[str, str]:
    return QUALIFIED.environment(**behaviour)


def train(fake_host: Path, out: Path, target: int, *extra: str, **behaviour: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        train_command(fake_host, out, target, *extra), cwd=REPO_ROOT, env=environment(**behaviour), timeout=600, capture_output=True, text=True
    )


def evaluate(fake_host: Path, checkpoint: Path, *extra: str, **behaviour: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        command("evaluate", fake_host, "--checkpoint", str(checkpoint), *extra),
        cwd=REPO_ROOT,
        env=environment(**behaviour),
        timeout=600,
        capture_output=True,
        text=True,
    )


def results(out: Path, name: str) -> Path:
    return out / "evaluations" / Path(name).stem


def groups(directory: Path) -> dict[str, dict]:
    return {path.stem: json.loads(path.read_text()) for path in sorted((directory / "groups").glob("*.json"))}


def wait_for(process: subprocess.Popen, ready, what: str, within: float = 300.0) -> None:
    deadline = time.monotonic() + within
    while not ready():
        assert process.poll() is None, f"等{what}时训练程序先退出了"
        assert time.monotonic() < deadline, f"没等到{what}"
        time.sleep(0.02)


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory) -> Path:
    """从零训到第一个评测点（600 步）：留下评测检查点，评完开发池前 500 个种子的两个进阶。各测试拷一份去接着用。"""
    directory = tmp_path_factory.mktemp("evaluated")
    done = train(make_fake_host(directory), directory / "out", INTERVAL)
    assert done.returncode == 0, done.stderr
    return directory / "out"


@pytest.fixture
def copied(evaluated: Path, tmp_path: Path) -> Path:
    out = tmp_path / "out"
    shutil.copytree(evaluated, out)
    return out


@pytest.fixture
def fake_host(tmp_path: Path) -> Path:
    return make_fake_host(tmp_path)


# ---- 种子池 ----


def test_the_seed_files_are_what_the_script_derives_and_the_pools_are_disjoint(tmp_path):
    derived = derive_pools()
    for name, seeds in derived.items():
        assert pool_file(name).read_bytes() == "".join(f"{seed}\n" for seed in seeds).encode()
        assert hashlib.sha256(pool_file(name).read_bytes()).hexdigest() == POOL_SHA256[name]
        assert len(seeds) == len(set(seeds)) == POOL_SIZES[name]
        assert all(len(seed) == 12 and set(seed) <= set(SEED_ALPHABET) for seed in seeds)
    assert not set(derived[DEVELOPMENT]) & set(derived[EXPLORATION])
    assert not (set(derived[DEVELOPMENT]) | set(derived[EXPLORATION])) & set(derived[SEALED])
    # 生成脚本写出来的和仓库里的逐字节相同。
    done = subprocess.run([sys.executable, "-m", "neowmind.evaluation_pools", "write", "--directory", str(tmp_path)], cwd=REPO_ROOT, capture_output=True)
    assert done.returncode == 0
    assert all((tmp_path / f"{name}.txt").read_bytes() == pool_file(name).read_bytes() for name in POOL_SIZES)


def test_a_changed_seed_file_is_refused(tmp_path):
    for name in POOL_SIZES:
        shutil.copy(pool_file(name), tmp_path / f"{name}.txt")
    seeds = (tmp_path / "sealed.txt").read_text().splitlines()
    seeds[7] = seeds[8]
    (tmp_path / "sealed.txt").write_text("".join(f"{seed}\n" for seed in seeds))

    with pytest.raises(PoolError, match="sealed"):
        load_pools(tmp_path)


def test_a_training_seed_that_is_an_evaluation_seed_is_skipped_and_counted():
    clash = training_seed("eval-stream", 2)
    seeds = TrainingSeeds("eval-stream", excluded=frozenset({clash}) | frozenset(POOLS[SEALED]))

    taken = [seeds.take()[0] for _ in range(4)]

    assert taken == [0, 1, 3, 4] and seeds.skipped == [2] and seeds.count == 5


# ---- 评测点和各点读的池 ----


@pytest.mark.parametrize(
    "kind, steps, expected",
    [
        (RUN_TRIAL, 50_000_000, [(DEVELOPMENT, 500)]),
        (RUN_TRIAL, 500_000_000, [(DEVELOPMENT, 500)]),
        (RUN_FIXING, 500_000_000, [(DEVELOPMENT, 500)]),
        (RUN_EXPLORATION, 400_000_000, [(DEVELOPMENT, 500)]),
        (RUN_EXPLORATION, 430_000_000, [(EXPLORATION, 2_000), (DEVELOPMENT, 500)]),
        (RUN_EXPLORATION, 500_000_000, [(DEVELOPMENT, 500)]),
        (RUN_FINAL, 430_000_000, [(DEVELOPMENT, 500)]),
        (RUN_FINAL, 450_000_000, [(DEVELOPMENT, 500)]),
        (RUN_FINAL, 500_000_000, [(SEALED, 4_000), (DEVELOPMENT, 500)]),
        (RUN_FINAL, 750_000_000, [(SEALED, 4_000), (DEVELOPMENT, 500)]),
        (RUN_FINAL, 800_000_000, [(DEVELOPMENT, 500)]),
        (RUN_FINAL, 3_000_000_000, [(SEALED, 4_000), (DEVELOPMENT, 500)]),
    ],
)
def test_only_the_final_run_reads_the_sealed_pool_and_only_the_end_of_an_exploration_run_reads_the_exploration_pool(kind, steps, expected):
    assert list(evaluation_pools(kind, steps)) == expected


@pytest.mark.parametrize(
    "kind, steps, target, expected",
    [
        (RUN_TRIAL, 0, 75_000_000, (50_000_000, True)),
        (RUN_TRIAL, 50_000_000, 75_000_000, (75_000_000, False)),
        (RUN_EXPLORATION, 400_000_000, 430_000_000, (430_000_000, True)),
        (RUN_FINAL, 450_000_000, 3_000_000_000, (500_000_000, True)),
        (RUN_FINAL, 700_000_000, 3_000_000_000, (750_000_000, True)),
    ],
)
def test_a_segment_stops_at_the_next_evaluation_point_or_the_target(kind, steps, target, expected):
    assert next_stop(kind, steps, target) == expected


@pytest.mark.parametrize(
    "extra, reason",
    [
        (("--run-kind", "exploration"), "评测点不能改"),
        (("--run-kind", "final", "--evaluation-interval-steps", "50000000", "--target-steps", "3000000001"), "最多走到"),
    ],
)
def test_formal_runs_keep_their_evaluation_points_and_ends(tmp_path, fake_host, extra, reason):
    done = subprocess.run(train_command(fake_host, tmp_path / "out", INTERVAL, *extra), cwd=REPO_ROOT, capture_output=True, text=True)

    assert done.returncode == 2 and reason in done.stderr and not (tmp_path / "out").exists()


# ---- 评测点上停下、评完 ----


def test_at_an_evaluation_point_training_stops_on_the_target_leaves_an_evaluation_checkpoint_and_evaluates_it(evaluated):
    out = evaluated
    assert [(kind, path.name) for _, kind, path in list_checkpoints(out / "checkpoints")] == [("evaluation", "checkpoint-000001-evaluation.pt")]
    checkpoint = read_checkpoint(out / "checkpoints" / "checkpoint-000001-evaluation.pt")
    assert checkpoint["state"]["simulation_steps"] == INTERVAL and checkpoint["identity"]["structure"]["run_kind"] == RUN_TRIAL
    segment = json.loads((out / "segment-0001" / "segment.json").read_text())
    assert (segment["result"], segment["simulation_steps"], segment["evaluation_point"], segment["skipped_training_seeds"]) == ("target_reached", INTERVAL, True, 0)
    # 落盘的训练段记录带着前向实际最多的过注意力条数：假宿主的战斗帧 1 个全局槽 + 5 个池化槽 + 3 条记录。
    assert segment["attention_count_max"] == 9
    assert sum(read_ledger(path).completed for path in (out / "segment-0001" / "ledgers").iterdir()) == INTERVAL

    directory = results(out, "checkpoint-000001-evaluation.pt")
    found = groups(directory)
    assert len(found) == 2 * 500 // GROUP
    seeds = POOLS[DEVELOPMENT]
    for ascension in (10, 0):
        for index in range(500 // GROUP):
            group = found[f"development-a{ascension:02d}-g{index:04d}"]
            assert (group["pool"], group["ascension"], group["group"], group["simulation_steps"]) == (DEVELOPMENT, ascension, index, INTERVAL)
            assert group["settings"]["group_size"] == GROUP and group["forwards"] == 6
            # 假宿主的战斗帧过注意力 1 个全局槽 + 5 个池化槽 + 3 条记录，是这一组里最长的帧。
            assert group["attention_count_max"] == 9
            # 槽位按种子的序号固定：第 j 局是这一组的第 j 个种子。
            expected = [(index * GROUP + j, seeds[index * GROUP + j]) for j in range(GROUP)]
            assert [(run["seed_index"], run["seed"]) for run in group["runs"]] == expected
            assert all(run["ascension"] == ascension and run["end_reason"] == "death" and run["steps"] == 12 for run in group["runs"])

    summary = json.loads((directory / "summary.json").read_text())
    assert summary["complete"] and summary["run_kind"] == RUN_TRIAL
    for ascension in ("ascension_0", "ascension_10"):
        reading = summary["pools"][DEVELOPMENT][ascension]
        assert (reading["runs"], reading["victories"], reading["host_crashes"], reading["step_limit_runs"]) == (500, 0, 0, 0)
        assert reading["mean_total_floor"] == 6 and reading["evaluation_steps"] == 500 * 12
        assert reading["attention_count_max"] == 9

    # 每局留下对局记录、房间末的状态摘要和每一步的决策细节：每一步按这一步的概率抽，随机数的起点只由这一局的种子和进阶定。
    for ascension, index in ((10, 0), (0, 499)):
        name = f"run-{run_id(DEVELOPMENT, ascension, index):016x}"
        assert (directory / "records" / f"{name}.record").is_file() and (directory / "states" / f"{name}.states").is_file()
        decisions = torch.load(directory / "decisions" / f"{name}.decisions")
        scores, probabilities = decisions["scores"], decisions["probabilities"]
        assert decisions["values"].shape == (6, 8) and scores.shape == (6, 4) and decisions["steps"].tolist() == [0, 2, 4, 6, 8, 10]
        assert torch.isinf(scores[:, 2:]).all()
        assert torch.equal(probabilities, torch.softmax(scores, dim=1))
        generator = torch.Generator().manual_seed(action_seed(seeds[index], ascension))
        assert decisions["actions"].tolist() == [int(torch.multinomial(row, 1, generator=generator)) for row in probabilities]

    session = json.loads((directory / "session-0001.json").read_text())
    assert (session["result"], session["groups_done"], session["groups_left"], session["evaluation_steps"]) == ("completed", 250, 0, 1_000 * 12)
    description = json.loads((out / "run.json").read_text())
    assert [entry["name"] for entry in description["evaluation_checkpoints"]] == ["checkpoint-000001-evaluation.pt"]


def test_training_goes_on_from_the_evaluation_checkpoint_and_evaluates_the_next_point(copied, fake_host):
    first = results(copied, "checkpoint-000001-evaluation.pt")
    before = {path: path.read_bytes() for path in (first / "groups").iterdir()}
    saved = read_checkpoint(copied / "checkpoints" / "checkpoint-000001-evaluation.pt")

    done = train(fake_host, copied, 2 * INTERVAL)

    assert done.returncode == 0, done.stderr
    segment = json.loads((copied / "segment-0002" / "segment.json").read_text())
    # 评测不占累计训练时间：第二个训练段接着评测检查点里的累计训练时间和训练种子的计数。
    assert segment["started_from"]["checkpoint"] == "checkpoint-000001-evaluation.pt"
    assert segment["started_from"]["training_seconds"] == saved["state"]["training_seconds"]
    assert (segment["result"], segment["simulation_steps"]) == ("target_reached", 2 * INTERVAL)
    names = [path.name for _, _, path in list_checkpoints(copied / "checkpoints")]
    assert names == ["checkpoint-000001-evaluation.pt", "checkpoint-000002-evaluation.pt"]
    assert len(groups(results(copied, "checkpoint-000002-evaluation.pt"))) == 250
    assert {path: path.read_bytes() for path in (first / "groups").iterdir()} == before


def test_an_evaluation_stopped_half_way_keeps_its_groups_and_the_next_start_finishes_it_before_training(tmp_path, fake_host):
    out = tmp_path / "out"
    process = subprocess.Popen(train_command(fake_host, out, INTERVAL), cwd=REPO_ROOT, env=environment())
    try:
        directory = results(out, "checkpoint-000001-evaluation.pt")
        wait_for(process, lambda: len(list((directory / "groups").glob("*.json"))) >= 20, "评完 20 组")
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=120) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    kept = {path.name: path.read_bytes() for path in (directory / "groups").glob("*.json")}
    assert 20 <= len(kept) < 250 and not (directory / "summary.json").exists()
    assert json.loads((directory / "session-0001.json").read_text())["result"] == "stopped"

    # 换了每组局数就和已评完的组对不上：开评之前就拒绝，已评完的组不动。
    changed = evaluate(fake_host, out / "checkpoints" / "checkpoint-000001-evaluation.pt", "--group-size", "5", "--hosts", "5")
    assert changed.returncode == 1 and "group_size 从 4 变成 5" in changed.stderr
    assert not (directory / "session-0002.json").exists()

    done = train(fake_host, out, 2 * INTERVAL)

    assert done.returncode == 0, done.stderr
    finishing = json.loads((directory / "session-0002.json").read_text())
    assert (finishing["result"], finishing["groups_owed_at_start"], finishing["groups_done"]) == ("completed", 250 - len(kept), 250 - len(kept))
    assert {name: (directory / "groups" / name).read_bytes() for name in kept} == kept
    assert len(groups(directory)) == 250 and json.loads((directory / "summary.json").read_text())["complete"]
    # 补完之后才接着训：第二个训练段从评测检查点起，走到下一个评测点又评了一遍。
    assert json.loads((out / "segment-0002" / "segment.json").read_text())["started_from"]["checkpoint"] == "checkpoint-000001-evaluation.pt"
    assert len(groups(results(out, "checkpoint-000002-evaluation.pt"))) == 250
    # 补评前的复评：正在补的这一份之前没有过了准入评过的评测检查点，比通过记录；下一个评测点比正在补完的这一份。
    first = done.stderr.index("复评和通过记录里资格检查点上的第一组逐位相同")
    assert done.stderr.index("复评和上一个评测检查点 checkpoint-000001-evaluation.pt 存下的第一组逐位相同") > first


def test_a_host_crash_or_the_step_limit_in_an_evaluation_game_counts_as_a_loss(copied, fake_host, short_run_records):
    directory = results(copied, "checkpoint-000001-evaluation.pt")
    shutil.rmtree(directory)
    crashed = run_id(DEVELOPMENT, 10, 5)

    # 单局步数上限 9 是另一把钥匙：记录目录里有它的通过记录。
    limit = ("--step-limit", "9", "--qualification-records", str(short_run_records))
    done = evaluate(fake_host, copied / "checkpoints" / "checkpoint-000001-evaluation.pt", *limit, crash_runs=[crashed])

    assert done.returncode == 0, done.stderr
    group = groups(directory)["development-a10-g0001"]
    run = next(run for run in group["runs"] if run["run_id"] == crashed)
    assert (run["end_reason"], run["seed_index"], run["client_decisions"]) == ("host_crash", 5, 1)
    assert [entry["end_reason"] for entry in group["runs"] if entry["run_id"] != crashed] == ["step_limit"] * 3
    reading = json.loads((directory / "summary.json").read_text())["pools"][DEVELOPMENT]
    assert (reading["ascension_10"]["host_crashes"], reading["ascension_10"]["step_limit_runs"], reading["ascension_10"]["victories"]) == (1, 499, 0)
    assert (reading["ascension_0"]["host_crashes"], reading["ascension_0"]["step_limit_runs"]) == (0, 500)
    session = json.loads((directory / "session-0001.json").read_text())
    assert session["result"] == "completed"
    # 出错停下的那台宿主：会话记录里以 9 退出的位置和它的第几次启动（每台宿主的退出码按启动先后记）。
    ((slot, launch),) = [(int(slot), index + 1) for slot, codes in session["host_exit_codes"].items() for index, code in enumerate(codes) if code == 9]
    stem = f"session-0001-host-{slot:02d}-{launch:04d}"
    # 它留下那一局的半截对局记录，和这次启动的宿主日志同名（评测没有计步账本）。
    assert [path.name for path in (directory / "crashes").iterdir()] == [f"{stem}.record"]
    assert (directory / "logs" / f"{stem}.log").is_file()
    assert (directory / "crashes" / f"{stem}.record").read_text().splitlines()[-1] == "failure 9 假宿主按配置退出"


@pytest.mark.parametrize("entry", ["evaluate", "evaluate-host-not-on-path", "train"])
def test_a_summary_missing_after_the_last_group_is_written_again_from_the_groups(copied, fake_host, entry):
    # 最后一组落盘之后、写汇总之前被杀：组都在，汇总没有。
    directory = results(copied, "checkpoint-000001-evaluation.pt")
    summary = (directory / "summary.json").read_bytes()
    (directory / "summary.json").unlink()
    before = {path.name: path.read_bytes() for path in (directory / "groups").iterdir()}

    if entry == "train":
        done = train(fake_host, copied, 2 * INTERVAL)
    else:
        # 只补写汇总用不着起宿主：宿主只给一个 PATH 上没有的文件名也照常走。
        host = fake_host if entry == "evaluate" else Path("neowmind-host-not-on-path")
        done = evaluate(host, copied / "checkpoints" / "checkpoint-000001-evaluation.pt")

    assert done.returncode == 0, done.stderr
    assert (directory / "summary.json").read_bytes() == summary
    assert {path.name: path.read_bytes() for path in (directory / "groups").iterdir()} == before
    assert not (directory / "session-0002.json").exists()


def test_only_an_evaluation_checkpoint_can_be_evaluated(copied, fake_host):
    saved = read_checkpoint(copied / "checkpoints" / "checkpoint-000001-evaluation.pt")
    del saved["format"]
    saved["identity"]["provenance"]["kind"] = "resume"
    write_checkpoint(copied / "checkpoints", "checkpoint-000002-resume.pt", saved)

    done = evaluate(fake_host, copied / "checkpoints" / "checkpoint-000002-resume.pt")

    assert done.returncode == 1 and "不是评测检查点" in done.stderr
    assert not results(copied, "checkpoint-000002-resume.pt").exists()


def test_a_fixing_run_leaves_the_evaluation_checkpoint_and_does_not_evaluate(tmp_path, fake_host):
    out = tmp_path / "out"

    done = train(fake_host, out, INTERVAL, "--run-kind", "fixing")

    assert done.returncode == 0, done.stderr
    assert [path.name for _, _, path in list_checkpoints(out / "checkpoints")] == ["checkpoint-000001-evaluation.pt"]
    assert not (out / "evaluations").exists()


@pytest.mark.parametrize(("extra", "used"), [((), 30_000), (("--step-limit", "25000"), 25_000)])
def test_the_fixing_sampling_evaluation_uses_the_step_limit_written_in_its_checkpoint_unless_one_is_given(tmp_path, fake_host, extra, used):
    # 定数试跑第 1 步按临时配置 30,000 步训练，检查点的定数清单记下 30,000；第 2 步单独评。
    out = tmp_path / "out"
    trained = train(fake_host, out, INTERVAL, "--run-kind", "fixing", "--step-limit", "30000")
    assert trained.returncode == 0, trained.stderr
    checkpoint = out / "checkpoints" / "checkpoint-000001-evaluation.pt"
    assert read_checkpoint(checkpoint)["identity"]["written"]["fixing_list"]["step_limit"] == 30_000

    done = evaluate(fake_host, checkpoint, *extra)

    assert done.returncode == 0, done.stderr
    found = groups(results(out, checkpoint.name))
    assert len(found) == 2 * 500 // GROUP and {group["settings"]["step_limit"] for group in found.values()} == {used}


def test_a_point_evaluated_by_choosing_actions_otherwise_is_not_mixed_and_is_taken_again_with_again(tmp_path, fake_host):
    out = tmp_path / "out"
    trained = train(fake_host, out, INTERVAL, "--run-kind", "fixing")
    assert trained.returncode == 0, trained.stderr
    checkpoint = out / "checkpoints" / "checkpoint-000001-evaluation.pt"
    first = evaluate(fake_host, checkpoint)
    assert first.returncode == 0, first.stderr
    # 改成按概率抽之前那样评的组：设置里没有 action_choice；再去掉一半的组，这个点还欠着组。
    directory = results(out, checkpoint.name)
    for path in sorted((directory / "groups").glob("*.json")):
        group = json.loads(path.read_text())
        if group["group"] % 2:
            path.unlink()
            continue
        del group["settings"]["action_choice"]
        path.write_text(json.dumps(group))
    before = {path.name: path.read_bytes() for path in (directory / "groups").iterdir()}

    refused = evaluate(fake_host, checkpoint)

    # 评测端收场的原因打在命令的标准输出上。
    output = refused.stdout + refused.stderr
    assert refused.returncode == 1 and "action_choice 从 None 变成 'sampled'" in output and "evaluate --again" in output, output
    assert {path.name: path.read_bytes() for path in (directory / "groups").iterdir()} == before

    again = evaluate(fake_host, checkpoint, "--again")

    assert again.returncode == 0, again.stderr
    [kept] = directory.parent.glob(f"{directory.name}@*")
    assert {path.name: path.read_bytes() for path in (kept / "groups").iterdir()} == before
    found = groups(directory)
    assert len(found) == 2 * 500 // GROUP and {group["settings"]["action_choice"] for group in found.values()} == {"sampled"}


def test_a_step_that_cannot_be_settled_at_an_evaluation_point_leaves_no_evaluation_checkpoint(tmp_path, fake_host):
    out = tmp_path / "out"

    done = train(fake_host, out, INTERVAL, crashes=[{"slot": 1, "launch": 1, "step": 100, "phase": "in_flight"}])

    assert done.returncode == 3
    assert json.loads((out / "segment-0001" / "segment.json").read_text())["result"] == "ambiguous_step"
    assert not list_checkpoints(out / "checkpoints") and not (out / "evaluations").exists()


# ---- 最终那一遍的放行 ----


def as_final_stage_end(out: Path, *, victories: int, missing: str | None = None, records: Path | None = None) -> Path:
    """把评测检查点改写成最终那一遍第 1 段终点（5 亿步）的评测检查点，评测结果照写：封存池进阶 10 上 victories 局通关，
    其余的局和别的池都是死亡，每组都记着放行它的通过记录（records 里的那一条，不给时是测试资格的那一条）。missing 给的
    那一组不写，当作还没评完。最终那一遍开训时记下的那一轮资格也照写。"""
    record = next((records or QUALIFIED.records).glob("*/*.json"))
    keep_round(out, json.loads(record.read_bytes()))
    saved = read_checkpoint(out / "checkpoints" / "checkpoint-000001-evaluation.pt")
    del saved["format"]
    saved["identity"]["structure"]["run_kind"] = RUN_FINAL
    saved["state"]["simulation_steps"] = 500_000_000
    write_checkpoint(out / "checkpoints", "checkpoint-000002-evaluation.pt", saved)
    directory = results(out, "checkpoint-000002-evaluation.pt")
    (directory / "groups").mkdir(parents=True)
    settings = groups(results(out, "checkpoint-000001-evaluation.pt"))["development-a10-g0000"]["settings"]
    won = 0
    for pool, count in ((SEALED, 4_000), (DEVELOPMENT, 500)):
        for ascension in (10, 0):
            for index in range(count // GROUP):
                name = f"{pool}-a{ascension:02d}-g{index:04d}"
                runs = []
                for seed_index in range(index * GROUP, (index + 1) * GROUP):
                    win = pool == SEALED and ascension == 10 and won < victories
                    won += win
                    runs.append(
                        {"seed_index": seed_index, "end_reason": "victory" if win else "death", "total_floor": 6, "steps": 12}
                        | dict.fromkeys(("entered_second_act", "entered_third_act", "reached_final_boss"), win)
                    )
                if name != missing:
                    group = {"settings": settings, "runs": runs, "evaluation_steps": 48, "started_at": 0.0, "seconds": 0.0, "attention_count_max": 9, ADMITTED_BY: record.name}
                    (directory / "groups" / f"{name}.json").write_text(json.dumps(group))
    return directory


def test_the_final_run_stops_when_a_stage_falls_short_of_its_release_line(copied, fake_host):
    # 4,000 局里通关 711 局：17.775%，低于第 1 段的放行线 17.8%。
    as_final_stage_end(copied, victories=711)

    done = train(fake_host, copied, 1_000_000_000, "--run-kind", "final", "--evaluation-interval-steps", "50000000")

    assert done.returncode == 4 and "放行评测没过" in done.stderr
    assert not (copied / "segment-0002").exists()


def test_the_final_run_finishes_an_unfinished_release_evaluation_before_it_goes_on_to_the_next_stage(copied, published):
    # 通关 712 局（17.8%，正好在线上）；还缺一组没评，补评时那 4 局都死亡，读数仍是 712 / 4,000。下一段是正式训练，要满足
    # 启动条件：在"已公开的"检出里跑，目标只比 5 亿步多一点，估的盘占用放得下。
    directory = as_final_stage_end(copied, victories=712, missing="sealed-a10-g0999", records=published.records)
    target = 500_010_000
    arguments = published.command(copied, target, stream="eval-stream", run_kind="final")
    process = subprocess.Popen(arguments, cwd=published.checkout, env=published.environment(), stderr=subprocess.PIPE, text=True)
    try:
        wait_for(process, lambda: (copied / "segment-0002" / "segment.json").is_file(), "下一段的训练段")
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=120) == 0, process.stderr.read()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()

    session = json.loads((directory / "session-0001.json").read_text())
    assert (session["result"], session["groups_owed_at_start"], session["groups_done"]) == ("completed", 1, 1)
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["release"] == {"stage": 1, "line": 0.178, "win_rate": 0.178, "passed": True, "decides_next_stage": True}
    segment = json.loads((copied / "segment-0002" / "segment.json").read_text())
    assert segment["started_from"]["checkpoint"] == "checkpoint-000002-evaluation.pt" and segment["run_kind"] == RUN_FINAL
    assert segment["settings"]["sampler"]["target_steps"] == target and len(segment["start_conditions"]) == 8


# ---- 评测的入口和设置 ----


def test_a_command_of_another_run_kind_is_refused_before_it_evaluates_owed_groups(copied, fake_host):
    directory = as_final_stage_end(copied, victories=712, missing="sealed-a10-g0999")

    done = train(fake_host, copied, 500_000_000, "--run-kind", "trial", "--evaluation-interval-steps", "50000000")

    assert done.returncode == 1 and "运行类型" in done.stderr
    assert not (directory / "groups" / "sealed-a10-g0999.json").exists() and not list(directory.glob("session-*.json"))


def test_a_different_group_size_does_not_count_groups_of_another_size_as_done(copied, fake_host):
    directory = results(copied, "checkpoint-000001-evaluation.pt")
    # 每组 4 局时还欠最后一组；每组 5 局的组序号只到 99，按文件在不在算会以为都评完了。
    (directory / "groups" / "development-a00-g0124.json").unlink()
    before = {path.name: path.read_bytes() for path in (directory / "groups").iterdir()}

    done = evaluate(fake_host, copied / "checkpoints" / "checkpoint-000001-evaluation.pt", "--group-size", "5", "--hosts", "5")

    assert done.returncode == 1 and "group_size" in done.stderr
    assert {path.name: path.read_bytes() for path in (directory / "groups").iterdir()} == before
    assert not (directory / "session-0002.json").exists()


@pytest.mark.parametrize(
    ("extra", "written", "key"),
    [
        (("--step-limit", "9"), {}, "step_limit"),
        ((), {"entity_limit": 192}, "entity_limit"),
    ],
)
def test_a_formal_evaluation_checkpoint_is_only_evaluated_with_the_settings_it_was_trained_with(copied, fake_host, short_run_records, extra, written, key):
    saved = read_checkpoint(copied / "checkpoints" / "checkpoint-000001-evaluation.pt")
    del saved["format"]
    saved["identity"]["structure"]["run_kind"] = RUN_EXPLORATION
    saved["identity"]["written"]["fixing_list"].update(written)
    saved["state"]["simulation_steps"] = 50_000_000
    write_checkpoint(copied / "checkpoints", "checkpoint-000002-evaluation.pt", saved)
    # 正式训练开训时记下的那一轮资格也照写：只看定数清单这一道。
    keep_round(copied, json.loads(next(QUALIFIED.records.glob("*/*.json")).read_bytes()))
    if key == "step_limit":
        # 单局步数上限 9 那把钥匙另有完好的通过记录，也不能豁免。
        extra = (*extra, "--qualification-records", str(short_run_records))

    done = evaluate(fake_host, copied / "checkpoints" / "checkpoint-000002-evaluation.pt", *extra)

    assert done.returncode == 1 and key in done.stdout + done.stderr
    assert not list((results(copied, "checkpoint-000002-evaluation.pt") / "groups").glob("*.json"))


def test_the_summary_counts_the_wall_clock_of_groups_that_ran_at_the_same_time_once(tmp_path):
    (tmp_path / "groups").mkdir()
    run = {"end_reason": "death", "total_floor": 3, "entered_second_act": False, "entered_third_act": False, "reached_final_boss": False}
    for index in range(2):
        group = {"runs": [run] * GROUP, "evaluation_steps": 40, "started_at": 1_000.0, "seconds": 10.0, "attention_count_max": 9}
        (tmp_path / "groups" / f"development-a10-g{index:04d}.json").write_text(json.dumps(group))

    summary = summarize(tmp_path, RUN_TRIAL, INTERVAL, GROUP)

    assert summary["pools"][DEVELOPMENT]["ascension_10"]["seconds"] == 10.0 and summary["seconds"] == 10.0


def test_the_summary_reads_the_longest_attention_count_over_the_groups_done(tmp_path):
    # 两组在不同的会话里评完（例如后一组是补评的）：汇总取两组里大的，不是后评的那一组的；一组都没评完的进阶是空的。
    (tmp_path / "groups").mkdir()
    run = {"end_reason": "death", "total_floor": 3, "entered_second_act": False, "entered_third_act": False, "reached_final_boss": False}
    for index, longest in enumerate((31, 9)):
        group = {"runs": [run] * GROUP, "evaluation_steps": 40, "started_at": 1_000.0 * index, "seconds": 10.0, "attention_count_max": longest}
        (tmp_path / "groups" / f"development-a10-g{index:04d}.json").write_text(json.dumps(group))

    summary = summarize(tmp_path, RUN_TRIAL, INTERVAL, GROUP)

    assert (summary["pools"][DEVELOPMENT]["ascension_10"]["attention_count_max"], summary["pools"][DEVELOPMENT]["ascension_0"]["attention_count_max"]) == (31, None)


@pytest.mark.parametrize(("size", "reason"), [("5", "宿主数"), ("3", "不整除")])
def test_a_run_that_could_not_evaluate_its_evaluation_points_is_refused_before_training(tmp_path, fake_host, size, reason):
    done = train(fake_host, tmp_path / "out", INTERVAL, "--group-size", size)

    assert done.returncode == 2 and reason in done.stderr and not (tmp_path / "out").exists()


def test_the_training_command_gives_back_the_cores_it_pinned_itself_to(tmp_path, fake_host, monkeypatch):
    monkeypatch.setenv("NEOWMIND_FAKE_HOST", "{}")
    monkeypatch.chdir(REPO_ROOT)
    before = os.sched_getaffinity(0)

    code = train_module.main(train_command(fake_host, tmp_path / "out", INTERVAL, "--run-kind", "fixing")[3:])

    assert code == 0 and os.sched_getaffinity(0) == before


def test_a_game_evaluated_again_leaves_no_files_of_the_attempt_before(copied, fake_host):
    directory = results(copied, "checkpoint-000001-evaluation.pt")
    crashed = run_id(DEVELOPMENT, 10, 5)
    stale = [path for path in directory.rglob(f"run-{crashed:016x}.*") if path.parent.name in ("records", "states")]
    assert len(stale) == 2
    (directory / "groups" / "development-a10-g0001.json").unlink()

    done = evaluate(fake_host, copied / "checkpoints" / "checkpoint-000001-evaluation.pt", crash_runs=[crashed])

    assert done.returncode == 0, done.stderr
    assert next(run for run in groups(directory)["development-a10-g0001"]["runs"] if run["run_id"] == crashed)["end_reason"] == "host_crash"
    assert not any(path.exists() for path in stale)


def test_a_run_directory_in_use_by_another_command_is_refused(copied, fake_host):
    directory = results(copied, "checkpoint-000001-evaluation.pt")
    (directory / "groups" / "development-a10-g0001.json").unlink()
    descriptor = os.open(copied, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluated = evaluate(fake_host, copied / "checkpoints" / "checkpoint-000001-evaluation.pt")
        trained = train(fake_host, copied, 2 * INTERVAL)
    finally:
        os.close(descriptor)

    assert evaluated.returncode == 1 and "正在用" in evaluated.stderr
    assert trained.returncode == 1 and "正在用" in trained.stderr
    assert not (directory / "groups" / "development-a10-g0001.json").exists() and not (copied / "segment-0002").exists()


def test_a_new_run_directory_is_held_from_the_start(tmp_path, fake_host):
    out = tmp_path / "out"
    # 第一条命令的学习端学得很慢：训练段开了、第一份检查点还没写的时候，起第二条命令。
    process = subprocess.Popen(train_command(fake_host, out, INTERVAL, "--learner-delay-seconds", "60"), cwd=REPO_ROOT, env=environment())
    try:
        wait_for(process, lambda: (out / "segment-0001" / "segment.json").is_file(), "第一个训练段")
        second = train(fake_host, out, INTERVAL)
    finally:
        process.kill()
        process.wait()

    assert second.returncode == 1 and "正在用" in second.stderr
    assert not (out / "segment-0002").exists()
