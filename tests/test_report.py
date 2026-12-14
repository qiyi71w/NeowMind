"""成绩报告：用手造的各遍输出目录（各遍的说明、训练段的记录、评测的组结果）和对拍的通过记录生成报告，看写出来的
report.json 和 report.md。不需要显卡和游戏。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neowmind import report
from neowmind.evaluation import EXPLORATION_END, FINAL_REPORT_POINT, FINAL_STAGE_ENDS, Group, evaluation_pools, group_path, results_directory
from neowmind.evaluation_pools import DEVELOPMENT, EXPLORATION, SEALED

G = 500
STEPS_PER_DECISION = 2.5
FORBIDDEN = ("显著高过", "持平", "不低于", "达到参照值", "基线")
FIVE, TEN, TWENTY, THIRTY = FINAL_STAGE_ENDS


def game(index: int, pool: str, won: bool, floor: int, *, crash: bool = False, overflow: int = 0) -> dict:
    if crash:
        return {"end_reason": "host_crash", "steps": 10, "client_decisions": 4, "act_index": 0, "total_floor": 1, "entered_second_act": False,
                "entered_third_act": False, "reached_final_boss": False, "pool": pool, "seed_index": index}
    return {
        "end_reason": "victory" if won else "death",
        "steps": 1000,
        "client_decisions": 400,
        "total_floor": 48 if won else floor,
        "entered_second_act": won,
        "entered_third_act": won,
        "reached_final_boss": won,
        "overflow_frames": overflow,
        "crystal_sphere_encounters": 1 if index == 0 else 0,
        "pool": pool,
        "seed_index": index,
    }


def write_point(out: Path, name: str, kind: str, steps: int, readings: dict, *, groups_done: int | None = None, drop: str | None = None,
                crashes: int = 0, overflow: int = 0, session: dict | None = None, unadmitted: bool = False) -> None:
    """一个评测点的组结果。readings[(池, 进阶)] = (通关局数, 没通关的局的到达层数)，没给的是 (0, 10)。通关的局排在前面。
    组按评测端评的先后写：groups_done 给了时只写前这么多组。session 给了时另写一份起评测模式的记录；unadmitted 时组结果
    里没有放行它的通过记录。"""
    results = results_directory(out, name)
    if session is not None:
        results.mkdir(parents=True, exist_ok=True)
        (results / "session-0001.json").write_text(json.dumps(session), encoding="utf-8")
    written = 0
    for pool, count in evaluation_pools(kind, steps):
        for ascension in (10, 0):
            victories, floor = readings.get((pool, ascension), (0, 10))
            for index in range(count // G):
                if groups_done is not None and written >= groups_done:
                    return
                runs = []
                for seed in range(index * G, (index + 1) * G):
                    run = game(seed, pool, seed < victories, floor, crash=seed >= count - crashes, overflow=overflow if seed == 1 else 0)
                    if drop is not None:
                        run.pop(drop, None)
                    runs.append(run)
                path = group_path(results, Group(pool, ascension, index, G))
                path.parent.mkdir(parents=True, exist_ok=True)
                group = {
                    "checkpoint": name, "run_kind": kind, "simulation_steps": steps, "pool": pool, "ascension": ascension, "group": index,
                    "settings": {"group_size": G}, "session": 1, "started_at": float(written), "seconds": 1.0, "forwards": 1,
                    "evaluation_steps": sum(run["steps"] for run in runs), "runs": runs,
                }
                if not unadmitted:
                    group["qualification"] = "0123abcd.json"
                path.write_text(json.dumps(group), encoding="utf-8")
                written += 1


# 最终那一遍默认接的是探索阶段一遍终点的评测检查点（ADR 0021）；清单里没有探索阶段的遍时报告不核对挑的是哪一遍。
SOURCE = {"stream": "exploration-source", "run_kind": "exploration", "sequence": 1, "kind": "evaluation", "simulation_steps": EXPLORATION_END}


def write_run(base: Path, stream: str, kind: str, method: str, points: dict[int, dict], *, void: str | None = None, options: dict | None = None,
              host_commit: str = "c0ffee", forked_from: dict | None | str = "default") -> str:
    """一遍训练的输出目录：说明、各评测点的组结果（options[累计模拟步] 是给 write_point 的另几项），和训练段的记录：
    同训练程序一样，每个训练段走到下一个评测点就收场。网络决策数照采样端的口径：没攒满的那一批里的行已经算在
    network_decisions 里，停下时又算进 discarded_decisions。forked_from 是说明里的那一项，最终那一遍默认是 SOURCE、
    别的是 None。返回相对 base 的目录名。"""
    out = base / stream
    out.mkdir()
    entries = []
    previous = 0
    for sequence, (steps, readings) in enumerate(sorted(points.items()), start=1):
        name = f"checkpoint-{sequence:06d}-evaluation.pt"
        entries.append({"name": name, "simulation_steps": steps, "training_seconds": steps / 5000})
        write_point(out, name, kind, steps, readings, **(options or {}).get(steps, {}))
        segment = out / f"segment-{sequence:04d}"
        segment.mkdir()
        walked = steps - previous
        (segment / "segment.json").write_text(json.dumps({
            "result": "target_reached", "simulation_steps": steps, "segment_steps": walked,
            "network_decisions": int(walked / STEPS_PER_DECISION), "discarded_decisions": 1000, "low_ascension_step_share": 0.04,
            "host_build": {"directory": "host-builds/0123456789abcdef", "digest": "0123456789abcdef", "commit": host_commit, "dirty": False},
        }), encoding="utf-8")
        previous = steps
    description = {
        "format": 1, "stream": stream, "formal": True, "run_kind": kind, "method": method,
        "void": None if void is None else {"reason": void, "at": "2027-01-01T00:00:00+00:00"},
        "forked_from": (SOURCE if kind == "final" else None) if forked_from == "default" else forked_from,
        "latest_checkpoint": entries[-1] | {}, "evaluation_checkpoints": entries,
    }
    (out / "run.json").write_text(json.dumps(description), encoding="utf-8")
    return stream


def lockstep_record(base: Path, commit: str = "c0ffee", **changes) -> str:
    record = {
        "check": "lockstep", "passed": True, "source_commit": commit, "records": [{"role": "trial"}] + [{"role": "formal"}] * 4,
        "hard_floor": {"met": True, "conditions": []},
        "coverage": {
            "rooms": {"shop": 2, "monster": 9}, "decisions": {"shop": {"buy_card": 3}}, "situations": {"cards_exhausted": 1, "potion_discarded": 0},
            "unverified": {"rooms": [], "occasions": ["potion_discard"], "situations": ["potion_discarded"], "unjudged": ["card_selection_cancelled"]},
        },
    }
    record.update(changes)
    name = f"lockstep-{commit}.json"
    (base / name).write_text(json.dumps(record), encoding="utf-8")
    return name


def generate(base: Path, runs: list[str], trial: str | None = None, *, lockstep: tuple[str, ...] | None = ("c0ffee",),
             records: list[str] | None = None, choice: str | None = None) -> tuple[int, dict | None, str | None]:
    manifest = {"runs": runs}
    if trial is not None:
        manifest["candidate_trial"] = trial
    if choice is not None:
        manifest["control_line_choice"] = choice
    if records is not None:
        manifest["lockstep_records"] = records
    elif lockstep:
        manifest["lockstep_records"] = [lockstep_record(base, commit) for commit in lockstep]
    (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    out = base / "report"
    code = report.main(["--manifest", str(base / "manifest.json"), "--out", str(out)])
    if not (out / report.REPORT_JSON).exists():
        return code, None, None
    return code, json.loads((out / report.REPORT_JSON).read_text(encoding="utf-8")), (out / report.REPORT_MARKDOWN).read_text(encoding="utf-8")


def sealed(victories: int) -> dict:
    return {(SEALED, 10): (victories, 10)}


def explored(victories: int, floor: int = 10, development: int = 50) -> dict:
    return {(EXPLORATION, 10): (victories, floor), (DEVELOPMENT, 10): (development, 10)}


def exploration_run(base: Path, stream: str, method: str, victories: int, floor: int = 10, development: int = 50, void: str | None = None) -> str:
    return write_run(base, stream, "exploration", method, {EXPLORATION_END: explored(victories, floor, development)}, void=void)


def test_the_three_example_points_get_the_prescribed_sentences_and_none_of_the_forbidden_words(tmp_path):
    # 5 亿 30%，7.5 亿 60%，10 亿 47.0%，20 亿 60.5%，30 亿 63.0%：后三个是评测协议的三个例子。
    run = write_run(tmp_path, "final-1", "final", "control", {
        FIVE: sealed(1200), FINAL_REPORT_POINT: sealed(2400), TEN: sealed(1880), TWENTY: sealed(2420), THIRTY: sealed(2520),
    })
    code, result, text = generate(tmp_path, [run])
    assert code == 0
    rows = {row["simulation_steps"]: row for row in result["sealed_pool_points"]}
    assert list(rows) == [FIVE, FINAL_REPORT_POINT, TEN, TWENTY, THIRTY]
    assert rows[TEN]["sentence"] == "这一点的读数低于参照值 2.45 点；过了放行线；名义区间跨 0，这一点和参照值未分出高低"
    assert rows[THIRTY]["sentence"] == "这一点的读数高过参照值 1.4 点；名义区间跨 0，这一点和参照值未分出高低"
    assert rows[TWENTY]["sentence"] == "这一点的读数高过参照值 3.5 点；过了放行线"
    for steps, (low, high) in {TEN: (-5.1, 0.2), THIRTY: (-1.2, 4.0), TWENTY: (0.9, 6.1)}.items():
        assert rows[steps]["nominal_interval_points"] == pytest.approx([low, high], abs=0.06)
    assert rows[TEN]["difference_points"] == pytest.approx(-2.45)
    assert rows[TEN]["reference_curve"] == {"source": "spire-mentor", "decisions": TEN, "win_rate": 0.4945, "games": 2000}
    assert rows[FIVE]["reference_curve"]["games"] == 1000
    report_only = rows[FINAL_REPORT_POINT]
    assert (report_only["report_only"], report_only["stage"], report_only["release"]) == (True, None, None)
    assert report_only["reference_curve"] == {"source": "AlphaDefect", "decisions": 740_000_000, "win_rate": 0.573, "games": 1000}
    # 位置按实测的模拟步与网络决策数之比算；每行带评的哪份权重、第几遍、作废没有。
    assert rows[TEN]["steps_per_network_decision"] == pytest.approx(STEPS_PER_DECISION)
    assert rows[TEN]["network_decision_position"] == 400_000_000
    assert (rows[TEN]["weights"], rows[TEN]["checkpoint"], rows[TEN]["order"], rows[TEN]["void"]) == ("averaged", "checkpoint-000003-evaluation.pt", 1, None)
    assert rows[TEN]["release"] == {"line": 0.4645, "passed": True, "decides_next_stage": True}
    assert rows[THIRTY]["release"]["decides_next_stage"] is False
    assert "这一遍第 1 段（5 亿）：读数 30.0%，过了放行线 17.8%" in rows[TEN]["history"]
    assert "这一遍第 2 段（10 亿）：读数 47.0%，过了放行线 46.45%" in rows[TWENTY]["history"]
    assert "这一遍：走完了第 4 段（30 亿）" in rows[TEN]["history"]
    for word in FORBIDDEN:
        assert word not in text
    assert "**第 1 遍第 2 段（10 亿）**：这一点的读数低于参照值 2.45 点；过了放行线；名义区间跨 0，这一点和参照值未分出高低" in text
    assert "实测的模拟步与网络决策数之比 2.5" in text
    # 第 4 段之后没有下一段：它的线只说明读数落在哪一侧。
    assert "| 58.6%，读数落在线的上侧（第 4 段之后没有下一段） |" in text


def test_a_voided_final_run_keeps_its_rows_and_the_restart_reports_the_history(tmp_path):
    first = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200), FINAL_REPORT_POINT: sealed(2000), TEN: sealed(1600)},
                      void="评测端的打分头读错了一列")
    second = write_run(tmp_path, "final-2", "final", "control", {FIVE: sealed(1000)})
    code, result, text = generate(tmp_path, [first, second])
    assert code == 0
    rows = [(row["stream"], row["simulation_steps"]) for row in result["sealed_pool_points"]]
    assert rows == [("final-1", FIVE), ("final-1", FINAL_REPORT_POINT), ("final-1", TEN), ("final-2", FIVE)]
    failed = result["sealed_pool_points"][2]
    assert failed["void"]["reason"] == "评测端的打分头读错了一列"
    assert failed["sentence"] == "这一点的读数低于参照值 9.45 点；没过放行线"
    restart = result["sealed_pool_points"][3]
    assert restart["order"] == 2
    assert restart["history"] == [
        "最终那一遍第 1 遍（流名 final-1）：停在第 2 段（10 亿），没过放行线；这一遍作废，原因：评测端的打分头读错了一列",
        "这一遍：评完的放行评测到第 1 段（5 亿），都过了放行线",
        "封存池到这一点为止被 2 遍训练读过",
    ]
    table = {row["stream"]: row for row in result["results_table"]}
    assert (table["final-1"]["void"]["reason"], table["final-1"]["simulation_steps"], table["final-1"]["pool"]) == ("评测端的打分头读错了一列", TEN, SEALED)
    assert "作废：评测端的打分头读错了一列" in text


def test_a_release_evaluation_not_finished_is_listed_as_not_finished(tmp_path):
    run = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200), FINAL_REPORT_POINT: sealed(2400)},
                    options={FINAL_REPORT_POINT: {"groups_done": 3}})
    code, result, _ = generate(tmp_path, [run])
    assert code == 0
    unfinished = result["sealed_pool_points"][1]
    assert (unfinished["complete"], unfinished["groups_done"], unfinished["groups"]) == (False, 3, 18)
    assert "difference_points" not in unfinished


def test_the_results_table_has_a_row_per_run_with_both_ascensions_steps_and_wall_clock(tmp_path):
    runs = [
        exploration_run(tmp_path, "control-1", "control", 300, void="数据损坏，没法续训"),
        exploration_run(tmp_path, "control-2", "control", 200),
    ]
    code, result, text = generate(tmp_path, runs, report.TRIAL_ALTERNATIVE_UNTRIED)
    assert code == 0
    first, second = result["results_table"]
    assert (first["group"], first["order"], first["void"]["reason"]) == ("control", 1, "数据损坏，没法续训")
    assert (second["simulation_steps"], second["training_seconds"], second["pool"]) == (EXPLORATION_END, EXPLORATION_END / 5000, EXPLORATION)
    assert second["ascensions"]["ascension_10"] == {
        "runs": 2000, "victories": 200, "win_rate": 0.1, "second_act_share": 0.1, "third_act_share": 0.1, "final_boss_share": 0.1,
        "mean_total_floor": (200 * 48 + 1800 * 10) / 2000, "host_crashes": 0, "step_limit_runs": 0,
    }
    assert second["ascensions"]["ascension_0"]["victories"] == 0
    assert second["network_decision_position"] == 172_000_000
    assert "| 对照组 | 第 1 遍 | control-1 | 作废：数据损坏，没法续训 | 探索池 | 4.3 亿 | 约 1.72 亿 | 23.9 |" in text


@pytest.mark.parametrize(
    ("control", "candidate", "verdict", "statement"),
    [
        ((200, 210, 220), (230, 240, 230), "effective", "有效"),
        ((200, 210, 220), (100, 150, 190), "worse", "更差"),
        ((200, 210, 220), (220, 300, 300), "no_difference", "没量出差别"),
    ],
    ids=["all-three-above", "all-three-below", "touching"],
)
def test_the_judgment_needs_all_three_strictly_above_or_below(tmp_path, control, candidate, verdict, statement):
    runs = []
    for index, (ours, theirs) in enumerate(zip(control, candidate), start=1):
        runs.append(exploration_run(tmp_path, f"control-{index}", "control", ours))
        runs.append(exploration_run(tmp_path, f"candidate-{index}", "preferred", theirs))
    code, result, text = generate(tmp_path, runs, report.TRIAL_PREFERRED)
    assert code == 0
    section = result["exploration"]
    judged = section["judgment"]
    assert (judged["metric"], judged["verdict"], section["statement"]) == ("win_rate", verdict, statement)
    assert judged["carried_into_final_run"] is (verdict == "effective")
    assert "note" not in section
    # 两组平均的差和它的区间另报：单位是点。
    expected = (sum(candidate) - sum(control)) / 3 / 2000 * 100
    assert judged["mean_difference"] == pytest.approx(expected)
    # 合并方差的 t 区间，自由度 4。
    ours, theirs = [value / 20 for value in candidate], [value / 20 for value in control]
    squares = sum((x - sum(ours) / 3) ** 2 for x in ours) + sum((x - sum(theirs) / 3) ** 2 for x in theirs)
    half = 2.7764451051977987 * (squares / 4 * (2 / 3)) ** 0.5
    assert judged["mean_difference_interval"] == pytest.approx([expected - half, expected + half])
    assert "只作说明，不参与判定" in text


def test_below_five_percent_combined_the_primary_metric_is_the_mean_floor_and_the_conclusion_says_so(tmp_path):
    runs = []
    for index, (ours, theirs) in enumerate(zip((12, 12, 13), (14, 15, 14)), start=1):
        runs.append(exploration_run(tmp_path, f"control-{index}", "control", 0, floor=ours))
        runs.append(exploration_run(tmp_path, f"candidate-{index}", "preferred", 0, floor=theirs))
    code, result, text = generate(tmp_path, runs, report.TRIAL_PREFERRED)
    assert code == 0
    section = result["exploration"]
    assert section["judgment"]["metric"] == "mean_total_floor"
    assert section["statement"] == "进阶 10 平均到达层数上有效"
    assert "主指标换成探索池上进阶 10 的平均到达层数" in section["note"]
    assert "不说、也不暗示胜率提高" in section["note"]
    assert section["judgment"]["mean_difference"] == pytest.approx(2.0)


def test_voided_runs_are_listed_apart_and_left_out_of_the_judgment(tmp_path):
    runs = [exploration_run(tmp_path, "control-1", "control", 900, void="学习端漏了一批")]
    for index in range(1, 4):
        runs.append(exploration_run(tmp_path, f"control-{index + 1}", "control", 200))
        runs.append(exploration_run(tmp_path, f"candidate-{index}", "preferred", 300))
    code, result, text = generate(tmp_path, runs, report.TRIAL_PREFERRED)
    assert code == 0
    section = result["exploration"]
    assert section["judgment"]["control"] == [0.1, 0.1, 0.1]
    assert section["statement"] == "有效"
    assert [(run["stream"], run["void"]["reason"], run["primary_readings"]["victories"]) for run in section["voided_runs"]] == [("control-1", "学习端漏了一批", 900)]
    assert "作废的遍另列：对照组第 1 遍（流名 control-1），原因：学习端漏了一批" in text


@pytest.mark.parametrize(
    ("trial", "method", "statement"),
    [
        (report.TRIAL_PREFERRED, "preferred", "没量出差别"),
        (report.TRIAL_ALTERNATIVE_UNTRIED, None, "首选未过；备选未试，不采用"),
        (report.TRIAL_ALTERNATIVE_FAILED, None, "首选未过；备选试跑未过，不采用"),
        (report.TRIAL_ALTERNATIVE, "alternative", "首选未过；备选没量出差别"),
    ],
)
def test_each_way_the_candidate_trial_can_end_gets_its_sentence(tmp_path, trial, method, statement):
    runs = []
    for index in range(1, 4):
        runs.append(exploration_run(tmp_path, f"control-{index}", "control", 200))
        if method is not None:
            runs.append(exploration_run(tmp_path, f"candidate-{index}", method, 199 + index))
    code, result, text = generate(tmp_path, runs, trial)
    assert code == 0
    section = result["exploration"]
    assert section["statement"] == statement
    assert f"结论：{statement}" in text
    if method is None:
        assert section["judgment"] is None
        assert "不产出 3 遍对 3 遍的判定" in section["note"]


def test_a_candidate_run_is_refused_when_the_trial_did_not_run_the_candidate_group(tmp_path, capsys):
    runs = [exploration_run(tmp_path, "control-1", "control", 200), exploration_run(tmp_path, "candidate-1", "preferred", 200)]
    code, result, _ = generate(tmp_path, runs, report.TRIAL_ALTERNATIVE_UNTRIED)
    assert (code, result) == (1, None)
    assert "不跑候选做法组" in capsys.readouterr().err


def source_of(stream: str) -> dict:
    return SOURCE | {"stream": stream}


@pytest.mark.parametrize(
    ("candidate", "chosen"),
    [((300, 360, 360), "candidate-2"), ((150, 360, 190), "control-3")],
    ids=["effective-takes-the-candidate-group", "no-difference-takes-the-control-group"],
)
def test_the_final_run_continues_the_best_run_of_the_group_carried_into_it(tmp_path, candidate, chosen):
    runs = []
    for index, (ours, theirs) in enumerate(zip((200, 210, 220), candidate), start=1):
        runs.append(exploration_run(tmp_path, f"control-{index}", "control", ours))
        # 候选做法组的第 2、3 遍胜率并列时比平均到达层数：第 2 遍的没通关的局走得更远。
        runs.append(exploration_run(tmp_path, f"candidate-{index}", "alternative", theirs, floor=12 if index == 2 else 10))
    method = "alternative" if chosen.startswith("candidate") else "control"
    runs.append(write_run(tmp_path, "final-1", "final", method, {FIVE: sealed(1200)}, forked_from=source_of(chosen)))

    code, result, text = generate(tmp_path, runs, report.TRIAL_ALTERNATIVE)

    assert code == 0
    (note,) = [note for note in result["notes"] if note["item"] == 12]
    assert f"接自{'候选做法组' if method == 'alternative' else '对照组'}第 {chosen[-1]} 遍（流名 {chosen}）" in note["reading"]
    assert "checkpoint-000001-evaluation.pt" in note["reading"] and "挑的是最高的一遍" in note["reading"]
    assert "最终那一遍不从零练" in text


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (source_of("candidate-1"), "该接 'candidate-2'"),
        (source_of("candidate-2") | {"simulation_steps": 400_000_000}, "要接探索阶段一遍终点的评测检查点"),
        (None, "是从零起的"),
    ],
    ids=["not-the-best-run", "not-its-endpoint", "from-scratch"],
)
def test_a_final_run_that_does_not_continue_the_chosen_run_is_refused(tmp_path, capsys, source, message):
    runs = []
    for index in range(1, 4):
        runs.append(exploration_run(tmp_path, f"control-{index}", "control", 200))
        runs.append(exploration_run(tmp_path, f"candidate-{index}", "alternative", 250 + 50 * (index == 2)))
    runs.append(write_run(tmp_path, "final-1", "final", "alternative", {FIVE: sealed(1200)}, forked_from=source))

    code, result, _ = generate(tmp_path, runs, report.TRIAL_ALTERNATIVE)

    assert (code, result) == (1, None)
    assert message in capsys.readouterr().err


def test_after_a_voided_final_run_the_rerun_may_start_from_scratch(tmp_path):
    runs = []
    for index in range(1, 4):
        runs.append(exploration_run(tmp_path, f"control-{index}", "control", 200 + index))
    runs.append(write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(800)}, void="宿主的缺陷，探索阶段也走过", forked_from=source_of("control-3")))
    runs.append(write_run(tmp_path, "final-2", "final", "control", {FIVE: sealed(1200)}, forked_from=None))

    code, result, _ = generate(tmp_path, runs, report.TRIAL_ALTERNATIVE_UNTRIED)

    assert code == 0
    (note,) = [note for note in result["notes"] if note["item"] == 12]
    assert "最终那一遍第 1 遍接自对照组第 3 遍（流名 control-3）" in note["reading"]
    assert "最终那一遍第 2 遍从零起（作废之后从零重来）" in note["reading"]


@pytest.mark.parametrize(
    ("finals", "message"),
    [
        (((None, "default"), (None, None)), "没作废，不能另有"),
        ((("缺陷", "default"), (None, "default"), (None, "default")), "最多重来 1 次"),
        ((("缺陷", "default"), (None, source_of("control-1"))), "接同一份或者从零起"),
    ],
    ids=["rerun-without-voiding", "a-third-attempt", "rerun-from-another-checkpoint"],
)
def test_a_final_run_is_rerun_at_most_once_and_only_from_the_same_checkpoint_or_from_scratch(tmp_path, capsys, finals, message):
    runs = [exploration_run(tmp_path, f"control-{index}", "control", 200 + index) for index in range(1, 4)]
    for index, (void, source) in enumerate(finals, start=1):
        forked = source_of("control-3") if source == "default" else source
        runs.append(write_run(tmp_path, f"final-{index}", "final", "control", {FIVE: sealed(1200)}, void=void, forked_from=forked))

    code, result, _ = generate(tmp_path, runs, report.TRIAL_ALTERNATIVE_UNTRIED)

    assert (code, result) == (1, None)
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(("started_at", "expected"), [(1_790_000_000.0, 0), (1_800_000_000.0, 1)], ids=["voided-afterwards", "voided-before-the-final-run"])
def test_a_final_run_whose_source_is_voided_is_reported_only_when_the_source_was_voided_after_it_started(tmp_path, capsys, started_at, expected):
    # 作废标记写在 2027-01-01（write_run），第一遍最终那一遍开始的时刻在它之前或之后。
    runs = [exploration_run(tmp_path, f"control-{index}", "control", 200 + index) for index in (1, 2)]
    runs.append(exploration_run(tmp_path, "control-3", "control", 203, void="宿主的缺陷，探索阶段也走过"))
    runs.append(exploration_run(tmp_path, "control-3-rerun", "control", 150))
    first = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(800)}, void="宿主的缺陷，探索阶段也走过", forked_from=source_of("control-3"))
    segment = tmp_path / first / "segment-0001" / "segment.json"
    segment.write_text(json.dumps(json.loads(segment.read_text()) | {"started_at": started_at}))
    runs += [first, write_run(tmp_path, "final-2", "final", "control", {FIVE: sealed(1200)}, forked_from=None)]

    code, result, _ = generate(tmp_path, runs, report.TRIAL_ALTERNATIVE_UNTRIED)

    assert code == expected
    if expected == 0:
        (note,) = [note for note in result["notes"] if note["item"] == 12]
        assert "对照组第 3 遍在那之后作废了" in note["reading"] and "最终那一遍第 2 遍从零起" in note["reading"]
    else:
        assert "开始之前就作废了" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("development", "stop"),
    [((30, 40, 35), True), ((40, 40, 40), False), ((40, 45, 40), False)],
    ids=["mean-7-percent", "mean-exactly-8-percent", "mean-above-8-percent"],
)
def test_the_control_group_line_at_8_percent_on_the_development_pool(tmp_path, development, stop):
    runs = [exploration_run(tmp_path, f"control-{index}", "control", 200, development=wins) for index, wins in enumerate(development, start=1)]
    code, result, text = generate(tmp_path, runs, report.TRIAL_ALTERNATIVE_FAILED, choice=report.CHOICE_REPORT_NOW if stop else None)
    assert code == 0
    line = result["exploration"]["control_line"]
    assert (line["runs"], line["stop_to_look_for_defects"]) == (3, stop)
    assert line["mean"] == pytest.approx(sum(development) / 3 / 500)
    assert ("停下查程序缺陷" in text) is stop


def six_runs_below_the_line(base: Path) -> list[str]:
    """对照组 3 遍开发池平均 6%，没量出差别（最终那一遍接对照组第 3 遍）。"""
    runs = []
    for index, (ours, theirs) in enumerate(zip((200, 210, 220), (150, 360, 190)), start=1):
        runs.append(exploration_run(base, f"control-{index}", "control", ours, development=30))
        runs.append(exploration_run(base, f"candidate-{index}", "alternative", theirs))
    return runs


@pytest.mark.parametrize(("choice", "words"), [("report_now", "就此报告"), ("final_run", "照跑最终那一遍")])
def test_after_the_exploration_phase_below_the_line_the_report_says_which_way_the_author_chose(tmp_path, choice, words):
    code, result, text = generate(tmp_path, six_runs_below_the_line(tmp_path), report.TRIAL_ALTERNATIVE, choice=choice)
    assert code == 0
    line = result["exploration"]["control_line"]
    assert line["choice"] == choice
    assert f"探索阶段跑完之后仍低于 8%，作者选了\"{words}\"" in line["statement"]
    assert line["statement"] in text


def test_after_the_exploration_phase_below_the_line_the_report_refuses_without_the_choice(tmp_path, capsys):
    code, result, _ = generate(tmp_path, six_runs_below_the_line(tmp_path), report.TRIAL_ALTERNATIVE)
    assert (code, result) == (1, None)
    assert "control_line_choice" in capsys.readouterr().err


@pytest.mark.parametrize(("development", "controls"), [(30, 1), (40, 3)], ids=["phase-not-finished", "not-below-the-line"])
def test_the_choice_is_refused_when_the_rule_does_not_call_for_it(tmp_path, capsys, development, controls):
    runs = [exploration_run(tmp_path, f"control-{index}", "control", 200, development=development) for index in range(1, controls + 1)]
    code, result, _ = generate(tmp_path, runs, report.TRIAL_ALTERNATIVE_FAILED, choice=report.CHOICE_REPORT_NOW)
    assert (code, result) == (1, None)
    assert "control_line_choice 只在探索阶段跑完之后" in capsys.readouterr().err


def test_reporting_now_refuses_a_manifest_that_lists_a_final_run(tmp_path, capsys):
    runs = six_runs_below_the_line(tmp_path)
    runs.append(write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200)}, forked_from=source_of("control-3")))
    code, result, _ = generate(tmp_path, runs, report.TRIAL_ALTERNATIVE, choice=report.CHOICE_REPORT_NOW)
    assert (code, result) == (1, None)
    assert "清单里却有最终那一遍" in capsys.readouterr().err


def test_the_line_is_read_after_the_first_control_run_and_there_is_no_judgment_yet(tmp_path):
    runs = [exploration_run(tmp_path, "control-1", "control", 200, development=30)]
    code, result, _ = generate(tmp_path, runs, report.TRIAL_PREFERRED)
    assert code == 0
    section = result["exploration"]
    assert section["judgment"] is None
    assert section["statement"] == "探索阶段还没跑完：没作废、跑完了的对照组 1 遍、候选做法组 0 遍，还没有判定"
    assert section["control_line"]["stop_to_look_for_defects"] is True


def test_every_note_carries_its_reading_and_source(tmp_path):
    run = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200)}, options={FIVE: {"crashes": 2, "overflow": 3}})
    code, result, text = generate(tmp_path, [run])
    assert code == 0
    notes = {note["item"]: note for note in result["notes"]}
    assert list(notes) == list(range(1, 13))
    for note in notes.values():
        assert note["reading"] and note["source"] and note["text"]
    assert "spire-mentor 在 10 亿决策处 49.45%（2,000 局）" in notes[1]["reading"]
    assert "最终那一遍第 1 遍（到 5 亿）2.5" in notes[2]["reading"]
    assert notes[4]["reading"] == "checkpoint-000001-evaluation.pt"
    # 封存池两个进阶各 4,000 局加开发池两个进阶各 500 局；每个进阶的最后 2 局是宿主崩溃，第 2 局有 3 帧溢出。
    assert notes[6]["reading"] == "报告用到的评测局里遇到 Crystal Sphere 4 次；宿主崩溃的 8 局没有结局消息，不计在内"
    assert notes[7]["reading"] == (
        "报告用到的评测局共 9,000 局：宿主崩溃 8 局，触到单局步数上限 0 局，都计为输；"
        "其余 8,992 局里实体记录或候选动作溢出的帧 12 帧（在 4 局里）；宿主崩溃的局没有结局消息，溢出帧数不计它"
    )
    assert "比到的房间：monster 9、shop 2" in notes[8]["reading"]
    assert "比到的决策：shop 的 buy_card 3" in notes[8]["reading"]
    assert "没比到的场合 potion_discard" in notes[8]["reading"]
    # 情形在通过记录里是标识，读数里显示中文名。
    assert "比到的情形：打出会消耗的牌 1。" in notes[8]["reading"]
    assert "没走到的情形 丢掉药水；比对程序判断不了、按未验证算的情形 选牌时取消" in notes[8]["reading"]
    assert notes[9]["reading"] == "作废 0 遍"
    assert notes[10]["reading"] == "放行这些评测的通过记录：0123abcd.json"
    assert notes[11]["reading"] == "进阶 0 的局占的模拟步：最终那一遍第 1 遍 4.0%"
    # 清单里没有探索阶段的遍：照说明里的 forked_from 写，不核对挑的是哪一遍。
    assert notes[12]["reading"].startswith("最终那一遍第 1 遍接自探索阶段（流名 exploration-source）4.3 亿模拟步的评测检查点 checkpoint-000001-evaluation.pt")
    assert "11. **训练局的进阶**" in text and "12. **最终那一遍的起点**" in text


@pytest.mark.parametrize(
    ("missing", "item"),
    [("lockstep", "第 8 项（实机对拍的覆盖面）"), ("overflow_frames", "第 7 项（评测局里的溢出、崩溃和触顶）"), ("crystal_sphere_encounters", "第 6 项（Crystal Sphere）")],
)
def test_a_note_without_its_reading_fails_the_report_and_names_the_item(tmp_path, capsys, missing, item):
    options = {} if missing == "lockstep" else {FIVE: {"drop": missing}}
    run = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200)}, options=options)
    code, result, _ = generate(tmp_path, [run], lockstep=None if missing == "lockstep" else ("c0ffee",))
    assert (code, result) == (1, None)
    assert item in capsys.readouterr().err
    assert not (tmp_path / "report").exists()


def test_a_note_without_its_reading_from_the_training_segments_fails_the_report(tmp_path, capsys):
    run = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200)})
    record = tmp_path / run / "segment-0001" / "segment.json"
    segment = json.loads(record.read_text(encoding="utf-8"))
    del segment["network_decisions"]
    record.write_text(json.dumps(segment), encoding="utf-8")
    code, _, _ = generate(tmp_path, [run])
    assert code == 1
    assert "第 2 项（横轴口径）" in capsys.readouterr().err


def test_each_network_decision_counts_once_and_segments_that_ended_badly_but_recorded_their_counts_count(tmp_path):
    run = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200)})
    # 第 1 段出错收场，记下了它走的步和网络决策；第 2 段被杀，没有收场的记录；第 3 段正常走到 5 亿。
    records = [
        {"result": "error", "simulation_steps": 100_000_000, "segment_steps": 100_000_000, "network_decisions": 50_000_000, "discarded_decisions": 700,
         "low_ascension_step_share": 0.1},
        {"result": None, "simulation_steps": None},
        {"result": "target_reached", "simulation_steps": FIVE, "segment_steps": 400_000_000, "network_decisions": 160_000_000,
         "discarded_decisions": 900, "low_ascension_step_share": 0.05},
    ]
    for number, record in enumerate(records, start=1):
        directory = tmp_path / run / f"segment-{number:04d}"
        directory.mkdir(exist_ok=True)
        build = {"host_build": {"commit": "c0ffee"}} if record["result"] else {}
        (directory / "segment.json").write_text(json.dumps(record | build), encoding="utf-8")
    code, result, _ = generate(tmp_path, [run])
    assert code == 0
    row = result["sealed_pool_points"][0]
    assert row["steps_per_network_decision"] == pytest.approx(500_000_000 / 210_000_000)
    assert row["network_decision_position"] == 210_000_000
    notes = {note["item"]: note for note in result["notes"]}
    assert notes[11]["reading"] == "进阶 0 的局占的模拟步：最终那一遍第 1 遍 6.0%"


def test_a_sealed_reading_that_is_complete_is_reported_while_other_groups_of_the_point_are_owed(tmp_path):
    # 封存池两个进阶的 16 组和开发池进阶 10 那一组都评完了，只欠开发池进阶 0 那一组。
    run = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200)}, options={FIVE: {"groups_done": 17}})
    code, result, text = generate(tmp_path, [run])
    assert code == 0
    row = result["sealed_pool_points"][0]
    assert (row["complete"], row["sealed_complete"], row["victories"], row["release"]["passed"]) == (False, True, 1200, True)
    assert row["sentence"].startswith("这一点的读数高过参照值 2.2 点；过了放行线")
    assert result["results_table"][0]["evaluated"] is True


def test_the_8_percent_line_uses_a_development_reading_even_when_other_groups_are_owed(tmp_path):
    runs = [exploration_run(tmp_path, "control-1", "control", 200, development=50)]
    # 第 2 遍的探索池和开发池进阶 10 都评完了，只欠开发池进阶 0 那一组（共 10 组，先探索池 8 组，再开发池两组）。
    runs.append(write_run(tmp_path, "control-2", "exploration", "control", {EXPLORATION_END: explored(200, development=20)},
                          options={EXPLORATION_END: {"groups_done": 9}}))
    code, result, _ = generate(tmp_path, runs, report.TRIAL_ALTERNATIVE_FAILED)
    assert code == 0
    line = result["exploration"]["control_line"]
    assert (line["runs"], line["mean"], line["stop_to_look_for_defects"]) == (2, pytest.approx(0.07), True)


@pytest.mark.parametrize(("result", "listed"), [(None, True), ("stopped", True), ("evaluation_refused", False)])
def test_a_sealed_pool_evaluation_that_started_but_finished_no_group_still_gets_a_row(tmp_path, result, listed):
    session = {"result": result, "settings": {"group_size": G}}
    run = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200), FINAL_REPORT_POINT: sealed(2400)},
                    options={FINAL_REPORT_POINT: {"groups_done": 0, "session": session}})
    code, report_json, _ = generate(tmp_path, [run])
    assert code == 0
    rows = [(row["simulation_steps"], row["groups_done"], row["groups"]) for row in report_json["sealed_pool_points"]]
    assert rows == [(FIVE, 18, 18)] + ([(FINAL_REPORT_POINT, 0, 18)] if listed else [])


def test_the_count_of_runs_that_read_the_sealed_pool_skips_a_voided_run_that_never_read_it(tmp_path):
    first = write_run(tmp_path, "final-1", "final", "control", {50_000_000: {}}, void="数据损坏，没法续训")
    second = write_run(tmp_path, "final-2", "final", "control", {FIVE: sealed(1200)})
    code, result, _ = generate(tmp_path, [first, second])
    assert code == 0
    assert result["sealed_pool_points"][0]["history"][-1] == "封存池到这一点为止被 1 遍训练读过"


def test_a_restarted_exploration_phase_says_the_exploration_pool_was_read_again(tmp_path):
    runs = [exploration_run(tmp_path, "control-1", "control", 200, void="两组共用的代码有缺陷")]
    runs.append(write_run(tmp_path, "candidate-1", "exploration", "preferred", {50_000_000: {}}, void="两组共用的代码有缺陷"))
    runs.append(exploration_run(tmp_path, "control-2", "control", 210))
    code, result, text = generate(tmp_path, runs, report.TRIAL_PREFERRED)
    assert code == 0
    assert result["exploration"]["exploration_pool_reads"] == {"runs": 2, "voided": 1, "reread": True}
    assert "探索池被 2 遍训练读过，其中 1 遍已作废；作废的遍读过的探索池，没作废的遍也读过，探索池被重读过" in text


def test_a_voided_run_whose_replacement_has_not_read_the_exploration_pool_is_not_called_a_reread(tmp_path):
    runs = [exploration_run(tmp_path, "control-1", "control", 200, void="两组共用的代码有缺陷")]
    code, result, text = generate(tmp_path, runs, report.TRIAL_PREFERRED)
    assert code == 0
    assert result["exploration"]["exploration_pool_reads"] == {"runs": 1, "voided": 1, "reread": False}
    assert "探索池被 1 遍训练读过，其中 1 遍已作废" in text and "重读" not in text


def test_an_endpoint_whose_ascension_0_is_owed_still_shows_its_ascension_10_reading(tmp_path):
    # 探索池进阶 10 的 4 组评完了，进阶 0 和开发池还欠着。
    run = write_run(tmp_path, "control-1", "exploration", "control", {EXPLORATION_END: explored(200)}, options={EXPLORATION_END: {"groups_done": 4}})
    code, result, text = generate(tmp_path, [run], report.TRIAL_ALTERNATIVE_UNTRIED)
    assert code == 0
    row = result["results_table"][0]
    assert (row["evaluated"], row["point_complete"], row["ascensions"]["ascension_10"]["victories"], row["ascensions"]["ascension_0"]) == (True, False, 200, None)
    assert "| 探索池（这一点还有组没评完） | 4.3 亿 |" in text


@pytest.mark.parametrize(("option", "message"), [({"unadmitted": True}, "第 10 项（可复现的范围）"), ({"drop": "end_reason"}, "sealed-a10-g0000.json")],
                         ids=["unadmitted", "no-end-reason"])
def test_a_point_with_only_some_groups_done_is_checked_like_a_finished_one(tmp_path, capsys, option, message):
    run = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200), FINAL_REPORT_POINT: sealed(2400)},
                    options={FINAL_REPORT_POINT: {"groups_done": 1, **option}})
    code, result, _ = generate(tmp_path, [run])
    assert (code, result) == (1, None)
    assert message in capsys.readouterr().err


def test_game_counts_are_missing_not_zero_while_no_pool_and_ascension_of_the_reported_points_is_finished(tmp_path, capsys):
    # 5,000 万步的开发池点评完了（第 2 项有比值），第一个封存池点只评完 1 组。
    run = write_run(tmp_path, "final-1", "final", "control", {50_000_000: {}, FIVE: sealed(1200)}, options={FIVE: {"groups_done": 1, "overflow": 3}})
    code, result, _ = generate(tmp_path, [run])
    assert (code, result) == (1, None)
    err = capsys.readouterr().err
    assert "第 6 项" in err and "第 7 项" in err


@pytest.mark.parametrize(
    ("case", "item"),
    [
        ("unadmitted", "第 10 项（可复现的范围）"),
        ("empty-void", "第 9 项（作废的遍）"),
        ("no-commit", "第 8 项（实机对拍的覆盖面）"),
        ("no-floor", "第 8 项（实机对拍的覆盖面）"),
        ("other-host", "第 8 项（实机对拍的覆盖面）"),
        ("null-record", "第 8 项（实机对拍的覆盖面）"),
        ("unknown-situation", "第 8 项（实机对拍的覆盖面）"),
    ],
)
def test_a_reading_missing_at_one_point_or_record_is_not_covered_by_another(tmp_path, capsys, case, item):
    first = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1000)}, void="" if case == "empty-void" else "缺陷")
    second = write_run(tmp_path, "final-2", "final", "control", {FIVE: sealed(1200)}, options={FIVE: {"unadmitted": case == "unadmitted"}},
                       host_commit="beef" if case == "other-host" else "c0ffee")
    records = [lockstep_record(tmp_path)]
    if case == "no-commit":
        records = [lockstep_record(tmp_path, source_commit=None)]
    if case == "no-floor":
        records = [lockstep_record(tmp_path, hard_floor={"conditions": []})]
    if case == "null-record":
        records = [lockstep_record(tmp_path, records=[None])]
    if case == "unknown-situation":
        # 情形的键要是比对程序那张对照表里的标识，显示文案或别的写法不认。
        coverage = {"rooms": {}, "decisions": {}, "situations": {"打出会消耗的牌": 1}, "unverified": {"rooms": [], "occasions": [], "situations": [], "unjudged": []}}
        records = [lockstep_record(tmp_path, coverage=coverage)]
    code, result, _ = generate(tmp_path, [first, second], records=records)
    assert (code, result) == (1, None)
    assert item in capsys.readouterr().err


def test_runs_built_from_two_host_commits_each_need_their_own_lockstep_record(tmp_path):
    first = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1000)}, void="宿主的缺陷，修好后重来")
    second = write_run(tmp_path, "final-2", "final", "control", {FIVE: sealed(1200)}, host_commit="beef")
    code, result, _ = generate(tmp_path, [first, second], lockstep=("c0ffee", "beef"))
    assert code == 0
    reading = {note["item"]: note for note in result["notes"]}[8]["reading"]
    assert "宿主 commit c0ffee（最终那一遍第 1 遍）" in reading and "宿主 commit beef（最终那一遍第 2 遍）" in reading


def test_a_group_result_without_its_fields_fails_the_report_with_its_file(tmp_path, capsys):
    run = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200)}, options={FIVE: {"drop": "end_reason"}})
    code, _, _ = generate(tmp_path, [run])
    assert code == 1
    assert "sealed-a10-g0000.json" in capsys.readouterr().err


@pytest.mark.parametrize(("verdict_wins", "method"), [(300, "control"), (100, "preferred")], ids=["effective-but-control", "worse-but-candidate"])
def test_a_final_run_whose_method_does_not_follow_the_judgment_is_refused(tmp_path, capsys, verdict_wins, method):
    runs = []
    for index in range(1, 4):
        runs.append(exploration_run(tmp_path, f"control-{index}", "control", 200))
        runs.append(exploration_run(tmp_path, f"candidate-{index}", "preferred", verdict_wins))
    runs.append(write_run(tmp_path, "final-1", "final", method, {FIVE: sealed(1200)}))
    code, result, _ = generate(tmp_path, runs, report.TRIAL_PREFERRED)
    assert (code, result) == (1, None)
    assert "最终那一遍" in capsys.readouterr().err


def test_a_void_reason_with_a_bar_or_a_line_break_stays_in_its_cell(tmp_path):
    run = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200)}, void="打分头 | 读错了\n一列")
    code, _, text = generate(tmp_path, [run])
    assert code == 0
    row = next(line for line in text.splitlines() if line.startswith("| 最终那一遍 | 第 1 遍 |"))
    assert "作废：打分头 \\| 读错了 一列" in row
    assert row.replace("\\|", "").count("|") == 19
