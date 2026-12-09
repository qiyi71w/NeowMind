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
                crashes: int = 0, overflow: int = 0) -> None:
    """一个评测点的组结果。readings[(池, 进阶)] = (通关局数, 没通关的局的到达层数)，没给的是 (0, 10)。通关的局排在前面。"""
    results = results_directory(out, name)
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
                path.write_text(json.dumps({
                    "checkpoint": name, "run_kind": kind, "simulation_steps": steps, "pool": pool, "ascension": ascension, "group": index,
                    "settings": {"group_size": G}, "session": 1, "started_at": float(written), "seconds": 1.0, "forwards": 1,
                    "evaluation_steps": sum(run["steps"] for run in runs), "qualification": "0123abcd.json", "runs": runs,
                }), encoding="utf-8")
                written += 1


def write_run(base: Path, stream: str, kind: str, method: str, points: dict[int, dict], *, void: str | None = None, options: dict | None = None) -> str:
    """一遍训练的输出目录：说明、各评测点的组结果（options[累计模拟步] 是给 write_point 的另几项），和训练段的记录：
    同训练程序一样，每个训练段走到下一个评测点就收场。返回相对 base 的目录名。"""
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
            "network_decisions": int(walked / STEPS_PER_DECISION) - 1000, "discarded_decisions": 1000, "low_ascension_step_share": 0.04,
        }), encoding="utf-8")
        previous = steps
    description = {
        "format": 1, "stream": stream, "formal": True, "run_kind": kind, "method": method,
        "void": None if void is None else {"reason": void, "at": "2027-01-01T00:00:00+00:00"},
        "latest_checkpoint": entries[-1] | {}, "evaluation_checkpoints": entries,
    }
    (out / "run.json").write_text(json.dumps(description), encoding="utf-8")
    return stream


def lockstep_record(base: Path) -> str:
    (base / "lockstep.json").write_text(json.dumps({
        "check": "lockstep", "passed": True, "source_commit": "c0ffee", "records": [{"role": "trial"}] + [{"role": "formal"}] * 4,
        "hard_floor": {"met": True, "conditions": []},
        "coverage": {"unverified": {"rooms": [], "occasions": ["potion_discard"], "situations": [], "unjudged": ["选牌时取消"]}},
    }), encoding="utf-8")
    return "lockstep.json"


def generate(base: Path, runs: list[str], trial: str | None = None, *, lockstep: bool = True) -> tuple[int, dict | None, str | None]:
    manifest = {"runs": runs}
    if trial is not None:
        manifest["candidate_trial"] = trial
    if lockstep:
        manifest["lockstep_record"] = lockstep_record(base)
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
    assert rows[TEN]["sentence"] == "10 亿步的读数低于参照值 2.45 点；过了放行线；名义区间跨 0，这一点和参照值未分出高低"
    assert rows[THIRTY]["sentence"] == "30 亿步的读数高过参照值 1.4 点；过了放行线；名义区间跨 0，这一点和参照值未分出高低"
    assert rows[TWENTY]["sentence"] == "20 亿步的读数高过参照值 3.5 点；过了放行线"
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
    assert "10 亿步的读数低于参照值 2.45 点；过了放行线；名义区间跨 0，这一点和参照值未分出高低" in text
    assert "实测的模拟步与网络决策数之比 2.5" in text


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
    assert failed["sentence"] == "10 亿步的读数低于参照值 9.45 点；没过放行线"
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
    assert second["ascensions"]["10"] == {
        "runs": 2000, "victories": 200, "win_rate": 0.1, "second_act_share": 0.1, "third_act_share": 0.1, "final_boss_share": 0.1,
        "mean_total_floor": (200 * 48 + 1800 * 10) / 2000, "host_crashes": 0, "step_limit_runs": 0,
    }
    assert second["ascensions"]["0"]["victories"] == 0
    assert second["network_decision_position"] == 172_000_000
    assert "| 对照组 | 第 1 遍 | control-1 | 作废：数据损坏，没法续训 | 探索池 | 4.3 亿 | 23.9 |" in text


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
    low, high = judged["mean_difference_interval"]
    assert low < expected < high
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


@pytest.mark.parametrize(
    ("development", "stop"),
    [((30, 40, 35), True), ((40, 40, 40), False), ((40, 45, 40), False)],
    ids=["mean-7-percent", "mean-exactly-8-percent", "mean-above-8-percent"],
)
def test_the_control_group_line_at_8_percent_on_the_development_pool(tmp_path, development, stop):
    runs = [exploration_run(tmp_path, f"control-{index}", "control", 200, development=wins) for index, wins in enumerate(development, start=1)]
    code, result, text = generate(tmp_path, runs, report.TRIAL_ALTERNATIVE_FAILED)
    assert code == 0
    line = result["exploration"]["control_line"]
    assert (line["runs"], line["stop_to_look_for_defects"]) == (3, stop)
    assert line["mean"] == pytest.approx(sum(development) / 3 / 500)
    assert ("停下查程序缺陷" in text) is stop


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
    assert list(notes) == list(range(1, 12))
    for note in notes.values():
        assert note["reading"] and note["source"] and note["text"]
    assert "spire-mentor 在 10 亿决策处 49.45%（2,000 局）" in notes[1]["reading"]
    assert "最终那一遍第 1 遍（到 5 亿）2.5" in notes[2]["reading"]
    assert notes[4]["reading"] == "checkpoint-000001-evaluation.pt"
    # 封存池两个进阶各 4,000 局加开发池两个进阶各 500 局；每个进阶的最后 2 局是宿主崩溃，第 2 局有 3 帧溢出。
    assert notes[6]["reading"] == "报告用到的评测局里遇到 Crystal Sphere 4 次"
    assert notes[7]["reading"].startswith("报告用到的评测局共 9,000 局：实体记录或候选动作溢出的帧 12 帧（在 4 局里），宿主崩溃 8 局，触到单局步数上限 0 局")
    assert "没比到的场合 potion_discard" in notes[8]["reading"]
    assert notes[9]["reading"] == "作废 0 遍"
    assert notes[10]["reading"] == "放行这些评测的通过记录：0123abcd.json"
    assert notes[11]["reading"] == "进阶 0 的局占的模拟步：最终那一遍第 1 遍 4.0%"
    assert "11. **训练局的进阶**" in text


@pytest.mark.parametrize(
    ("missing", "item"),
    [("lockstep", "第 8 项（实机对拍的覆盖面）"), ("overflow_frames", "第 7 项（评测局里的溢出、崩溃和触顶）"), ("crystal_sphere_encounters", "第 6 项（Crystal Sphere）")],
)
def test_a_note_without_its_reading_fails_the_report_and_names_the_item(tmp_path, capsys, missing, item):
    options = {} if missing == "lockstep" else {FIVE: {"drop": missing}}
    run = write_run(tmp_path, "final-1", "final", "control", {FIVE: sealed(1200)}, options=options)
    code, result, _ = generate(tmp_path, [run], lockstep=missing != "lockstep")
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
