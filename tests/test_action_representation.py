"""动作表示在接通的整条路径上：真的宿主布置好局面（``check-scenario --socket``），帧经协议到训练程序，
过采样端用的那一套（raw_batch、槽位安排、SamplingForward），看实际送进打分头的目标槽和槽里的特征；
选哪个候选动作由这里按网络输入里看到的东西定，宿主照着走，再报游戏里实际发生了什么。

网络是刚初始化的：这里比的是输入和指针，不要求它已经学会。
"""

import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

from neowmind import host_protocol as protocol
from neowmind.network_inputs import (
    ENTITY_NUMBERS,
    OPTION,
    OPTION_MEMBER,
    PILE_RECORD,
    build_static_inputs,
    fallback_length,
    raw_batch,
)
from neowmind.policy_network import PolicyNetwork, SamplingForward

REPO_ROOT = Path(__file__).resolve().parents[1]
HOST_BINARY = REPO_ROOT / "host" / "NeowMind.Host" / "bin" / "Release" / "net9.0" / "linux-x64" / "neowmind-host"

pytestmark = pytest.mark.skipif(
    "NEOWMIND_GAME_DIR" not in os.environ or not HOST_BINARY.exists(),
    reason="要有构建好的宿主和 NEOWMIND_GAME_DIR 指向的固定版本副本",
)

# 帧里的下标和取值，见 docs/host-design.md 的"帧"一节。
ENTITY_KIND, ENTITY_ID, ENTITY_ZONE = 0, 1, 2
ENTITY_VALUE = 5
CARD_COST, CARD_UPGRADE, RECORD_COUNT = ENTITY_VALUE + 0, ENTITY_VALUE + 2, ENTITY_VALUE + 6
ZONE_DISCARD, ZONE_DECK = 3, 5
CANDIDATE_CATEGORY, CANDIDATE_FIRST = 0, 1
PLAY_CARD, PICK_CARD, CONFIRM, PICK_OPTION = 1, 5, 6, 9
GLOBAL_SELECTION_MIN, GLOBAL_SELECTION_MAX = 17, 18
GLOBAL_ENTITIES_BEFORE, GLOBAL_CANDIDATES_BEFORE = 23, 24
FAULT_FRAME_CAPACITY = 1

COST_COLUMN = 3 * [field.name for field in ENTITY_NUMBERS].index("费用")


class Seen:
    """一帧，连同它在打分头入口的样子。"""

    def __init__(self, forward: SamplingForward, names: list[str], step: protocol.Step) -> None:
        self.step = step
        self.names = names
        batch = raw_batch(
            [step.payload],
            forward.entity_limit,
            forward.candidate_limit,
            entity_length=forward.entity_limit,
            candidate_length=forward.candidate_limit,
        )
        captured: list[torch.Tensor] = []
        trunk: list[torch.Tensor] = []
        hooks = [
            forward.network.pointers[0].register_forward_hook(lambda _module, inputs, _output: captured.append(inputs[0])),
            forward.network.final_norm.register_forward_hook(lambda _module, _inputs, output: trunk.append(output)),
        ]
        try:
            outputs = forward(batch)
            scores, self.length = outputs.scores, outputs.attention_length
        finally:
            for hook in hooks:
                hook.remove()
        encoder = forward.network.encoder
        with torch.no_grad():
            plan = encoder.plan(batch)
            self.slot_features = forward.network.encode(batch, plan, self.length, forward.table)[0]
        self.scores = scores[0]
        # 打分头第一个指针那一路实际收到的输入：主干在目标槽上的输出，(候选动作, 宽度)。
        self.pointer_inputs = captured[0][0]
        # 同一次前向里主干在每个槽上的输出，(槽, 宽度)。
        self.trunk_outputs = trunk[0][0]
        self.target_slots = plan.pointer_slot[0, :, 0].tolist()
        self.record_slots = plan.record_slot[0].tolist()
        self.record_targets = plan.record_target[0].tolist()
        self.record_weights = plan.record_weight[0].tolist()
        self.attention_count = int(plan.attention_count[0])
        self.valid = int(plan.candidate_valid[0].sum())
        self.record_numbers = encoder.entity_inputs(batch).numbers[0]

    def candidates(self, category: int) -> list[int]:
        return [index for index, candidate in enumerate(self.step.candidates) if candidate[CANDIDATE_CATEGORY] == category]

    def record_in_slot(self, slot: int) -> int:
        """占着这个槽的那一条实体记录在帧里的下标。"""
        (record,) = [index for index, own in enumerate(self.record_slots) if own == slot]
        return record

    def target(self, candidate: int) -> tuple[int, ...]:
        """候选动作的目标槽里的那一条实体记录。"""
        return self.step.entities[self.record_in_slot(self.target_slots[candidate])]

    def target_name(self, candidate: int) -> str:
        return self.names[self.target(candidate)[ENTITY_ID]]

    def members(self, candidate: int) -> list[str]:
        """汇进候选动作目标槽的选项成员：名字和张数（张数就是汇进去的权重）。"""
        slot = self.target_slots[candidate]
        return sorted(
            f"{self.names[entity[ENTITY_ID]]}x{round(self.record_weights[index])}"
            for index, entity in enumerate(self.step.entities)
            if entity[ENTITY_KIND] == OPTION_MEMBER and self.record_targets[index] == slot
        )


def play_scenario(name: str, tmp_path: Path, decide) -> tuple[dict, list[list[Seen]], list[protocol.HostFault]]:
    """布置好的局面由这里回动作。返回宿主报的事实、每一局看到的帧（照对局记录重走的局不经过这里）、收到的故障。"""
    socket_path = tmp_path / "scenario.sock"
    runs: list[list[Seen]] = [[]]
    faults: list[protocol.HostFault] = []
    with protocol.HostListener(socket_path) as listener:
        process = subprocess.Popen(
            [str(HOST_BINARY), "check-scenario", "--scenario", name, "--socket", str(socket_path)], stdout=subprocess.PIPE, text=True
        )
        try:
            connection = listener.accept(timeout=120)
            hello = connection.hello
            torch.manual_seed(0)
            network = PolicyNetwork("128x4", build_static_inputs(hello.vocabulary, hello.content_table))
            forward = SamplingForward(network, entity_limit=hello.entity_limit, candidate_limit=hello.candidate_limit, fp16=False)
            names = hello.vocabulary_names()
            while True:
                try:
                    message = connection.receive()
                except protocol.HostFault as fault:
                    faults.append(fault)
                    runs.append([])
                    continue
                except protocol.ProtocolError:
                    break  # 宿主打完，关了连接
                if isinstance(message, protocol.Outcome):
                    runs.append([])
                    continue
                seen = Seen(forward, names, message)
                runs[-1].append(seen)
                connection.act(message.step, decide(len(runs) - 1, seen))
            output, _ = process.communicate(timeout=120)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    assert process.returncode == 0, output
    assert runs.pop() == []
    return json.loads(output.strip().splitlines()[-1]), runs, faults


def test_two_copies_of_a_card_with_different_costs_reach_the_scoring_head_in_their_own_slots(tmp_path):
    wanted_costs = [1, 2, 1]  # 三局：选 1 费的、选 2 费的、只倒转抽牌顺序之后再选 1 费的

    def decide(run: int, seen: Seen) -> int:
        picks = seen.candidates(PICK_CARD)
        if not picks:
            return next(c for c in seen.candidates(PLAY_CARD) if seen.target_name(c) == "model:CARD.HEADBUTT")
        return next(c for c in picks if seen.target(c)[CARD_COST] == wanted_costs[run])

    facts, runs, faults = play_scenario("discard-costs", tmp_path, decide)

    assert not faults and len(runs) == 3
    selections = [next(seen for seen in run if seen.candidates(PICK_CARD)) for run in runs]
    selection = selections[0]
    first, second = selection.candidates(PICK_CARD)
    slots = [selection.target_slots[first], selection.target_slots[second]]
    # 两个候选动作各指向自己的槽，都是逐条过注意力的槽。
    assert slots[0] != slots[1] and all(0 < slot < selection.attention_count for slot in slots)
    records = [selection.target(first), selection.target(second)]
    assert all(record[ENTITY_KIND] == PILE_RECORD and record[ENTITY_ZONE] == ZONE_DISCARD for record in records)
    # 同一张卡、同样的升级：两条记录只差公开的费用。
    assert records[0][ENTITY_ID] == records[1][ENTITY_ID] and records[0][CARD_UPGRADE] == records[1][CARD_UPGRADE]
    assert sorted(record[CARD_COST] for record in records) == [1, 2]
    numbers = [selection.record_numbers[selection.record_in_slot(slot)] for slot in slots]
    differing = (numbers[0] != numbers[1]).nonzero().flatten().tolist()
    assert differing and all(COST_COLUMN <= column < COST_COLUMN + 3 for column in differing)
    assert not torch.equal(selection.slot_features[slots[0]], selection.slot_features[slots[1]])
    assert not torch.equal(selection.pointer_inputs[first], selection.pointer_inputs[second])
    # 每个指针收到的是主干在它自己那个槽上的输出：两个对调了过不了。
    assert torch.equal(selection.pointer_inputs[first], selection.trunk_outputs[slots[0]])
    assert torch.equal(selection.pointer_inputs[second], selection.trunk_outputs[slots[1]])
    assert torch.isfinite(selection.scores[[first, second]]).all()

    # 照网络输入里的费用选，放到抽牌堆顶的就是那一张；照记录重走也是。
    assert facts["cheap_top_of_draw"] == {"instance": "cost_1_instance", "cost": 1}
    assert facts["dear_top_of_draw"] == {"instance": "cost_2_instance", "cost": 2}
    assert facts["cheap_replay_top_of_draw"] == facts["cheap_top_of_draw"] and facts["cheap_replay_identical"]
    assert facts["dear_replay_top_of_draw"] == facts["dear_top_of_draw"] and facts["dear_replay_identical"]

    # 只倒转隐藏的抽牌顺序：这一帧逐字节不变，送进打分头的东西也就不变。
    permuted = selections[2]
    assert facts["permuted_draw_order_differs"]
    assert permuted.step.payload == selection.step.payload
    assert torch.equal(permuted.pointer_inputs, selection.pointer_inputs) and torch.equal(permuted.scores, selection.scores)


def test_bundle_candidates_carry_their_own_members_and_the_two_groupings_differ_at_the_scoring_head(tmp_path):
    # 四局：ABC/DEF 选第一包、选第二包，ABD/CEF 选第一包、选第二包。
    facts, runs, faults = play_scenario("bundle-groups", tmp_path, lambda run, seen: run % 2)

    assert not faults and [len(run) for run in runs] == [1, 1, 1, 1]
    cards = ["HEADBUTT", "PERFECTED_STRIKE", "CINDER", "FLATTEN", "PREDATOR", "CELESTIAL_MIGHT"]
    groupings = {"ABC/DEF": [[0, 1, 2], [3, 4, 5]], "ABD/CEF": [[0, 1, 3], [2, 4, 5]]}
    frames = {}
    for (name, groups), run in zip(groupings.items(), runs[::2]):
        seen = frames[name] = run[0]
        # 只有两个选包的候选动作，各指向自己的选项；包里的三张牌汇在那个选项的槽里。
        assert seen.valid == 2 and seen.candidates(PICK_OPTION) == [0, 1]
        assert seen.target_slots[0] != seen.target_slots[1]
        assert all(seen.target(candidate)[ENTITY_KIND] == OPTION for candidate in (0, 1))
        for candidate, group in enumerate(groups):
            assert seen.members(candidate) == sorted(f"model:CARD.{cards[index]}x1" for index in group)
        assert [seen.members(0), seen.members(1)] == [list(group) for group in facts[name]["frame_groups"]]
        # 每次恰好得到所选的那三张，对局记录里只有一个选包的步，照它重走也一样。
        for pick in facts[name]["picks"]:
            assert pick == {
                "picked_is_bundle": True,
                "added_to_deck_is_bundle": True,
                "frame_members_are_received": True,
                "bundle_steps_recorded": 1,
                "replay_identical": True,
                "replay_added_to_deck_is_bundle": True,
            }

    # 同样六张牌的两种分法：两帧在打分头入口看得出不同。
    first, second = frames["ABC/DEF"], frames["ABD/CEF"]
    assert first.step.payload != second.step.payload
    for candidate in (0, 1):
        assert first.members(candidate) != second.members(candidate)
        assert not torch.equal(first.slot_features[first.target_slots[candidate]], second.slot_features[second.target_slots[candidate]])
        assert not torch.equal(first.pointer_inputs[candidate], second.pointer_inputs[candidate])


def test_the_193rd_record_stays_selectable_when_unreferenced_records_are_dropped(tmp_path):
    def decide(_run: int, seen: Seen) -> int:
        for candidate in seen.candidates(PICK_OPTION):
            if "SmithRestSiteOption" in seen.target_name(candidate):
                return candidate
        return (seen.candidates(PICK_CARD) or seen.candidates(CONFIRM) or [0])[0]

    facts, runs, faults = play_scenario("capacity-fits", tmp_path, decide)

    assert not faults and len(runs) == 1
    selection = next(seen for seen in runs[0] if seen.candidates(PICK_CARD))
    globals_ = selection.step.globals
    assert globals_[protocol.GLOBAL_OVERFLOW] == 1
    assert globals_[GLOBAL_ENTITIES_BEFORE] > selection.step.globals[protocol.GLOBAL_ENTITY_COUNT] <= 192
    # 能升级的只有那一张：它的候选动作留着，指向帧里留下的那条牌组记录，在打分头入口有自己的槽。
    (pick,) = selection.candidates(PICK_CARD)
    record = selection.target(pick)
    assert (record[ENTITY_KIND], record[ENTITY_ZONE], record[CARD_UPGRADE]) == (PILE_RECORD, ZONE_DECK, 0)
    assert 0 < selection.target_slots[pick] < selection.attention_count and torch.isfinite(selection.scores[pick])
    assert facts["card_selectable"] and facts["card_pointer_in_range"] and facts["card_record_is_card"]
    assert facts["card_index_before_truncation"] >= 192
    assert facts["card_upgraded_after"] == 1
    assert facts["truncation"]["overflow"] == 1 and facts["outcome_overflow_frames"] >= 1


def test_kept_candidates_of_a_truncated_multi_select_all_point_into_the_frame(tmp_path):
    facts, runs, faults = play_scenario("capacity-truncates", tmp_path, lambda _run, _seen: 0)

    assert not faults and len(runs) == 1
    # 这是多选：帧交到了客户端手上，宿主没有自己走。
    selection = runs[0][0]
    globals_ = selection.step.globals
    assert (globals_[GLOBAL_SELECTION_MIN], globals_[GLOBAL_SELECTION_MAX]) == (2, 2)
    assert globals_[protocol.GLOBAL_OVERFLOW] == 1 and globals_[GLOBAL_CANDIDATES_BEFORE] > selection.valid == 128
    picks = selection.candidates(PICK_CARD)
    assert len(picks) >= 120
    for candidate in range(selection.valid):
        if candidate in picks:
            assert selection.target(candidate)[ENTITY_KIND] == PILE_RECORD
            assert 0 < selection.target_slots[candidate] < selection.attention_count
        else:
            assert selection.target_slots[candidate] == -1
    # 留下的候选动作没有一个被掩掉；指到的牌逐条展开，这一帧走的是保底档。
    assert torch.isfinite(selection.scores[: selection.valid]).all()
    assert len({selection.target_slots[candidate] for candidate in picks}) == len(picks)
    assert selection.length == fallback_length(192)
    assert facts["kept_references_valid"] and not facts["first_selection_auto"]
    assert facts["truncation"]["overflow"] == 1 and facts["outcome_overflow_frames"] >= 1


def test_a_frame_that_cannot_hold_two_whole_candidates_is_refused_without_an_action(tmp_path):
    facts, runs, faults = play_scenario("capacity-refuses", tmp_path, lambda _run, _seen: 0)

    # 两种情形都没有帧到客户端，各收到一条格式容量不足的故障。
    assert runs == [[], []]
    assert [fault.code for fault in faults] == [FAULT_FRAME_CAPACITY, FAULT_FRAME_CAPACITY]
    for label in ("sole", "two"):
        assert facts[label]["frames_sent"] == 0 and not facts[label]["selection_answered"]
        assert facts[label]["bundle_cards_in_deck"] == 0 and "容量" in facts[label]["message"]
