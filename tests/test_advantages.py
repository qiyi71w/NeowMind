"""奖励、价值读数、两条链上的优势和价值头的学习目标：手造的片段，纯计算，不跑网络。

期望值都按奖励表和标量的读数逐段手算，不经被测代码里的分项写法。
"""

import math

import pytest
import torch

from neowmind import network_inputs as inputs
from neowmind.advantages import (
    COMPONENT_REWARDS,
    Decision,
    NextDecision,
    RunEnd,
    Segment,
    combat_restarted,
    compute_targets,
    decision_frames,
    remaining,
    scalar_values,
    standardize,
    step_rewards,
)
from neowmind.host_protocol import EndReason
from neowmind.learner import LearnerSettings, prepare_batch
from test_policy_network import CANDIDATE_LIMIT, ENTITY_LIMIT, FOE, HERO, Frame

LAMBDA = 0.95
BOSS = 7  # 遭遇的词表编号，只看第几幕
FLOOR_REWARD = (0.0025, 0.005, 0.01)
EVENT_REWARD = (0.025, 0.125, 0.375, 1.0)


def fight(hp: int = 60, max_hp: int = 80, ascension: int = 10) -> bytes:
    frame = Frame(occasion=1, in_combat=True, ascension=ascension)
    frame.entity(inputs.PLAYER, HERO, values={0: hp, 1: max_hp})
    enemy = frame.entity(inputs.ENEMY, FOE, values={0: 40, 1: 44})
    frame.candidate(2)
    frame.candidate(1, -1, enemy)
    return frame.payload()


def outside(hp: int = 60, max_hp: int = 80) -> bytes:
    frame = Frame(occasion=2, in_combat=False)
    frame.entity(inputs.PLAYER, HERO, values={0: hp, 1: max_hp})
    option = frame.entity(inputs.OPTION, 1, zone=7)
    frame.candidate(9, option)
    frame.candidate(11)
    return frame.payload()


def logit(p: float) -> float:
    if p == 0:
        return -math.inf
    return math.log(p / (1 - p))


def readout(floors=(0.0, 0.0, 0.0), events=(0.0, 0.0, 0.0, 0.0), hp: float = 0.0) -> tuple[float, ...]:
    """价值头的 8 个原始输出：楼层照给，四项一次性奖励给概率、存成 logit。"""
    return (*floors, *(logit(p) for p in events), hp)


def scalar_value(values: tuple[float, ...], claimed: int) -> float:
    """手算的 V：16 × (0.0025 y₁ + 0.005 y₂ + 0.01 y₃) + Σ 一次性奖励 × 没领过时的概率。"""
    total = sum(16 * reward * y for reward, y in zip(FLOOR_REWARD, values[:3]))
    for event, reward in enumerate(EVENT_REWARD):
        if not claimed >> event & 1:
            total += reward / (1 + math.exp(-values[3 + event]))
    return total


def decision(payload: bytes, values: tuple[float, ...], facts=(), end: RunEnd | None = None) -> Decision:
    return Decision(payload=payload, action=0, log_prob=math.log(0.5), values=values, facts=tuple(facts), end=end)


def targets_of(*segments: Segment):
    return compute_targets(
        segments, decision_frames(segments, ENTITY_LIMIT, CANDIDATE_LIMIT), lambda_in_combat=LAMBDA, lambda_out_of_combat=LAMBDA
    )


def random_readout(generator: torch.Generator) -> tuple[float, ...]:
    return tuple(torch.randn(8, generator=generator).tolist())


# ---------------------------------------------------------------------------
# 价值验收表第一行：还原值，两条链上分项合成与标量一致
# ---------------------------------------------------------------------------


def test_one_act_floor_output_reads_back_as_sixteen_floors_of_that_act():
    for act, expected in enumerate((0.04, 0.08, 0.16)):
        floors = [0.0, 0.0, 0.0]
        floors[act] = 1.0
        values = torch.tensor([readout(tuple(floors))])
        assert scalar_values(remaining(values, torch.tensor([0]))).item() == pytest.approx(expected)
        # 奖励表：这一幕 16 次到新的一层，奖励合起来正是这个数。
        sixteen = step_rewards(0, [(1, act, floor) for floor in range(16)], None)
        assert sixteen.floors == 16
        assert (torch.tensor(sixteen.components) @ COMPONENT_REWARDS).item() == pytest.approx(expected)


def test_two_chains_match_the_scalar_advantages_step_by_step():
    """一局在第一幕选路线、打 Boss、进第二幕后连着两个事件、再进一场战斗时到了批的边界；另一段打到一半死了。

    中间只有一个候选动作的步（奖励界面、只有一条路的地图）不是网络决策：打完 Boss 之后进第二幕第一层的事实
    记在 Boss 战最后一个网络决策的那一段里。
    """
    generator = torch.Generator().manual_seed(3)
    v = [random_readout(generator) for _ in range(6)]
    following = random_readout(generator)
    run = Segment(
        (
            decision(outside(), v[0], facts=[(1, 0, 15)]),  # 选路线，到了第一幕第 15 层
            decision(fight(), v[1]),
            decision(fight(), v[2], facts=[(2, BOSS, 0), (1, 1, 17)]),  # 打赢第一幕 Boss，自走进了第二幕的一层
            decision(outside(hp=50), v[3]),  # 第二幕的事件，同一层
            decision(outside(hp=50), v[4], facts=[(1, 1, 18)]),
            decision(fight(hp=50), v[5]),
        ),
        next_decision=NextDecision(fight(hp=45), following),
    )
    w = [random_readout(generator) for _ in range(2)]
    died = Segment((decision(outside(), w[0], facts=[(1, 0, 3)]), decision(fight(), w[1], end=RunEnd(EndReason.DEATH, 0, 80))))
    targets = targets_of(run, died)

    claimed = [0, 0, 0, 1, 1, 1]
    V = [scalar_value(values, bit) for values, bit in zip(v, claimed)]
    V_next = scalar_value(following, 1)
    R = [0.0025, 0.0, 0.025 + 0.005, 0.0, 0.005, 0.0]
    # 战斗内那条链：第 2 行之后这场战斗结束，接第 3 行的价值、不接它的优势。
    A2 = R[2] + V[3] - V[2]
    A1 = R[1] + V[2] - V[1] + LAMBDA * A2
    A5 = R[5] + V_next - V[5]
    # 战斗外那条链：第 0 行到第 3 行之间到了两层（跨幕接着数），第 3、4 行在同一层。
    A4 = R[4] + R[5] + V_next - V[4]
    A3 = R[3] + V[4] - V[3] + LAMBDA**0 * A4
    A0 = R[0] + R[1] + R[2] + V[3] - V[0] + LAMBDA**2 * A3
    # 死了的那一段：终点之后的价值是 0。
    W = [scalar_value(values, 0) for values in w]
    B1 = 0.0 - W[1]
    B0 = 0.0025 + 0.0 - W[0]

    assert targets.in_combat.tolist() == [False, True, True, False, False, True, False, True]
    assert targets.rewards.tolist() == pytest.approx(R + [0.0025, 0.0], abs=1e-7)
    assert targets.values.tolist() == pytest.approx(V + W, abs=1e-6)
    assert targets.advantages.tolist() == pytest.approx([A0, A1, A2, A3, A4, A5, B0, B1], abs=1e-6)


def test_back_to_back_combats_break_the_in_combat_chain_between_them():
    """两场战斗之间全是自走的步：中间到了新的一层，后一场的第一个网络决策就是前一场之后的第一个网络决策。"""
    generator = torch.Generator().manual_seed(4)
    v = [random_readout(generator) for _ in range(3)]
    following = random_readout(generator)
    segment = Segment(
        (decision(fight(hp=70), v[0], facts=[(1, 0, 4)]), decision(fight(hp=55), v[1]), decision(fight(hp=50), v[2])),
        next_decision=NextDecision(fight(hp=48), following),
    )
    targets = targets_of(segment)
    V = [scalar_value(values, 0) for values in v]
    A2 = scalar_value(following, 0) - V[2]
    A1 = V[2] - V[1] + LAMBDA * A2
    A0 = 0.0025 + V[1] - V[0]
    assert targets.advantages.tolist() == pytest.approx([A0, A1, A2], abs=1e-6)
    # HP 比例：前一场在第 1 行处已经结束（55/80）；后一场在批的边界上用下一帧自己的读数接。
    assert targets.value_targets[0, 7].item() == pytest.approx(55 / 80)
    assert targets.value_targets[2, 7].item() == pytest.approx(following[7])
    assert targets.value_targets[1, 7].item() == pytest.approx(v[2][7] + LAMBDA * (following[7] - v[2][7]))


def test_a_lower_turn_or_fewer_cards_played_between_two_combat_frames_means_a_new_combat():
    def globals_of(in_combat: int, turn: int, cards_played_this_combat: int) -> list[int]:
        values = [0] * 40
        values[7], values[8], values[12] = in_combat, turn, cards_played_this_combat
        return values

    assert combat_restarted(globals_of(1, 3, 5), globals_of(1, 1, 0))
    assert combat_restarted(globals_of(1, 1, 2), globals_of(1, 1, 0))
    # 同一场战斗里：打出的牌先开了选牌（牌数还没加）、接着出牌、过了一个回合。
    assert not combat_restarted(globals_of(1, 1, 2), globals_of(1, 1, 2))
    assert not combat_restarted(globals_of(1, 1, 2), globals_of(1, 1, 3))
    assert not combat_restarted(globals_of(1, 1, 2), globals_of(1, 2, 2))
    # 有一帧不在战斗中：本来就不当成同一场。
    assert not combat_restarted(globals_of(1, 3, 5), globals_of(0, 0, 0))
    assert not combat_restarted(globals_of(0, 0, 0), globals_of(1, 1, 0))


def test_hp_ratio_target_follows_the_in_combat_chain_and_only_combat_rows_learn_it():
    generator = torch.Generator().manual_seed(5)
    v = [random_readout(generator) for _ in range(4)]
    following = random_readout(generator)
    segment = Segment(
        (decision(outside(), v[0], facts=[(1, 0, 2)]), decision(fight(), v[1]), decision(fight(), v[2]), decision(outside(hp=30, max_hp=80), v[3])),
        next_decision=NextDecision(outside(hp=30, max_hp=80), following),
    )
    targets = targets_of(segment)
    end_of_fight = 30 / 80  # 战斗之后第一个网络决策的观测里的 HP 比例
    assert targets.value_targets[2, 7].item() == pytest.approx(end_of_fight)
    assert targets.value_targets[1, 7].item() == pytest.approx(v[2][7] + LAMBDA * (end_of_fight - v[2][7]))
    assert targets.value_targets[0, 7].item() == 0 and targets.value_targets[3, 7].item() == 0


# ---------------------------------------------------------------------------
# 价值验收表第二行：一次性奖励恰在批的边界上
# ---------------------------------------------------------------------------


def test_event_won_right_at_the_batch_boundary_targets_exactly_one():
    p = (0.3, 0.2, 0.1, 0.05)
    won = Segment(
        (decision(outside(), readout(events=(0.6, 0.2, 0.1, 0.05))), decision(fight(), readout(events=(0.7, 0.2, 0.1, 0.05)), facts=[(2, BOSS, 0)])),
        next_decision=NextDecision(outside(), readout(events=p)),
    )
    targets = targets_of(won)
    assert targets.value_targets[1, 3].item() == 1.0  # 不是 1 + 0.3
    assert targets.value_targets[0, 3].item() == 1.0  # 战斗外那条链跨过这场战斗，也是 1
    assert targets.rewards[1].item() == pytest.approx(0.025)

    # 下一批的第一行：这一项已领，剩余价值和目标都是 0，下一帧的 0.3 不算。
    later = Segment((decision(outside(), readout(events=p), facts=[(1, 1, 17)]),), claimed=0b0001, next_decision=NextDecision(fight(), readout(events=p)))
    later_targets = targets_of(later)
    assert later_targets.value_targets[0, 3].item() == 0.0
    assert later_targets.values[0].item() == pytest.approx(0.125 * 0.2 + 0.375 * 0.1 + 1.0 * 0.05)

    # 只是跨批、没打赢：边界上用下一帧的 0.3 接。
    plain = Segment((decision(fight(), readout(events=(0.5, 0.2, 0.1, 0.05))),), next_decision=NextDecision(fight(), readout(events=p)))
    assert targets_of(plain).value_targets[0, 3].item() == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# 价值验收表第三行：最后一幕的两种情形，死亡和触顶，第 8 个输出
# ---------------------------------------------------------------------------


def test_ascension_zero_final_boss_wins_both_events_and_ends_at_zero_value():
    values = readout(floors=(0.0, 0.0, 0.2), events=(0.9, 0.8, 0.7, 0.6), hp=0.4)
    final = Segment((decision(fight(hp=50, ascension=0), values, facts=[(2, BOSS, 2)], end=RunEnd(EndReason.VICTORY, 50, 80)),), claimed=0b0011)
    targets = targets_of(final)
    assert targets.value_targets[0, 5:7].tolist() == [1.0, 1.0]
    assert targets.rewards[0].item() == pytest.approx(1.375)
    V = scalar_value(values, 0b0011)
    assert targets.values[0].item() == pytest.approx(V)
    assert targets.advantages[0].item() == pytest.approx(1.375 - V)  # 终点价值是 0
    assert targets.value_targets[0, 7].item() == pytest.approx(50 / 80)  # 通关那场战斗之后没有观测，用结局里的 HP


def test_ascension_ten_first_final_boss_pays_only_its_own_reward_and_keeps_victory_open():
    before = readout(events=(0.9, 0.8, 0.7, 0.4))
    after = readout(events=(0.9, 0.8, 0.8, 0.45))
    first = Segment((decision(fight(), before, facts=[(2, BOSS, 2)]),), claimed=0b0011, next_decision=NextDecision(outside(), after))
    targets = targets_of(first)
    assert targets.rewards[0].item() == pytest.approx(0.375)
    assert targets.value_targets[0, 5].item() == 1.0
    assert targets.value_targets[0, 6].item() == pytest.approx(0.45)  # 下一帧仍可预测通关
    assert targets.advantages[0].item() == pytest.approx(0.375 + 0.45 - scalar_value(before, 0b0011))

    # 下一帧不再计这个 Boss。
    later = Segment((decision(outside(), after),), claimed=0b0111, next_decision=NextDecision(fight(), after))
    assert targets_of(later).values[0].item() == pytest.approx(0.45)

    # 第二个 Boss 和通关：第二个 Boss 不再领"最后一幕第一个 Boss"，只发通关的 1.0。
    second = Segment((decision(fight(hp=20), after, facts=[(2, BOSS + 1, 2)], end=RunEnd(EndReason.VICTORY, 20, 80)),), claimed=0b0111)
    second_targets = targets_of(second)
    assert second_targets.rewards[0].item() == pytest.approx(1.0)
    assert second_targets.value_targets[0, 6].item() == 1.0


@pytest.mark.parametrize("reason", [EndReason.DEATH, EndReason.STEP_LIMIT])
def test_death_and_step_limit_add_no_future_reward(reason):
    values = readout(floors=(0.0, 0.5, 0.9), events=(0.9, 0.8, 0.7, 0.6), hp=0.5)
    ended = Segment((decision(fight(hp=30), values, facts=[(1, 2, 40)], end=RunEnd(reason, 30, 80)),), claimed=0b0011)
    targets = targets_of(ended)
    assert targets.rewards[0].item() == pytest.approx(0.01)
    assert targets.advantages[0].item() == pytest.approx(0.01 - scalar_value(values, 0b0011))
    assert targets.value_targets[0].tolist() == pytest.approx([0.0, 0.0, 1 / 16, 0.0, 0.0, 0.0, 0.0, 0.0])


def test_hp_output_changes_neither_value_nor_advantage():
    generator = torch.Generator().manual_seed(6)
    v = [random_readout(generator) for _ in range(4)]
    following = random_readout(generator)
    payloads = (outside(), fight(), fight(), outside())
    facts = ([(1, 0, 1)], [], [], [])

    def build(hp_shift: float) -> Segment:
        shifted = [(*values[:7], values[7] + hp_shift) for values in v]
        return Segment(
            tuple(decision(payload, values, facts=fact) for payload, values, fact in zip(payloads, shifted, facts)),
            next_decision=NextDecision(fight(), (*following[:7], following[7] + hp_shift)),
        )

    plain, shifted = targets_of(build(0.0)), targets_of(build(3.0))
    assert torch.equal(plain.values, shifted.values) and torch.equal(plain.advantages, shifted.advantages)
    assert torch.equal(plain.value_targets[:, :7], shifted.value_targets[:, :7])
    assert plain.value_targets[1, 7] != shifted.value_targets[1, 7]


# ---------------------------------------------------------------------------
# 标准化和片段的约定
# ---------------------------------------------------------------------------


def test_each_group_is_standardized_once_over_the_whole_batch():
    generator = torch.Generator().manual_seed(7)
    first = (outside(), fight(), fight(), outside())
    segments = (
        Segment(
            tuple(decision(payload, random_readout(generator), facts=[(1, 0, i)]) for i, payload in enumerate(first)),
            next_decision=NextDecision(fight(), random_readout(generator)),
        ),
        Segment(
            (
                decision(fight(), random_readout(generator)),
                decision(outside(), random_readout(generator)),
                decision(fight(), random_readout(generator), end=RunEnd(EndReason.DEATH, 0, 80)),
            )
        ),
    )
    raw = targets_of(*segments)
    prepared = prepare_batch(segments, ENTITY_LIMIT, CANDIDATE_LIMIT, LearnerSettings())
    for group in (raw.in_combat, ~raw.in_combat):
        part = raw.advantages[group]
        expected = (part - part.mean()) / part.std(correction=0)
        assert torch.allclose(prepared.advantages[group], expected, atol=1e-5)
    assert torch.equal(prepared.advantages, standardize(raw.advantages, raw.in_combat))
    assert torch.equal(prepared.value_targets, raw.value_targets)


def test_segment_needs_the_next_decision_exactly_when_the_run_goes_on():
    values = readout()
    with pytest.raises(ValueError):
        Segment((decision(fight(), values),))
    with pytest.raises(ValueError):
        Segment((decision(fight(), values, end=RunEnd(EndReason.DEATH, 0, 80)),), next_decision=NextDecision(fight(), values))
