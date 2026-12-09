"""学习端从一批网络决策算出的学习目标：按奖励表算奖励，把采样时价值头的读数还原成剩余价值，沿两条链算优势和
价值头的学习目标。

规则写在 docs/training-design.md 的"奖励""优势和价值头的学习目标"两节；改这里要同时改那里。价值读数都用
采样时记下的，这里不跑网络。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch

from neowmind.host_protocol import EndReason
from neowmind.network_inputs import GLOBAL_IN_COMBAT, RawBatch, player_hp_ratio, raw_batch

# 奖励表（ADR 0008）。
FLOOR_REWARDS = (0.0025, 0.005, 0.01)  # 到了新的一层：第一幕、第二幕、最后一幕
BOSS_REWARDS = (0.025, 0.125, 0.375)  # 打赢第一幕 Boss、第二幕 Boss、最后一幕第一个 Boss
VICTORY_REWARD = 1.0
# 价值头的楼层输出是"这一幕还能新到几层"除以这个数。
FLOOR_SCALE = 16

# 价值头前 7 个输出进回报和优势：三幕各自还能新到几层（÷16），四项一次性奖励仍会领到的概率。第 8 个是这场战斗
# 结束时的 HP 比例，不进回报和优势。
FLOOR_OUTPUTS = len(FLOOR_REWARDS)
COMPONENTS = 7
HP_OUTPUT = 7
# 前 7 个输出的一个单位各值多少奖励：楼层输出的 1 是 16 层。
COMPONENT_REWARDS = torch.tensor([FLOOR_SCALE * reward for reward in FLOOR_REWARDS] + [*BOSS_REWARDS, VICTORY_REWARD])
# 四项一次性奖励在已领状态里的位：0 第一幕 Boss，1 第二幕 Boss，2 最后一幕第一个 Boss，3 通关。
VICTORY_EVENT = 3
_EVENTS = 4

# 公开奖励事实的种类（docs/host-design.md 的"公开奖励事实"）：到了新的一层的值一是第几幕，打赢 Boss 的值二是第几幕。
FACT_FLOOR = 1
FACT_BOSS = 2

# 全局字段里看得出一场战斗走到哪了的两个量：回合数和本场已打出的牌数。同一场战斗里它们只增不减。
_GLOBAL_TURN = 8
_GLOBAL_CARDS_PLAYED_THIS_COMBAT = 12


@dataclass(frozen=True)
class RunEnd:
    """这一局怎么结束，和结束时的生命。通关时第 8 个输出的目标用它。"""

    reason: EndReason
    hp: int
    max_hp: int


@dataclass(frozen=True)
class Decision:
    """采样端交来的一行：一个网络决策，和它执行之后、这一局下一个网络决策之前发生的事。"""

    payload: bytes  # 这一帧
    action: int  # 选了帧里的第几个候选动作
    log_prob: float  # 采样时所选动作的对数概率
    values: tuple[float, ...]  # 采样时价值头的 8 个原始输出
    # 这一步之后宿主报的公开奖励事实：下一帧带的那几条，这一局结束了就是结局里的那几条。只有一个候选动作的步和
    # 小游戏代打的步不是网络决策，它们期间的事实都在这里。
    facts: tuple[tuple[int, int, int], ...] = ()
    end: RunEnd | None = None  # 这一步之后这一局结束了
    preference: int = 0  # 采样时带的整局偏好在这一批的偏好表里的编号；0 是不带（候选做法，见 neowmind/candidate.py）


@dataclass(frozen=True)
class NextDecision:
    """片段最后一行之后、这一局的下一个网络决策：它的帧和采样时价值头的 8 个原始输出。批的边界上用它接上。"""

    payload: bytes
    values: tuple[float, ...]


@dataclass(frozen=True)
class Segment:
    """一个无界面宿主在一批里连着的一段网络决策，可以跨局。

    claimed 是第一行之前这一局已领的一次性奖励（位见 VICTORY_EVENT 处），之后的由事实推出，新开的一局从 0 起。
    最后一行之后这一局没结束时带 next_decision，结束了就不带。
    """

    decisions: tuple[Decision, ...]
    claimed: int = 0
    next_decision: NextDecision | None = None

    def __post_init__(self) -> None:
        if not self.decisions:
            raise ValueError("片段里至少要有一个网络决策")
        if (self.decisions[-1].end is None) != (self.next_decision is not None):
            raise ValueError("片段最后一行之后这一局没结束时要带下一个网络决策，结束了就不带")


class StepRewards(NamedTuple):
    """一个网络决策之后、下一个网络决策之前拿到的奖励。"""

    components: tuple[float, ...]  # 7 项，单位同价值头前 7 个输出：每到新的一层记 1/16，一次性奖励领到记 1
    claimed: int  # 这一段之后这一局已领的一次性奖励
    floors: int  # 这一段里到了新的一层的次数
    between_combats: bool  # 这一段里有事实：到新的一层、打赢 Boss 都只发生在两场战斗之间


def step_rewards(claimed: int, facts: Sequence[tuple[int, int, int]], end: RunEnd | None) -> StepRewards:
    """按奖励表把一段的事实折成 7 项奖励。一次性奖励每局只领一次：进阶 10 最后一幕的第二个 Boss 不再领"最后一幕
    第一个 Boss"，打赢它的奖励是通关；死亡和触顶不发奖励。"""
    components = [0.0] * COMPONENTS
    floors = 0
    for kind, first, second in facts:
        if kind == FACT_FLOOR:
            components[_act(first)] += 1 / FLOOR_SCALE
            floors += 1
        elif kind == FACT_BOSS:
            event = _act(second)
            if not claimed >> event & 1:
                components[FLOOR_OUTPUTS + event] = 1.0
                claimed |= 1 << event
        else:
            raise ValueError(f"公开奖励事实的种类 {kind} 不认得")
    if end is not None and end.reason == EndReason.VICTORY:
        components[FLOOR_OUTPUTS + VICTORY_EVENT] = 1.0
        claimed |= 1 << VICTORY_EVENT
    return StepRewards(tuple(components), claimed, floors, bool(facts))


# 整局回报按奖励表里最小的那一份（第一幕每层）计：表里每一项都是它的整数倍。两局比大小时比整数，不受浮点相加的先后影响。
_RETURN_UNIT = FLOOR_REWARDS[0]
_FLOOR_UNITS = tuple(round(reward / _RETURN_UNIT) for reward in FLOOR_REWARDS)
_EVENT_UNITS = tuple(round(reward / _RETURN_UNIT) for reward in (*BOSS_REWARDS, VICTORY_REWARD))


@dataclass
class RunReturn:
    """一局的整局回报，按这一局的公开奖励事实和结局逐段加：同一张奖励表，一次性奖励每局只领一次，死亡和触顶不发奖励。"""

    units: int = 0  # 以第一幕每层的奖励为一份
    claimed: int = 0  # 已领的一次性奖励

    def add(self, facts: Sequence[tuple[int, int, int]], end: RunEnd | None = None) -> None:
        step = step_rewards(self.claimed, facts, end)
        self.units += sum(_FLOOR_UNITS[first] for kind, first, _ in facts if kind == FACT_FLOOR)
        newly = step.claimed & ~self.claimed
        self.units += sum(units for event, units in enumerate(_EVENT_UNITS) if newly >> event & 1)
        self.claimed = step.claimed

    @property
    def value(self) -> float:
        return self.units * _RETURN_UNIT


def combat_restarted(globals_: Sequence[int], next_globals: Sequence[int]) -> bool:
    """前后两个网络决策都在战斗中，下一帧的回合数却变小了，或者回合数没变而本场已打出的牌数变小了：换了一场战斗。

    compute_targets 认"还在这场战斗里"靠的是中间没有公开奖励事实，不看这两个量；采样端拿这里数那条假设不成立的次数
    （中间没有事实、却换了一场），记在训练段的记录里。
    """
    if not (globals_[GLOBAL_IN_COMBAT] and next_globals[GLOBAL_IN_COMBAT]):
        return False
    turn, next_turn = globals_[_GLOBAL_TURN], next_globals[_GLOBAL_TURN]
    cards, next_cards = globals_[_GLOBAL_CARDS_PLAYED_THIS_COMBAT], next_globals[_GLOBAL_CARDS_PLAYED_THIS_COMBAT]
    return next_turn < turn or (next_turn == turn and next_cards < cards)


def _act(index: int) -> int:
    if not 0 <= index < FLOOR_OUTPUTS:
        raise ValueError(f"第几幕是 {index}，奖励表只有三幕")
    return index


def remaining(values: torch.Tensor, claimed: torch.Tensor) -> torch.Tensor:
    """价值头前 7 个原始输出读成剩余量 (行, 7)：楼层输出照读，一次性奖励的 logit 读成概率，已领的读作 0。"""
    bits = (claimed[:, None] >> torch.arange(_EVENTS)) & 1
    return torch.cat((values[:, :FLOOR_OUTPUTS], torch.sigmoid(values[:, FLOOR_OUTPUTS:COMPONENTS]) * (1 - bits)), dim=1)


def scalar_values(components: torch.Tensor) -> torch.Tensor:
    """7 项剩余量还原成奖励单位：16 × (0.0025 y₁ + 0.005 y₂ + 0.01 y₃) + 0.025 p₁ + 0.125 p₂ + 0.375 p₃ + 1.0 p₄。"""
    return components @ COMPONENT_REWARDS


class Targets(NamedTuple):
    """一批网络决策的学习目标，按片段的顺序排。"""

    in_combat: torch.Tensor  # (行,) bool
    rewards: torch.Tensor  # (行,) 这一步之后到这一局下一个网络决策之前的奖励
    values: torch.Tensor  # (行,) 采样时的读数还原成的剩余价值
    advantages: torch.Tensor  # (行,) 没标准化的优势：战斗内的行沿战斗内那条链，战斗外的行沿战斗外那条链
    value_targets: torch.Tensor  # (行, 8)：前 7 项沿这一行的链；第 8 项沿战斗内那条链，战斗外的行是 0、不学


def decision_frames(segments: Sequence[Segment], entity_limit: int, candidate_limit: int) -> RawBatch:
    """全部网络决策的帧，按片段的顺序，实体记录和候选动作按帧的上限。"""
    payloads = [decision.payload for segment in segments for decision in segment.decisions]
    return raw_batch(payloads, entity_limit, candidate_limit, entity_length=entity_limit, candidate_length=candidate_limit)


def compute_targets(segments: Sequence[Segment], frames: RawBatch, *, lambda_in_combat: float, lambda_out_of_combat: float) -> Targets:
    """沿两条链算优势和价值头的学习目标。frames 是 decision_frames 的结果。

    战斗内那条链按网络决策衰减，在这场战斗之后的第一个网络决策处断开、用那里的价值接上。战斗外那条链只沿战斗外
    决策走，中间的战斗折成这一段拿到的奖励，每隔一层乘一次 λ。两条链在这一局结束处接 0，在批的边界上接下一个网络
    决策的价值。前 7 项各自走同一条链，优势按奖励表合成一个数；第 8 项只走战斗内那条链。
    """
    rows = frames.globals.shape[0]
    in_combat = frames.globals[:, GLOBAL_IN_COMBAT] != 0
    hp_ratio = player_hp_ratio(frames)
    readouts = torch.tensor([decision.values for segment in segments for decision in segment.decisions], dtype=torch.float32)

    # 逐行：已领状态、这一步之后的奖励、下一个网络决策在哪一行：片段里的下一行、片段之后的 next_decision（排在
    # 全部行之后），或者 -1 表示这一局结束了。
    claimed_before: list[int] = []
    rewards: list[tuple[float, ...]] = []
    floors: list[int] = []
    between_combats: list[bool] = []
    end_hp: list[float] = []
    following: list[NextDecision] = []
    following_claimed: list[int] = []
    next_row: list[int] = []
    for segment in segments:
        claimed = segment.claimed
        last = len(next_row) + len(segment.decisions) - 1
        for decision in segment.decisions:
            here = len(next_row)
            step = step_rewards(claimed, decision.facts, decision.end)
            claimed_before.append(claimed)
            rewards.append(step.components)
            floors.append(step.floors)
            between_combats.append(step.between_combats)
            end = decision.end
            end_hp.append(end.hp / end.max_hp if end is not None and end.reason == EndReason.VICTORY else 0.0)
            if end is not None:
                next_row.append(-1)
            elif here != last:
                next_row.append(here + 1)
            else:
                next_row.append(rows + len(following))
                following.append(segment.next_decision)
                following_claimed.append(step.claimed)
            claimed = 0 if end is not None else step.claimed

    # 下一个网络决策的读数、是否在战斗中、HP 比例：全部行之后接片段之后的那些，最后一行全零给结束了的局。
    current = remaining(readouts, torch.tensor(claimed_before))
    if following:
        entity_limit, candidate_limit = frames.entities.shape[1], frames.candidates.shape[1]
        after = raw_batch([item.payload for item in following], entity_limit, candidate_limit)
        after_readouts = torch.tensor([item.values for item in following], dtype=torch.float32)
        after_current = remaining(after_readouts, torch.tensor(following_claimed))
        after_combat = after.globals[:, GLOBAL_IN_COMBAT] != 0
        after_hp = player_hp_ratio(after)
    else:
        after_readouts = torch.zeros(0, 8)
        after_current = torch.zeros(0, COMPONENTS)
        after_combat = torch.zeros(0, dtype=torch.bool)
        after_hp = torch.zeros(0)
    successor = torch.tensor(next_row)
    linked = (successor >= 0) & (successor < rows)
    ended = successor < 0
    index = torch.where(ended, rows + len(following), successor)
    next_values = torch.cat((current, after_current, torch.zeros(1, COMPONENTS)))[index]
    next_hp_output = torch.cat((readouts[:, HP_OUTPUT], after_readouts[:, HP_OUTPUT], torch.zeros(1)))[index]
    next_combat = torch.cat((in_combat, after_combat, torch.zeros(1, dtype=torch.bool)))[index]
    next_hp = torch.where(ended, torch.tensor(end_hp), torch.cat((hp_ratio, after_hp, torch.zeros(1)))[index])

    reward = torch.tensor(rewards, dtype=torch.float32)
    # 下一个网络决策还在这场战斗里：两步都在战斗中，中间没有只在两场战斗之间才有的事实。
    same_combat = in_combat & next_combat & ~torch.tensor(between_combats)
    hp_reward = torch.where(in_combat & ~same_combat, next_hp, 0.0)
    hp_next = torch.where(same_combat, next_hp_output, 0.0)

    # 战斗内那条链的 8 项：前 7 项加 HP 比例。
    combat_reward = torch.cat((reward, hp_reward[:, None]), dim=1)
    combat_next = torch.cat((next_values, hp_next[:, None]), dim=1)
    combat_current = torch.cat((current, readouts[:, HP_OUTPUT : HP_OUTPUT + 1]), dim=1)
    combat_continues = (same_combat & linked).float()
    # 战斗外那条链：到下一个战斗外决策、这一局结束或片段末尾为止，奖励直接相加；下一行是战斗外决策时接它的优势。
    outside_stops = ~linked | ~next_combat
    outside_links = (linked & ~next_combat).float()
    outside_decay = lambda_out_of_combat ** torch.tensor(floors, dtype=torch.float32)

    # 各片段补到一样长，按位置从后往前一起算。补的位置在每个片段最后一行之后，最后一行不接后面。
    lengths = torch.tensor([len(segment.decisions) for segment in segments])
    width = int(lengths.max())
    position = torch.arange(width)
    real = position[None, :] < lengths[:, None]
    padded_index = torch.where(real, (lengths.cumsum(0) - lengths)[:, None] + position[None, :], rows)

    def padded(values: torch.Tensor) -> torch.Tensor:
        return torch.cat((values, values.new_zeros((1, *values.shape[1:]))))[padded_index]

    c_reward, c_next, c_current, c_continues = padded(combat_reward), padded(combat_next), padded(combat_current), padded(combat_continues)
    o_reward, o_next, o_current = padded(reward), padded(next_values), padded(current)
    o_stops, o_links, o_decay = padded(outside_stops), padded(outside_links), padded(outside_decay)
    combat_returns = torch.empty_like(c_reward)
    outside_returns = torch.empty_like(o_reward)
    segments_count = len(segments)
    combat_after = torch.zeros(segments_count, COMPONENTS + 1)  # 下一行在战斗内那条链上的优势
    outside_after = torch.zeros(segments_count, COMPONENTS)  # 下一行在战斗外那条链上的优势
    collected = torch.zeros(segments_count, COMPONENTS)  # 到下一个战斗外决策为止的奖励，加片段末尾接上的价值
    carried = torch.zeros(segments_count, COMPONENTS)  # 下一个战斗外决策起的那部分，已按相隔的层数衰减
    for column in range(width - 1, -1, -1):
        target = c_reward[:, column] + c_next[:, column] + lambda_in_combat * c_continues[:, column, None] * combat_after
        combat_after = target - c_current[:, column]
        combat_returns[:, column] = target
        stops = o_stops[:, column, None]
        collected = torch.where(stops, o_reward[:, column] + o_next[:, column], o_reward[:, column] + collected)
        carried = o_decay[:, column, None] * torch.where(stops, o_links[:, column, None] * outside_after, carried)
        outside_target = collected + carried
        outside_after = outside_target - o_current[:, column]
        outside_returns[:, column] = outside_target
    combat_returns = combat_returns[real]
    outside_returns = outside_returns[real]

    returns = torch.where(in_combat[:, None], combat_returns[:, :COMPONENTS], outside_returns)
    hp_target = torch.where(in_combat, combat_returns[:, HP_OUTPUT], 0.0)
    return Targets(
        in_combat=in_combat,
        rewards=scalar_values(reward),
        values=scalar_values(current),
        advantages=scalar_values(returns - current),
        value_targets=torch.cat((returns, hp_target[:, None]), dim=1),
    )


def standardize(advantages: torch.Tensor, in_combat: torch.Tensor) -> torch.Tensor:
    """战斗内、战斗外两组各自减均值、除以标准差（总体标准差，加 1e-8 免得除以零）。整批做一次。"""
    result = torch.empty_like(advantages)
    for group in (in_combat, ~in_combat):
        part = advantages[group]
        if part.numel():
            result[group] = (part - part.mean()) / (part.std(correction=0) + 1e-8)
    return result
