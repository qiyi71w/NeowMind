"""学习端：一批网络决策走完 32 步权重更新，每次走了的权重更新之后更新滑动平均权重；候选做法的首选另在 32 步之后走整局
回报那一步；记下这一批的诊断量。

PPO 的损失、一次权重更新的顺序、优化器、学习率和诊断量写在 docs/training-design.md 的"PPO 更新""优化器和
滑动平均权重""学习端每批记的量"几节，整局偏好和整局回报那一步写在"候选做法"一节；改这里要同时改那里。奖励、优势和
价值头的学习目标在 neowmind/advantages.py。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from neowmind.advantages import (
    COMPONENTS,
    FLOOR_OUTPUTS,
    HP_OUTPUT,
    Segment,
    compute_targets,
    decision_frames,
    standardize,
)
from neowmind.candidate import (
    METHOD_CONTROL,
    METHOD_PREFERRED,
    PROBE_SIGNAL_CHECK,
    CandidateSettings,
    FinishedPair,
    PreferenceTable,
    preference_length,
)
from neowmind.host_protocol import GLOBAL_CANDIDATE_COUNT, GLOBAL_ENTITY_COUNT
from neowmind.network_inputs import RawBatch
from neowmind.policy_network import OUT_OF_COMBAT, PolicyNetwork, learner_forward


@dataclass(frozen=True)
class LearnerSettings:
    """学习端的定数（ADR 0012、0013、0014；数值见 docs/training-design.md 的"学习端"一节），不随训练变。"""

    batch_decisions: int = 32_768  # 一批的网络决策数
    passes: int = 2  # 重用遍数
    steps_per_pass: int = 16  # 每遍的权重更新次数：每次 2,048 行
    clip_range: float = 0.2  # 概率比裁在 1 ± 这个数
    value_coefficient: float = 0.5  # 价值头 8 项的损失直接相加，再乘这个数
    entropy_in_combat: float = 0.01
    entropy_out_of_combat: float = 0.03
    lambda_in_combat: float = 0.95  # 战斗内那条链每隔一个网络决策乘一次
    lambda_out_of_combat: float = 0.95  # 战斗外那条链每隔一层乘一次
    learning_rate: float = 3e-4  # 学习率的起点
    warmup_steps: int = 2_000_000  # 线性预热的累计模拟步 W
    decay_steps: int = 200_000_000  # 平方根下降的累计模拟步 s₀
    weight_decay: float = 0.01  # 只加在矩阵权重上
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_epsilon: float = 1e-8
    gradient_clip: float = 1.0  # 全局范数
    average_decay: float = 0.9997  # 滑动平均权重每次权重更新的衰减
    sparse_report_every: int = 100  # 每隔这么多批多记一次主干的梯度范数和权重的范数


def learning_rate(simulation_steps: int, settings: LearnerSettings = LearnerSettings()) -> float:
    """这一批交给学习端时的累计模拟步 s 对应的学习率：起点 × min(1, s/W) / √(1 + s/s₀)，一批之内不变。"""
    s = simulation_steps
    return settings.learning_rate * min(1.0, s / settings.warmup_steps) / math.sqrt(1.0 + s / settings.decay_steps)


def matrix_weights(network: PolicyNetwork) -> list[tuple[str, nn.Parameter]]:
    """加权重衰减的矩阵权重：每个线性层的权重，和打分头最后一层的两组权重。其余参数（嵌入表、偏置、LayerNorm）不加。"""
    linear = {id(module.weight) for module in network.modules() if isinstance(module, nn.Linear)}
    linear.add(id(network.score_weights))
    return [(name, parameter) for name, parameter in network.named_parameters() if id(parameter) in linear]


class PreparedBatch(NamedTuple):
    """学习端拿来走权重更新的一批：帧和采样时的记录，加整批算一次的优势和价值头的学习目标。"""

    frames: RawBatch  # 实体记录和候选动作按帧的上限
    actions: torch.Tensor  # (行,) long
    log_probs: torch.Tensor  # (行,) float32，采样时所选动作的对数概率（带着这一局的整局偏好）
    in_combat: torch.Tensor  # (行,) bool
    advantages: torch.Tensor  # (行,) 战斗内、战斗外两组各自标准化过
    value_targets: torch.Tensor  # (行, 8)
    preferences: torch.Tensor  # (行,) long，采样时带的整局偏好在这一批偏好表里的编号；0 是不带

    def to(self, device: torch.device | str) -> PreparedBatch:
        return PreparedBatch(self.frames.to(device), *(tensor.to(device) for tensor in self[1:]))


def prepare_batch(segments: Sequence[Segment], entity_limit: int, candidate_limit: int, settings: LearnerSettings) -> PreparedBatch:
    """算一批的学习目标。优势和目标都用采样时的价值读数，两遍之间不重算。"""
    frames = decision_frames(segments, entity_limit, candidate_limit)
    targets = compute_targets(
        segments, frames, lambda_in_combat=settings.lambda_in_combat, lambda_out_of_combat=settings.lambda_out_of_combat
    )
    decisions = [decision for segment in segments for decision in segment.decisions]
    return PreparedBatch(
        frames=frames,
        actions=torch.tensor([decision.action for decision in decisions]),
        log_probs=torch.tensor([decision.log_prob for decision in decisions], dtype=torch.float32),
        in_combat=targets.in_combat,
        advantages=standardize(targets.advantages, targets.in_combat),
        value_targets=targets.value_targets,
        preferences=torch.tensor([decision.preference for decision in decisions]),
    )


def update_schedule(expanded: torch.Tensor, passes: int, steps_per_pass: int, generator: torch.Generator) -> list[tuple[torch.Tensor, ...]]:
    """一批的权重更新排程，每步是（有展开那组的行，没展开那组的行）。

    每遍把两组各自打乱、切成 steps_per_pass 份（各份行数最多差 1），第 i 步用两组各一份；每遍每行恰好用一次。
    两组多出来的那一行错开放：有展开那组的排在前几步，没展开那组的排在后几步，批量能被 steps_per_pass 整除时
    每步合起来的行数都一样。
    """
    groups = (torch.nonzero(expanded).flatten(), torch.nonzero(~expanded).flatten())
    schedule: list[tuple[torch.Tensor, ...]] = []
    for _ in range(passes):
        expanded_parts, plain_parts = (
            torch.tensor_split(group[torch.randperm(len(group), generator=generator)], steps_per_pass) for group in groups
        )
        schedule.extend(zip(expanded_parts, reversed(plain_parts)))
    return schedule


def take_rows(frames: RawBatch, rows: torch.Tensor) -> RawBatch:
    """取出这些行，实体记录和候选动作补到这几行里最长的。"""
    globals_ = frames.globals[rows]
    entity_length = max(1, int(globals_[:, GLOBAL_ENTITY_COUNT].max()))
    candidate_length = max(1, int(globals_[:, GLOBAL_CANDIDATE_COUNT].max()))
    return RawBatch(globals_, frames.entities[rows, :entity_length], frames.candidates[rows, :candidate_length])


class LossTerms(NamedTuple):
    """每一行损失的三部分，都是 float32。"""

    policy: torch.Tensor  # (行,) 裁剪过的策略损失
    values: torch.Tensor  # (行, 8) 价值头各项的损失；战斗外的行第 8 项是 0
    entropy: torch.Tensor  # (行,) 有效候选动作上的熵
    log_ratio: torch.Tensor  # (行,) 所选动作现在的对数概率减采样时的


def loss_terms(
    scores: torch.Tensor,
    values: torch.Tensor,
    actions: torch.Tensor,
    log_probs: torch.Tensor,
    advantages: torch.Tensor,
    value_targets: torch.Tensor,
    in_combat: torch.Tensor,
    clip_range: float,
) -> LossTerms:
    """策略：概率比是现在的概率除以采样时的，裁在 1 ± clip_range。价值：楼层和 HP 比例用平方误差，四项一次性奖励
    对原始 logit 用二元交叉熵；HP 比例只在战斗内的行上学。熵只在有效的候选动作上算。"""
    log_p = torch.log_softmax(scores, dim=1)
    valid = torch.isfinite(scores)
    entropy = -(torch.softmax(scores, dim=1) * torch.where(valid, log_p, 0.0)).sum(dim=1)
    log_ratio = log_p.gather(1, actions[:, None]).squeeze(1) - log_probs
    ratio = log_ratio.exp()
    policy = -torch.minimum(ratio * advantages, ratio.clamp(1 - clip_range, 1 + clip_range) * advantages)
    floors = (values[:, :FLOOR_OUTPUTS] - value_targets[:, :FLOOR_OUTPUTS]).square()
    events = F.binary_cross_entropy_with_logits(
        values[:, FLOOR_OUTPUTS:COMPONENTS], value_targets[:, FLOOR_OUTPUTS:COMPONENTS], reduction="none"
    )
    hp = torch.where(in_combat, (values[:, HP_OUTPUT] - value_targets[:, HP_OUTPUT]).square(), 0.0)
    return LossTerms(policy, torch.cat((floors, events, hp[:, None]), dim=1), entropy, log_ratio)


@dataclass(frozen=True)
class BatchReport:
    """学完一批记下的量。键名进机器生成的记录，用英文。"""

    batch: int  # 这是学的第几批，从 0 起
    learning_rate: float
    clipped_before_first_step: float  # 第一步之前已在裁剪范围外的行占比，在第一步的那些行上量
    approximate_kl: float  # 学完之后的近似 KL，在第一步的那些行上量
    entropy_in_combat: float  # 两组各自的平均熵
    entropy_out_of_combat: float
    value_losses: tuple[float, ...]  # 价值头 8 项各自的平均损失；第 8 项只平均战斗内的行
    expanded_share: float  # 有展开的行占比
    gradient_norm_mean: float  # 裁剪前的梯度范数，没被 GradScaler 跳过的步上的平均和最大；都被跳过时是 NaN
    gradient_norm_max: float
    clipped_step_share: float  # 被裁的步占比
    loss_scale: float  # 学完时 GradScaler 的缩放系数
    skipped_steps: int  # 被 GradScaler 跳过的步数
    preference_scale: float  # 折算整局偏好长度用的量 r
    # 每隔 sparse_report_every 批多记的；其余批是 None。
    trunk_gradient_norms: dict[str, float] | None = None  # 第一步上策略、价值、熵三部分对主干的梯度范数
    weight_norms: dict[str, float] | None = None  # 学完之后加衰减的矩阵和各嵌入表各自的范数
    # 候选做法组另记的；对照组都是 None。
    preference_length: float | None = None  # 这一批学完时新算出的整局偏好长度 L = τ√d / r
    preference_flip_share: float | None = None  # 带偏好的战斗外行里，带偏好和不带偏好时分数最高的候选动作不同的占比
    # 首选、这一批里有打完的镜像对时才有：
    pair_weight: float | None = None  # 这一步用的整局回报那一项的权重 η
    pair_direction_norm: float | None = None  # Σ c ẑ 的长度
    pair_direction_ratio: float | None = None  # 它除以整局回报不相等的对数的平方根；一对都不相等时是 None
    pair_step_ratio: float | None = None  # 这一步挪的长度 ÷ 同一批 32 步 PPO 把战斗外那组权重挪的长度
    pair_step_cosine: float | None = None  # 这两个挪动方向的余弦


class _Tally:
    """一批里逐步攒的量，留在显卡上，学完再取。"""

    def __init__(self, device: torch.device) -> None:
        zero = torch.zeros((), device=device)
        self.entropy = [zero.clone(), zero.clone()]  # 战斗外、战斗内
        self.entropy_rows = [zero.clone(), zero.clone()]
        self.value_losses = torch.zeros(8, device=device)
        self.value_rows = torch.zeros(8, device=device)
        self.first_clipped = zero.clone()
        self.first_rows = 0
        self.spread = zero.clone()
        self.spread_count = zero.clone()
        self.flipped = zero.clone()  # 带偏好的战斗外行里，带不带偏好时分数最高的候选动作不同的行数
        self.carrying = zero.clone()  # 带偏好的战斗外行数


class _PairGradient:
    """信号检查里一个镜像对两局战斗外的行上攒的量，float64：Σ A ρ ∇log π、Σ ρ ∇log π，行数、Σ A、Σ A²。"""

    def __init__(self, width: int) -> None:
        self.advantage_weighted = torch.zeros(width, dtype=torch.float64)
        self.weighted = torch.zeros(width, dtype=torch.float64)
        self.moments = torch.zeros(3, dtype=torch.float64)


class Learner:
    """学习端的状态：原始权重（就是传进来的网络）、AdamW 和 GradScaler、float32 的滑动平均权重、打乱用的随机数、
    学过几批、折算整局偏好长度用的量；首选另有整局回报那一项此刻生效的权重和它缩放过没有。"""

    def __init__(
        self,
        network: PolicyNetwork,
        *,
        entity_limit: int,
        candidate_limit: int,
        shuffle_seed: int,
        settings: LearnerSettings = LearnerSettings(),
        fp16: bool = True,
        method: str = METHOD_CONTROL,
        candidate: CandidateSettings = CandidateSettings(),
    ) -> None:
        self.network = network
        self.settings = settings
        self.entity_limit = entity_limit
        self.candidate_limit = candidate_limit
        self.fp16 = fp16
        self.method = method
        self.candidate = candidate
        self.device = network.id_embedding.weight.device
        matrices = matrix_weights(network)
        chosen = {id(parameter) for _, parameter in matrices}
        others = [parameter for parameter in network.parameters() if id(parameter) not in chosen]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": [parameter for _, parameter in matrices], "weight_decay": settings.weight_decay},
                {"params": others, "weight_decay": 0.0},
            ],
            lr=settings.learning_rate,
            betas=settings.adam_betas,
            eps=settings.adam_epsilon,
            amsgrad=False,
        )
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=fp16)
        # 滑动平均权重从初始权重的拷贝起步，不做偏差修正。
        self.average = {name: parameter.detach().float().clone() for name, parameter in network.named_parameters()}
        self.generator = torch.Generator().manual_seed(shuffle_seed)
        self.batches = 0
        self.preference_scale: float | None = None
        # 整局回报那一项此刻生效的权重；接续试跑缩放之前，攒着各批"这一步挪的长度 ÷ 同批 PPO 挪的长度"。
        self.pair_weight = candidate.pair_weight
        self.pair_weight_scaled = False
        self._ratio_sum = 0.0
        self._ratio_batches = 0
        # 信号检查：还没收齐的镜像对，和收齐了的（镜像对，攒的量）。
        self._gathering: dict[int, _PairGradient] = {}
        self._gathered: list[tuple[FinishedPair, _PairGradient]] = []
        self._ratio_deviation = 0.0

    def shuffle_state(self) -> torch.Tensor:
        """打乱用的随机数状态。"""
        return self.generator.get_state()

    def set_shuffle_state(self, state: torch.Tensor) -> None:
        self.generator.set_state(state)

    def averaged_state(self) -> dict[str, torch.Tensor]:
        """滑动平均权重，能直接交给 load_state_dict（例如 SamplingForward.load_weights，静态表示的表随之重算）。"""
        return dict(self.average)

    def state(self) -> dict:
        """学习端这一刻进检查点的几项：原始权重、滑动平均权重、AdamW 的状态（各参数的一阶、二阶矩和步数）、
        GradScaler 的状态、打乱用的随机数状态、折算整局偏好长度用的量；首选另有整局回报那一项此刻生效的权重、它缩放过
        没有和缩放之前攒的读数（别的组别是 None）。只在两批之间取。"""
        return {
            "weights": {name: tensor.detach().cpu() for name, tensor in self.network.state_dict().items()},
            "averaged_weights": {name: tensor.cpu() for name, tensor in self.average.items()},
            "optimizer": self.optimizer.state_dict()["state"],
            "grad_scaler": self.scaler.state_dict(),
            "shuffle_state": self.generator.get_state(),
            "preference_scale": self.preference_scale,
            "pair_weight": None
            if self.pair_weight is None
            else {
                "value": self.pair_weight,
                "scaled": self.pair_weight_scaled,
                "ratio_sum": self._ratio_sum,
                "ratio_batches": self._ratio_batches,
            },
        }

    def load_state(self, state: dict, *, fork: bool = False) -> None:
        """放回 state() 取出的几项。学习率、权重衰减这些定数不在里面，用的是这个学习端自己的设置。

        fork 为真是分出另一次运行：整局回报那一项的权重照这次的设置从起始值起，不接检查点里的。"""
        self.network.load_state_dict(state["weights"])
        for name, tensor in state["averaged_weights"].items():
            self.average[name].copy_(tensor)
        self.optimizer.load_state_dict({**self.optimizer.state_dict(), "state": state["optimizer"]})
        # 写的时候没开 fp16 的检查点里没有缩放系数：这次开了就从默认值起。
        if state["grad_scaler"]:
            self.scaler.load_state_dict(state["grad_scaler"])
        self.generator.set_state(state["shuffle_state"])
        self.preference_scale = state["preference_scale"]
        saved = state.get("pair_weight")
        if saved is not None and not fork and self.pair_weight is not None:
            self.pair_weight = saved["value"]
            self.pair_weight_scaled = saved["scaled"]
            self._ratio_sum = saved["ratio_sum"]
            self._ratio_batches = saved["ratio_batches"]

    def _preference_table(self, preferences: PreferenceTable | None) -> torch.Tensor | None:
        """偏好表放到学习端的设备上：(1 + 项数, 宽度)，第 0 行是零。对照组的批不带偏好表，前向不加偏移。"""
        return None if preferences is None else preferences.tensor(self.network.width).to(self.device)

    def learn(
        self,
        segments: Sequence[Segment],
        simulation_steps: int,
        *,
        preferences: PreferenceTable | None = None,
        pairs: Sequence[FinishedPair] = (),
    ) -> BatchReport:
        """学一批：simulation_steps 是这一批交给学习端时的累计模拟步，只用来定学习率。preferences 是这一批的偏好表，
        各行带的整局偏好照它取，前向时加在战斗外那组权重上；pairs 是后打完那一局的最后一行落在这一批里的镜像对，首选
        在 32 步之后拿它们走整局回报那一步。"""
        settings = self.settings
        batch = prepare_batch(segments, self.entity_limit, self.candidate_limit, settings)
        rows = batch.actions.shape[0]
        if rows != settings.batch_decisions:
            raise ValueError(f"一批应有 {settings.batch_decisions} 个网络决策，交来的是 {rows} 个")
        batch = batch.to(self.device)
        table = self._preference_table(preferences)
        expanded = self.network.encoder.expanded(batch.frames)
        rate = learning_rate(simulation_steps, settings)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        schedule = update_schedule(expanded.cpu(), settings.passes, settings.steps_per_pass, self.generator)
        sparse = self.batches % settings.sparse_report_every == 0
        final_pass = (settings.passes - 1) * settings.steps_per_pass
        tally = _Tally(self.device)
        trunk_norms = None
        steps = []  # 每一步裁剪前的梯度范数，和这一步有没有被 GradScaler 跳过
        outside_before = self.network.score_weights[OUT_OF_COMBAT].detach().clone()
        for step, parts in enumerate(schedule):
            parts = tuple(part.to(self.device) for part in parts if len(part))
            measured = self.accumulate_gradients(
                batch, parts, tally, table=table, first_step=step == 0, final_pass=step >= final_pass, trunk=sparse and step == 0
            )
            if measured is not None:
                trunk_norms = measured
            self.scaler.unscale_(self.optimizer)
            norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), settings.gradient_clip)
            scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            # 梯度里有 inf 或 NaN 时 GradScaler 不走这一步、把缩放系数调小；原始权重没动，滑动平均权重也不动。
            skipped = self.scaler.get_scale() < scale
            if not skipped:
                self._update_average()
            steps.append((norm, skipped))
        # 折算量取这一批学完时新算出的值：整局回报那一步的偏好长度用它。
        self.preference_scale = float((tally.spread / tally.spread_count).sqrt())
        candidate = self._pair_step(pairs, rate, outside_before, simulation_steps)
        if tally.carrying:
            candidate["preference_flip_share"] = float(tally.flipped / tally.carrying)
        first_rows = tuple(part.to(self.device) for part in schedule[0] if len(part))
        kl = self._approximate_kl(batch, first_rows, table)

        taken = ~torch.tensor([skipped for _, skipped in steps])
        norms = torch.stack([norm for norm, _ in steps]).float().cpu()[taken]
        entropy = [float(total / count) for total, count in zip(tally.entropy, tally.entropy_rows)]
        report = BatchReport(
            batch=self.batches,
            learning_rate=rate,
            clipped_before_first_step=float(tally.first_clipped) / tally.first_rows,
            approximate_kl=kl,
            entropy_in_combat=entropy[1],
            entropy_out_of_combat=entropy[0],
            value_losses=tuple((tally.value_losses / tally.value_rows).tolist()),
            expanded_share=float(expanded.float().mean()),
            gradient_norm_mean=float(norms.mean()) if len(norms) else math.nan,
            gradient_norm_max=float(norms.max()) if len(norms) else math.nan,
            clipped_step_share=float((norms > settings.gradient_clip).sum()) / len(steps),
            loss_scale=float(self.scaler.get_scale()),
            skipped_steps=int((~taken).sum()),
            preference_scale=self.preference_scale,
            trunk_gradient_norms=trunk_norms,
            weight_norms=self._weight_norms() if sparse else None,
            **candidate,
        )
        self.batches += 1
        return report

    @torch.no_grad()
    def _pair_step(self, pairs: Sequence[FinishedPair], rate: float, outside_before: torch.Tensor, simulation_steps: int) -> dict:
        """整局回报那一步：w外 ← w外 + η · L · (学习率 / 学习率起点) · Σ c ẑ，只取符号、每一对分量固定、直接相加。
        L 用这一批学完时新算出的折算量，学习率是这一批用的那个（含预热）。直接加在原始权重上，不经 AdamW、不进梯度裁剪、
        不动 AdamW 的状态；滑动平均权重在下一次权重更新时把它带进去。一对都没有的批不走。返回这一批多记的量。"""
        fields: dict[str, float | None] = {}
        if self.method == METHOD_CONTROL:
            return fields
        length = preference_length(self.candidate.perturbation, self.network.width, self.preference_scale)
        fields["preference_length"] = length
        if self.method != METHOD_PREFERRED:
            return fields
        fields["pair_weight"] = self.pair_weight  # 这一批用的 η：接续试跑缩放之后从下一批起换
        ratio = None
        if pairs:
            outside = self.network.score_weights[OUT_OF_COMBAT]
            ppo = outside.detach() - outside_before
            directions = torch.tensor([pair.direction for pair in pairs], dtype=torch.float32, device=self.device)
            outcomes = torch.tensor([float(pair.outcome) for pair in pairs], device=self.device)
            total = outcomes @ directions
            step = self.pair_weight * length * (rate / self.settings.learning_rate) * total
            outside.add_(step)
            unequal = sum(pair.outcome != 0 for pair in pairs)
            step_norm, ppo_norm = float(step.norm()), float(ppo.norm())
            ratio = step_norm / ppo_norm if ppo_norm else None
            fields.update(
                pair_direction_norm=float(total.norm()),
                pair_direction_ratio=float(total.norm()) / math.sqrt(unequal) if unequal else None,
                pair_step_ratio=ratio,
                pair_step_cosine=float(torch.dot(step, ppo)) / (step_norm * ppo_norm) if step_norm and ppo_norm else None,
            )
        self._rescale_pair_weight(ratio, simulation_steps)
        return fields

    def _rescale_pair_weight(self, ratio: float | None, simulation_steps: int) -> None:
        """接续试跑：累计模拟步到 pair_weight_rescale_at 之前，攒各批的比值；到了之后的第一批，按这些比值的平均把 η
        缩放到目标比值，只缩放一次，之后不动。"""
        target = self.candidate.pair_weight_target_ratio
        if target is None or self.pair_weight_scaled:
            return
        if simulation_steps < self.candidate.pair_weight_rescale_at:
            if ratio is not None:
                self._ratio_sum += ratio
                self._ratio_batches += 1
        elif self._ratio_batches:
            self.pair_weight *= target / (self._ratio_sum / self._ratio_batches)
            self.pair_weight_scaled = True

    def accumulate_gradients(
        self,
        batch: PreparedBatch,
        parts: Sequence[torch.Tensor],
        tally: _Tally | None = None,
        *,
        table: torch.Tensor | None = None,
        first_step: bool = False,
        final_pass: bool = False,
        trunk: bool = False,
    ) -> dict[str, float] | None:
        """一次权重更新的前向和反向：parts 是这一步的各份行，各做一次前向；损失按这一步的总行数平均，梯度相加，
        留在参数的 grad 上（乘着 GradScaler 的缩放系数）。table 是放到设备上的偏好表：每一行带采样时的整局偏好重算。
        trunk 为真时另算三部分对主干的梯度范数并返回。"""
        settings = self.settings
        total = sum(len(part) for part in parts)
        self.optimizer.zero_grad(set_to_none=True)
        trunk_parameters = [parameter for module in (*self.network.blocks, self.network.final_norm) for parameter in module.parameters()]
        trunk_grads: dict[str, list[torch.Tensor]] = {}
        for rows in parts:
            offsets = None if table is None else table[batch.preferences[rows]]
            outputs = learner_forward(self.network, take_rows(batch.frames, rows), offsets, fp16=self.fp16)
            in_combat = batch.in_combat[rows]
            terms = loss_terms(
                outputs.scores,
                outputs.values,
                batch.actions[rows],
                batch.log_probs[rows],
                batch.advantages[rows],
                batch.value_targets[rows],
                in_combat,
                settings.clip_range,
            )
            entropy_coefficient = torch.where(in_combat, settings.entropy_in_combat, settings.entropy_out_of_combat)
            pieces = {
                "policy": terms.policy.sum() / total,
                "value": settings.value_coefficient * terms.values.sum() / total,
                "entropy": -(entropy_coefficient * terms.entropy).sum() / total,
            }
            if trunk:
                for name, piece in pieces.items():
                    grads = torch.autograd.grad(self.scaler.scale(piece), trunk_parameters, retain_graph=True)
                    trunk_grads[name] = [a + b for a, b in zip(trunk_grads[name], grads)] if name in trunk_grads else list(grads)
            self.scaler.scale(sum(pieces.values())).backward()
            if tally is not None:
                self._tally(tally, outputs.scores, outputs.score_inputs, offsets, terms, in_combat, first_step=first_step, final_pass=final_pass)
        if not trunk:
            return None
        scale = self.scaler.get_scale()
        return {name: float(torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))) / scale for name, grads in trunk_grads.items()}

    @torch.no_grad()
    def _tally(
        self,
        tally: _Tally,
        scores: torch.Tensor,
        score_inputs: torch.Tensor,
        offsets: torch.Tensor | None,
        terms: LossTerms,
        in_combat: torch.Tensor,
        *,
        first_step: bool,
        final_pass: bool,
    ) -> None:
        for group, mask in enumerate((~in_combat, in_combat)):
            tally.entropy[group] += terms.entropy[mask].sum()
            tally.entropy_rows[group] += mask.sum()
        tally.value_losses += terms.values.sum(dim=0)
        tally.value_rows[:COMPONENTS] += len(in_combat)
        tally.value_rows[HP_OUTPUT] += in_combat.sum()
        if first_step:
            tally.first_clipped += (terms.log_ratio.exp() - 1).abs().gt(self.settings.clip_range).sum()
            tally.first_rows += len(in_combat)
        if final_pass:
            # 重用第 2 遍的前向里顺带累计：战斗外的行上，各有效候选动作的打分头输入减本帧有效候选动作的平均。
            inputs = score_inputs.float()
            valid = (torch.isfinite(scores) & ~in_combat[:, None]).float()
            count = valid.sum(dim=1, keepdim=True)
            mean = (inputs * valid[..., None]).sum(dim=1, keepdim=True) / count.clamp(min=1)[..., None]
            tally.spread += ((inputs - mean).square().sum(dim=-1) * valid).sum()
            tally.spread_count += valid.sum()
            if offsets is not None:
                # 同一次前向顺带：带偏好的战斗外行上，分数减去偏好那一项就是不带偏好时的分数。
                carrying = ~in_combat & offsets.ne(0).any(dim=1)
                shift = torch.einsum("bcd,bd->bc", inputs[carrying], offsets[carrying])
                plain = scores[carrying] - shift
                tally.flipped += (scores[carrying].argmax(dim=1) != plain.argmax(dim=1)).sum()
                tally.carrying += carrying.sum()

    @torch.no_grad()
    def _approximate_kl(self, batch: PreparedBatch, parts: Sequence[torch.Tensor], table: torch.Tensor | None) -> float:
        """学完之后在第一步那些行上的近似 KL：(r − 1) − log r 的平均，r 是现在的概率（带采样时的整局偏好）除以采样时的。
        首选的整局回报那一步已经走了：它也算在"学完之后"里。"""
        log_ratios = []
        for rows in parts:
            offsets = None if table is None else table[batch.preferences[rows]]
            outputs = learner_forward(self.network, take_rows(batch.frames, rows), offsets, fp16=self.fp16)
            log_p = torch.log_softmax(outputs.scores, dim=1).gather(1, batch.actions[rows, None]).squeeze(1)
            log_ratios.append(log_p - batch.log_probs[rows])
        log_ratio = torch.cat(log_ratios)
        return float((log_ratio.exp() - 1 - log_ratio).mean())

    @torch.no_grad()
    def _update_average(self) -> None:
        weight = 1 - self.settings.average_decay
        for name, parameter in self.network.named_parameters():
            self.average[name].lerp_(parameter.detach().float(), weight)

    @torch.no_grad()
    def _weight_norms(self) -> dict[str, float]:
        norms = {name: float(parameter.norm()) for name, parameter in matrix_weights(self.network)}
        for name, module in self.network.named_modules():
            if isinstance(module, nn.Embedding):
                norms[f"{name}.weight"] = float(module.weight.norm())
        return norms

    # ---- 冻结权重的试跑 ----

    @torch.no_grad()
    def observe(
        self,
        segments: Sequence[Segment],
        *,
        preferences: PreferenceTable | None = None,
        pairs: Sequence[FinishedPair] = (),
    ) -> dict:
        """冻结权重的试跑（预查、信号检查）交来的一批：不走权重更新，原始权重、优化器、滑动平均权重和折算量都不动；
        批可以不满。信号检查另在两局战斗外、带着镜像对偏好的行上，用采样时的同一份权重带同一个偏好重算，按镜像对攒下
        损失里策略那一部分（不含熵）对战斗外那组权重的梯度的两块，见 signal_check_result；pairs 里的镜像对就此收齐。
        返回这一批记的量。"""
        decisions = [decision for segment in segments for decision in segment.decisions]
        report: dict[str, object] = {"batch": self.batches, "rows": len(decisions)}
        self.batches += 1
        if self.candidate.probe != PROBE_SIGNAL_CHECK:
            return report
        settings = self.settings
        frames = decision_frames(segments, self.entity_limit, self.candidate_limit)
        # 优势照训练时的两条链算，先不标准化：全部镜像对收齐之后才统一标准化一次。
        targets = compute_targets(
            segments, frames, lambda_in_combat=settings.lambda_in_combat, lambda_out_of_combat=settings.lambda_out_of_combat
        )
        ids = torch.tensor([decision.preference for decision in decisions])
        owners = torch.tensor([-1, *(-1 if key is None else key for key in (preferences.pairs if preferences else ()))])[ids]
        chosen = torch.nonzero(~targets.in_combat & (owners >= 0)).flatten()
        table = self._preference_table(preferences)
        actions = torch.tensor([decision.action for decision in decisions])
        log_probs = torch.tensor([decision.log_prob for decision in decisions], dtype=torch.float32)
        width = self.network.width
        # 这一批没有带偏好的战斗外行（例如最后没攒满的一批只剩战斗行）时不重算，下面照样登记收齐的对。
        parts = chosen.split(settings.batch_decisions // (settings.passes * settings.steps_per_pass)) if chosen.numel() else ()
        for part in parts:
            outputs = learner_forward(self.network, take_rows(frames, part).to(self.device), table[ids[part].to(self.device)], fp16=self.fp16)
            log_p = torch.log_softmax(outputs.scores, dim=1).double()
            action = actions[part].to(self.device)
            ratio = (log_p.gather(1, action[:, None]).squeeze(1) - log_probs[part].to(self.device)).exp()
            self._ratio_deviation = max(self._ratio_deviation, float((ratio - 1).abs().max()))
            # ∇ log π(a) 对战斗外那组权重 = φ_a − Σ_b π(b) φ_b；无效的候选动作概率是 0。
            phi = outputs.score_inputs.double()
            grad = phi[torch.arange(len(part), device=self.device), action] - (log_p.exp()[..., None] * phi).sum(dim=1)
            weighted = ratio[:, None] * grad
            advantage = targets.advantages[part].double().to(self.device)
            keys, inverse = torch.unique(owners[part], return_inverse=True)
            inverse = inverse.to(self.device)
            sums = [torch.zeros(len(keys), size, dtype=torch.float64, device=self.device) for size in (width, width, 3)]
            sums[0].index_add_(0, inverse, advantage[:, None] * weighted)
            sums[1].index_add_(0, inverse, weighted)
            sums[2].index_add_(0, inverse, torch.stack((torch.ones_like(advantage), advantage, advantage.square()), dim=1))
            for index, key in enumerate(keys.tolist()):
                gathered = self._gathering.setdefault(key, _PairGradient(width))
                gathered.advantage_weighted += sums[0][index].cpu()
                gathered.weighted += sums[1][index].cpu()
                gathered.moments += sums[2][index].cpu()
        for pair in pairs:
            self._gathered.append((pair, self._gathering.pop(pair.key, None) or _PairGradient(width)))
        report.update(pairs=len(pairs), ratio_deviation_max=self._ratio_deviation if chosen.numel() else None)
        return report

    def signal_check_result(self) -> dict[str, object]:
        """信号检查按对存下的，按镜像对的编号排：训练种子的计数、扰动幅度、方向 ẑ、符号 c、两局的整局回报；这一对两局
        战斗外的行上，Σ A ρ ∇log π、Σ ρ ∇log π（∇ 对战斗外那组权重，A 是没标准化的战斗外优势，ρ 是重算的概率比），
        行数、Σ A、Σ A²；以及损失里策略那一部分（不含熵）对战斗外那组权重的梯度：优势在全部这些镜像对的行上统一标准化一次，
        μ、σ 是合起来的均值和总体标准差，每一对的梯度是 −(Σ A ρ ∇log π − μ Σ ρ ∇log π) / (σ + 1e-8)。另记折算量 r 和
        重算的概率比离 1 最远差多少（同一份权重，应当只差在前向的舍入上）。"""
        finished = sorted(self._gathered, key=lambda item: item[0].key)
        width = self.network.width
        pairs = [pair for pair, _ in finished]
        advantage_weighted = torch.stack([gathered.advantage_weighted for _, gathered in finished]) if finished else torch.zeros(0, width, dtype=torch.float64)
        weighted = torch.stack([gathered.weighted for _, gathered in finished]) if finished else torch.zeros(0, width, dtype=torch.float64)
        moments = torch.stack([gathered.moments for _, gathered in finished]) if finished else torch.zeros(0, 3, dtype=torch.float64)
        rows, total, squares = moments.sum(dim=0).tolist()
        mean = total / rows if rows else 0.0
        deviation = math.sqrt(max(squares / rows - mean * mean, 0.0)) if rows else 0.0
        return {
            "keys": torch.tensor([pair.key for pair in pairs], dtype=torch.long),
            "seed_indexes": torch.tensor([pair.seed_index for pair in pairs], dtype=torch.long),
            "perturbations": torch.tensor([pair.perturbation for pair in pairs], dtype=torch.float64),
            "directions": torch.tensor([pair.direction for pair in pairs], dtype=torch.float32).reshape(-1, width),
            "outcomes": torch.tensor([pair.outcome for pair in pairs], dtype=torch.long),
            "returns": torch.tensor([pair.returns for pair in pairs], dtype=torch.float64).reshape(-1, 2),
            "advantage_weighted_sums": advantage_weighted,
            "weighted_sums": weighted,
            "advantage_moments": moments,
            "advantage_mean": mean,
            "advantage_std": deviation,
            "gradients": -(advantage_weighted - mean * weighted) / (deviation + 1e-8),
            "preference_scale": self.preference_scale,
            "ratio_deviation_max": self._ratio_deviation,
        }
