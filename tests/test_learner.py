"""学习端的更新循环：排程、一次权重更新的组成和顺序、学习率、权重衰减、滑动平均权重、折算量和每批的诊断量。

手造的帧和片段跑在 CPU 的 float32 上；最后一项要显卡，走 fp16 和 GradScaler。
"""

import dataclasses
import math

import pytest
import torch
from torch import nn

import neowmind.learner as learner_module
from neowmind import network_inputs as inputs
from neowmind.advantages import Decision, NextDecision, RunEnd, Segment, decision_frames
from neowmind.host_protocol import EndReason
from neowmind.learner import (
    Learner,
    LearnerSettings,
    learning_rate,
    loss_terms,
    prepare_batch,
    take_rows,
    update_schedule,
)
from neowmind.network_inputs import FrameEncoder, raw_batch
from neowmind.policy_network import PolicyNetwork, SamplingForward, learner_forward
from test_policy_network import ALPHA, BETA, CANDIDATE_LIMIT, ENTITY_LIMIT, HERO, STATIC, Frame, combat_frame, map_frame, network

ROWS = 64
SHUFFLE_SEED = 11


def with_player_hp(frame: Frame, player: int) -> bytes:
    frame.entities[player][5:7] = [60, 80]
    return frame.payload()


def route() -> bytes:
    frame, at = map_frame(route=True)
    return with_player_hp(frame, at["player"])


def rest() -> bytes:
    frame, at = map_frame(route=False)
    return with_player_hp(frame, at["player"])


def deck_pick() -> bytes:
    frame = Frame(occasion=4, in_combat=False)
    player = frame.entity(inputs.PLAYER, HERO)
    chosen = frame.card(inputs.PILE_RECORD, ALPHA, zone=5, cost=2, count=2)
    other = frame.card(inputs.PILE_RECORD, BETA, zone=5, cost=1, count=4)
    frame.candidate(5, chosen)
    frame.candidate(5, other)
    return with_player_hp(frame, player)


def fight() -> bytes:
    return combat_frame()[0].payload()


# 一局里反复出现的几种帧：（帧，候选动作个数）。选路线和从牌组里挑牌的帧有展开。
PATTERN = ((route(), 2), (fight(), 3), (fight(), 3), (rest(), 2), (deck_pick(), 2), (fight(), 3), (fight(), 3), (rest(), 2))


def make_segments(rows: int = ROWS, seed: int = 0) -> tuple[Segment, Segment]:
    """两个宿主各一段：前一段末尾这一局死了，后一段在批的边界上接下一帧。"""
    generator = torch.Generator().manual_seed(seed)
    decisions = []
    for index in range(rows):
        payload, choices = PATTERN[index % len(PATTERN)]
        facts = ((1, 0, index),) if index % len(PATTERN) == 0 else ()
        values = tuple(torch.randn(8, generator=generator).tolist())
        decisions.append(Decision(payload, action=index % choices, log_prob=math.log(1 / choices), values=values, facts=facts))
    half = rows // 2
    decisions[half - 1] = dataclasses.replace(decisions[half - 1], end=RunEnd(EndReason.DEATH, 0, 80))
    following = NextDecision(fight(), tuple(torch.randn(8, generator=generator).tolist()))
    return Segment(tuple(decisions[:half])), Segment(tuple(decisions[half:]), next_decision=following)


def learner_for(rows: int = ROWS, *, shuffle_seed: int = SHUFFLE_SEED, **settings) -> Learner:
    return Learner(
        network(),
        entity_limit=ENTITY_LIMIT,
        candidate_limit=CANDIDATE_LIMIT,
        shuffle_seed=shuffle_seed,
        settings=LearnerSettings(batch_decisions=rows, **settings),
        fp16=False,
    )


def schedule_of(learner: Learner, segments, state: torch.Tensor):
    """用学之前取出的随机数状态重排一遍，得到 learn 实际用的排程。"""
    learner.set_shuffle_state(state)
    batch = prepare_batch(segments, ENTITY_LIMIT, CANDIDATE_LIMIT, learner.settings)
    expanded = learner.network.encoder.expanded(batch.frames)
    return update_schedule(expanded, learner.settings.passes, learner.settings.steps_per_pass, learner.generator)


def with_log_probs(segments, change) -> tuple[Segment, ...]:
    """按行号改采样时的对数概率：change(行号, 原值) 给新值。"""
    rows = iter(range(sum(len(segment.decisions) for segment in segments)))
    return tuple(
        dataclasses.replace(
            segment, decisions=tuple(dataclasses.replace(decision, log_prob=change(next(rows), decision.log_prob)) for decision in segment.decisions)
        )
        for segment in segments
    )


def gpu_learner(**settings) -> Learner:
    torch.manual_seed(0)
    return Learner(
        PolicyNetwork("128x4", STATIC).cuda(),
        entity_limit=ENTITY_LIMIT,
        candidate_limit=CANDIDATE_LIMIT,
        shuffle_seed=SHUFFLE_SEED,
        settings=LearnerSettings(batch_decisions=ROWS, **settings),
        fp16=True,
    )


def grad_norm(parameters) -> float:
    return float(torch.linalg.vector_norm(torch.stack([parameter.grad.norm() for parameter in parameters])))


# ---------------------------------------------------------------------------
# 排程
# ---------------------------------------------------------------------------


def test_schedule_takes_both_groups_in_proportion_and_every_row_once_per_pass():
    rows = 300
    expanded = torch.zeros(rows, dtype=torch.bool)
    expanded[torch.randperm(rows, generator=torch.Generator().manual_seed(0))[:37]] = True
    generator = torch.Generator().manual_seed(1)
    state = generator.get_state()
    schedule = update_schedule(expanded, 2, 16, generator)
    assert len(schedule) == 32
    for first in (0, 16):
        steps = schedule[first : first + 16]
        used = torch.cat([torch.cat(step) for step in steps])
        assert sorted(used.tolist()) == list(range(rows))
        for long, short in steps:
            assert expanded[long].all() and not expanded[short].any()
            assert len(long) in (2, 3) and len(short) in (16, 17)  # 37 和 263 行各切 16 份，最多差 1 行
    # 每遍重新打乱。
    assert torch.cat([short for _, short in schedule[:16]]).tolist() != torch.cat([short for _, short in schedule[16:]]).tolist()
    # 随机数状态放回去，排出来的一样。
    generator.set_state(state)
    again = update_schedule(expanded, 2, 16, generator)
    assert all(torch.equal(a, b) for step, other in zip(schedule, again) for a, b in zip(step, other))


@pytest.mark.parametrize("expanded_rows", [1, 1_601, 2_048])
def test_every_weight_update_of_a_full_batch_has_exactly_2048_rows(expanded_rows):
    rows = 32_768
    expanded = torch.zeros(rows, dtype=torch.bool)
    expanded[:expanded_rows] = True
    schedule = update_schedule(expanded, 2, 16, torch.Generator().manual_seed(3))
    assert [sum(len(part) for part in step) for step in schedule] == [2_048] * 32
    for first in (0, 16):
        steps = schedule[first : first + 16]
        assert sorted(torch.cat([torch.cat(step) for step in steps]).tolist()) == list(range(rows))
        for group in (0, 1):
            sizes = [len(step[group]) for step in steps]
            assert max(sizes) - min(sizes) <= 1


def test_too_few_expanded_rows_leave_some_steps_with_only_the_other_part():
    expanded = torch.zeros(100, dtype=torch.bool)
    expanded[:5] = True
    schedule = update_schedule(expanded, 2, 16, torch.Generator().manual_seed(2))
    assert sum(len(long) == 0 for long, _ in schedule[:16]) == 11
    assert all(len(short) in (5, 6) for _, short in schedule)


def test_route_and_deck_picking_frames_form_the_expanded_group():
    frames = raw_batch([route(), fight(), rest(), deck_pick()], ENTITY_LIMIT, CANDIDATE_LIMIT)
    encoder = FrameEncoder()
    assert encoder.expanded(frames).tolist() == [True, False, False, True]
    # 和槽位安排里"被指到才逐条过注意力"是同一回事。
    plan = encoder.plan(frames)
    kind = frames.entities[..., 0].long()
    assert torch.equal(encoder.expanded(frames), ((plan.record_slot >= 0) & encoder.expands_when_pointed[kind]).any(dim=1))


def test_restoring_the_shuffle_state_repeats_the_same_updates():
    segments = make_segments()
    first, second, other = learner_for(), learner_for(shuffle_seed=99), learner_for(shuffle_seed=99)
    second.set_shuffle_state(first.shuffle_state())
    for learner in (first, second, other):
        learner.learn(segments, simulation_steps=3_000_000)
    pairs = list(zip(first.network.parameters(), second.network.parameters(), other.network.parameters()))
    assert all(torch.equal(a, b) for a, b, _ in pairs)
    assert not all(torch.equal(a, c) for a, _, c in pairs)


# ---------------------------------------------------------------------------
# 一次权重更新
# ---------------------------------------------------------------------------


def test_loss_clips_the_ratio_takes_entropy_over_valid_candidates_and_learns_hp_only_in_combat():
    scores = torch.tensor([[0.0, math.log(3), -math.inf]] * 2, requires_grad=True)
    values = torch.tensor([[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9]] * 2)
    targets = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5]] * 2)
    terms = loss_terms(
        scores,
        values,
        actions=torch.tensor([1, 1]),
        log_probs=torch.log(torch.tensor([0.5, 0.5])),
        advantages=torch.tensor([1.0, -1.0]),
        value_targets=targets,
        in_combat=torch.tensor([True, False]),
        clip_range=0.2,
    )
    # 现在的概率 0.75，采样时 0.5：概率比 1.5。优势为正时裁到 1.2，为负时取不裁的 1.5。
    assert terms.policy.tolist() == pytest.approx([-1.2, 1.5])
    assert terms.entropy.tolist() == pytest.approx([-(0.25 * math.log(0.25) + 0.75 * math.log(0.75))] * 2)
    log2 = math.log(2)
    assert terms.values[0].tolist() == pytest.approx([0.25, 0.0, 0.0, log2, log2, log2, log2, 0.16])
    assert terms.values[1, 7].item() == 0.0  # 战斗外的行不学 HP 比例
    (terms.policy + terms.values.sum(dim=1) - terms.entropy).sum().backward()
    assert torch.isfinite(scores.grad).all() and (scores.grad[:, 2] == 0).all()


def test_one_weight_update_weights_every_row_of_both_parts_equally():
    learner = learner_for()
    settings = learner.settings
    batch = prepare_batch(make_segments(), ENTITY_LIMIT, CANDIDATE_LIMIT, settings)
    expanded = learner.network.encoder.expanded(batch.frames)
    long, short = torch.nonzero(expanded).flatten()[:3], torch.nonzero(~expanded).flatten()[:9]
    learner.accumulate_gradients(batch, (long, short))
    parts = {name: parameter.grad.clone() for name, parameter in learner.network.named_parameters()}

    # 同样 12 行放进一次前向、每行等权平均，梯度应当一样。
    learner.network.zero_grad()
    rows = torch.cat((long, short))
    outputs = learner_forward(learner.network, take_rows(batch.frames, rows), fp16=False)
    in_combat = batch.in_combat[rows]
    terms = loss_terms(
        outputs.scores, outputs.values, batch.actions[rows], batch.log_probs[rows], batch.advantages[rows], batch.value_targets[rows], in_combat, 0.2
    )
    entropy_coefficient = torch.where(in_combat, 0.01, 0.03)
    (terms.policy + 0.5 * terms.values.sum(dim=1) - entropy_coefficient * terms.entropy).mean().backward()
    for name, parameter in learner.network.named_parameters():
        assert torch.allclose(parts[name], parameter.grad, rtol=1e-4, atol=1e-7), name


def test_a_batch_is_32_steps_each_clipped_then_stepped_then_averaged():
    learner = learner_for(gradient_clip=1e-3)
    parameters = dict(learner.network.named_parameters())
    initial = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    after_steps = []
    learner.optimizer.register_step_post_hook(
        lambda optimizer, args, kwargs: after_steps.append({name: parameter.detach().clone() for name, parameter in parameters.items()})
    )
    report = learner.learn(make_segments(), simulation_steps=3_000_000)

    assert len(after_steps) == 32
    assert all(learner.optimizer.state[parameter]["step"] == 32 for parameter in parameters.values())
    # 每步走完之后混一次：衰减 0.9997，从初始权重起步。
    expected = initial
    for snapshot in after_steps:
        expected = {name: 0.9997 * expected[name] + 0.0003 * snapshot[name] for name in expected}
    for name, average in learner.averaged_state().items():
        assert average.dtype == torch.float32
        assert torch.allclose(average, expected[name], atol=1e-6), name
    # 裁剪对两份相加后的梯度、按全局范数做：最后一步留下的梯度范数正好是裁剪线。
    assert grad_norm(parameters.values()) == pytest.approx(1e-3, rel=1e-4)
    assert report.clipped_step_share == 1.0 and report.gradient_norm_max > 1e-3
    # 学习率按交来时的累计模拟步定，一批之内不变。
    assert report.learning_rate == learning_rate(3_000_000)
    assert all(group["lr"] == learning_rate(3_000_000) for group in learner.optimizer.param_groups)


def test_batch_must_have_the_set_number_of_decisions():
    with pytest.raises(ValueError):
        learner_for(ROWS + 1).learn(make_segments(), simulation_steps=3_000_000)


# ---------------------------------------------------------------------------
# 学习率、优化器、滑动平均权重
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "steps, expected",
    [(2_000_000, 3.0e-4), (50_000_000, 2.7e-4), (430_000_000, 1.7e-4), (500_000_000, 1.6e-4), (1_000_000_000, 1.2e-4), (2_000_000_000, 9.0e-5), (3_000_000_000, 7.5e-5)],
)
def test_learning_rate_follows_the_published_table(steps, expected):
    assert learning_rate(steps) == pytest.approx(expected, rel=0.025)


def test_learning_rate_warms_up_linearly_and_averages_about_2_2e_4_over_430_million_steps():
    assert learning_rate(0) == 0.0
    assert learning_rate(1_000_000) == pytest.approx(learning_rate(2_000_000) / 2, rel=0.01)
    points = 10_000
    mean = sum(learning_rate(430_000_000 * (index + 0.5) / points) for index in range(points)) / points
    assert mean == pytest.approx(2.2e-4, rel=0.03)


def test_weight_decay_covers_exactly_the_matrix_weights():
    learner = learner_for()
    net = learner.network
    owner = {}
    for module in net.modules():
        for attribute, parameter in module.named_parameters(recurse=False):
            owner[id(parameter)] = (type(module), attribute)
    decayed, plain = learner.optimizer.param_groups
    assert decayed["weight_decay"] == 0.01 and plain["weight_decay"] == 0.0
    assert decayed["betas"] == (0.9, 0.999) and decayed["eps"] == 1e-8 and not decayed["amsgrad"]
    for parameter in decayed["params"]:
        assert owner[id(parameter)] in ((nn.Linear, "weight"), (PolicyNetwork, "score_weights"))
    for parameter in plain["params"]:
        kind, attribute = owner[id(parameter)]
        assert kind in (nn.Embedding, nn.LayerNorm) or (kind, attribute) == (nn.Linear, "bias")
    linear_weights = sum(isinstance(module, nn.Linear) for module in net.modules())
    assert len(decayed["params"]) == linear_weights + 1
    assert len(decayed["params"]) + len(plain["params"]) == len(list(net.parameters()))


def test_averaged_weights_rebuild_the_static_table():
    learner = learner_for()
    learner.learn(make_segments(), simulation_steps=3_000_000)
    # 评测的前向（总走保底档）：评测前用滑动平均权重重算静态表示的表。
    sampler = SamplingForward(learner.network, entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, common_length=None, fp16=False)
    raw_table = sampler.table.clone()
    sampler.load_weights(learner.averaged_state())
    reference = PolicyNetwork("128x4", STATIC)
    reference.load_state_dict(learner.averaged_state())
    with torch.no_grad():
        expected = reference.static_table()
    assert torch.allclose(sampler.table, expected, atol=1e-6)
    assert not torch.allclose(sampler.table, raw_table)


# ---------------------------------------------------------------------------
# 折算量和诊断量
# ---------------------------------------------------------------------------


def test_preference_scale_comes_from_the_second_pass_forwards_without_extra_ones(monkeypatch):
    learner = learner_for()
    segments = make_segments()
    calls = []
    real = learner_module.learner_forward

    def recording(network, batch, *args, **kwargs):
        outputs = real(network, batch, *args, **kwargs)
        calls.append((batch.globals[:, inputs.GLOBAL_IN_COMBAT] != 0, outputs.scores.detach(), outputs.score_inputs.detach()))
        return outputs

    monkeypatch.setattr(learner_module, "learner_forward", recording)
    state = learner.shuffle_state()
    report = learner.learn(segments, simulation_steps=3_000_000)
    schedule = schedule_of(learner, segments, state)
    forwards = [sum(1 for part in step if len(part)) for step in schedule]
    # 32 步各份一次前向，另加学完之后在第一步那些行上量近似 KL 的前向；折算量不另做前向。
    assert len(calls) == sum(forwards) + forwards[0]
    total, count = 0.0, 0
    for in_combat, scores, score_inputs in calls[sum(forwards[:16]) : sum(forwards)]:
        for row in torch.nonzero(~in_combat).flatten():
            valid = torch.isfinite(scores[row])
            phi = score_inputs[row][valid].float()
            total += float((phi - phi.mean(dim=0)).square().sum())
            count += int(valid.sum())
    assert report.preference_scale == pytest.approx(math.sqrt(total / count), rel=1e-5)
    assert learner.preference_scale == report.preference_scale


def test_report_has_every_per_batch_quantity_and_the_hundredth_batch_extras():
    learner = learner_for()
    segments = make_segments()
    # 采样时的概率照现在的权重给，每三行里有一行改成现在的两倍：这些行在第一步之前就在裁剪范围外。
    frames = decision_frames(segments, ENTITY_LIMIT, CANDIDATE_LIMIT)
    actions = torch.tensor([decision.action for segment in segments for decision in segment.decisions])
    with torch.no_grad():
        scores = learner_forward(learner.network, frames, fp16=False).scores
    log_probs = torch.log_softmax(scores, dim=1).gather(1, actions[:, None]).squeeze(1)
    log_probs = torch.where(torch.arange(ROWS) % 3 == 0, log_probs + math.log(2), log_probs)
    rows = iter(log_probs.tolist())
    segments = tuple(
        dataclasses.replace(segment, decisions=tuple(dataclasses.replace(decision, log_prob=next(rows)) for decision in segment.decisions))
        for segment in segments
    )

    state = learner.shuffle_state()
    report = learner.learn(segments, simulation_steps=3_000_000)
    first_rows = torch.cat(schedule_of(learner, segments, state)[0])
    assert report.batch == 0
    assert report.clipped_before_first_step == pytest.approx(float((first_rows % 3 == 0).float().mean()))
    assert report.approximate_kl > 0 and math.isfinite(report.approximate_kl)
    assert 0 < report.entropy_in_combat <= math.log(3) and 0 < report.entropy_out_of_combat <= math.log(2)
    assert len(report.value_losses) == 8 and all(math.isfinite(loss) and loss >= 0 for loss in report.value_losses)
    assert report.expanded_share == 0.25
    assert 0 < report.gradient_norm_mean <= report.gradient_norm_max
    assert 0 <= report.clipped_step_share <= 1
    assert report.loss_scale == 1.0 and report.skipped_steps == 0
    assert report.preference_scale > 0
    assert set(report.trunk_gradient_norms) == {"policy", "value", "entropy"}
    assert all(0 < norm < math.inf for norm in report.trunk_gradient_norms.values())
    net = learner.network
    linear = {f"{name}.weight" for name, module in net.named_modules() if isinstance(module, nn.Linear)}
    embeddings = {f"{name}.weight" for name, module in net.named_modules() if isinstance(module, nn.Embedding)}
    expected_names = linear | {"score_weights"} | embeddings
    assert set(report.weight_norms) == expected_names

    later = learner.learn(segments, simulation_steps=3_100_000)
    assert later.batch == 1 and later.trunk_gradient_norms is None and later.weight_norms is None


# ---------------------------------------------------------------------------
# 显卡上的 fp16 更新
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="要显卡")
def test_fp16_update_on_gpu_unscales_before_clipping():
    reports = {}
    learners = {}
    for fp16 in (True, False):
        torch.manual_seed(0)
        net = PolicyNetwork("128x4", STATIC).cuda()
        learners[fp16] = Learner(
            net,
            entity_limit=ENTITY_LIMIT,
            candidate_limit=CANDIDATE_LIMIT,
            shuffle_seed=SHUFFLE_SEED,
            settings=LearnerSettings(batch_decisions=ROWS, gradient_clip=1e-3),
            fp16=fp16,
        )
        reports[fp16] = learners[fp16].learn(make_segments(), simulation_steps=3_000_000)
    report, learner = reports[True], learners[True]
    assert report.skipped_steps < 32 and report.loss_scale > 1
    assert all(math.isfinite(value) for value in (report.approximate_kl, report.gradient_norm_mean, report.preference_scale, *report.value_losses))
    # 裁剪看的是除回缩放系数之后的梯度：范数和 float32 的同一批相当，不是放大了几万倍的。
    assert report.gradient_norm_mean == pytest.approx(reports[False].gradient_norm_mean, rel=0.2)
    assert all(torch.isfinite(parameter).all() for parameter in learner.network.parameters())
    assert all(average.dtype == torch.float32 and average.is_cuda for average in learner.averaged_state().values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="要显卡")
def test_steps_skipped_by_the_grad_scaler_leave_the_averaged_weights_alone():
    # 两行的采样时概率记成 0：概率比是无穷大，这两行所在的步梯度不是有限数，GradScaler 跳过这些步。
    # 衰减取 0.5，多混一次就看得出来。
    segments = with_log_probs(make_segments(), lambda row, log_prob: -math.inf if row in (5, 40) else log_prob)
    learner = gpu_learner(average_decay=0.5)
    parameters = dict(learner.network.named_parameters())
    expected = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    stepped = []

    def mix(optimizer, args, kwargs):
        stepped.append(True)
        for name, parameter in parameters.items():
            expected[name] = 0.5 * expected[name] + 0.5 * parameter.detach()

    learner.optimizer.register_step_post_hook(mix)
    report = learner.learn(segments, simulation_steps=3_000_000)
    assert 0 < report.skipped_steps == 32 - len(stepped)
    for name, average in learner.averaged_state().items():
        assert torch.allclose(average, expected[name], atol=1e-6), name

    # 32 步全被跳过：照常交回报告，原始权重和滑动平均权重都没动。
    stuck = gpu_learner()
    initial = {name: parameter.detach().clone() for name, parameter in stuck.network.named_parameters()}
    report = stuck.learn(with_log_probs(make_segments(), lambda row, log_prob: -math.inf), simulation_steps=3_000_000)
    assert report.skipped_steps == 32
    assert math.isnan(report.gradient_norm_mean) and math.isnan(report.gradient_norm_max)
    for name, parameter in stuck.network.named_parameters():
        assert torch.equal(parameter, initial[name]) and torch.equal(stuck.averaged_state()[name], initial[name]), name
