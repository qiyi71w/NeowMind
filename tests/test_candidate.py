"""候选做法在学习端这一侧：带偏好重算概率、整局回报那一步、接续试跑的缩放、信号检查按对攒的量。

手造的帧、偏好表和镜像对，跑在 CPU 的 float32 上。镜像对怎么排、怎么作废在 tests/test_sampler.py，进程上的短训练在
tests/test_train.py。
"""

import dataclasses
import math

import pytest
import torch

from neowmind.advantages import compute_targets, decision_frames
from neowmind.candidate import METHOD_ALTERNATIVE, METHOD_PREFERRED, PROBE_SIGNAL_CHECK, CandidateSettings, FinishedPair, PreferenceTable
from neowmind.learner import Learner, LearnerSettings, learning_rate, take_rows
from neowmind.network_inputs import GLOBAL_IN_COMBAT, raw_batch
from neowmind.policy_network import IN_COMBAT, OUT_OF_COMBAT, SamplingForward, learner_forward
from test_learner import CANDIDATE_LIMIT, ENTITY_LIMIT, ROWS, SHUFFLE_SEED, make_segments
from test_policy_network import network

WIDTH = 128  # 128x4 那一档的主干宽度
TAU = 0.5
ETA = 0.01


def candidate_learner(method: str, **candidate) -> Learner:
    return Learner(
        network(),
        entity_limit=ENTITY_LIMIT,
        candidate_limit=CANDIDATE_LIMIT,
        shuffle_seed=SHUFFLE_SEED,
        settings=LearnerSettings(batch_decisions=ROWS),
        fp16=False,
        method=method,
        candidate=CandidateSettings(perturbation=TAU, **candidate),
    )


def unit(seed: int) -> torch.Tensor:
    direction = torch.randn(WIDTH, generator=torch.Generator().manual_seed(seed))
    return direction / direction.norm()


def carrying(segments, *ids: int) -> tuple:
    """第 i 个片段的行都带偏好表里第 ids[i] 项的整局偏好。"""
    return tuple(
        dataclasses.replace(segment, decisions=tuple(dataclasses.replace(decision, preference=index) for decision in segment.decisions))
        for segment, index in zip(segments, ids)
    )


def table(*entries: tuple[torch.Tensor, int | None]) -> PreferenceTable:
    """（整局偏好，所属镜像对）各一项。"""
    return PreferenceTable(tuple(tuple(vector.tolist()) for vector, _ in entries), tuple(owner for _, owner in entries))


def sampled(learner: Learner, segments, preferences: PreferenceTable) -> tuple:
    """照采样端的前向（同一份权重，带各行的整局偏好）重记每一行所选动作的对数概率。"""
    forward = SamplingForward(learner.network, entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, common_length=None, fp16=False)
    vectors = preferences.tensor(WIDTH)
    result = []
    for segment in segments:
        batch = raw_batch(
            [bytes(decision.payload) for decision in segment.decisions],
            ENTITY_LIMIT,
            CANDIDATE_LIMIT,
            entity_length=ENTITY_LIMIT,
            candidate_length=CANDIDATE_LIMIT,
        )
        scores, _, _, _, _ = forward(batch, vectors[[decision.preference for decision in segment.decisions]])
        log_p = torch.log_softmax(scores, dim=1)
        decisions = tuple(dataclasses.replace(decision, log_prob=float(log_p[row, decision.action])) for row, decision in enumerate(segment.decisions))
        result.append(dataclasses.replace(segment, decisions=decisions))
    return tuple(result)


def pairs_of(*outcomes: int) -> tuple[FinishedPair, ...]:
    return tuple(FinishedPair(key, key, TAU, tuple(unit(key).tolist()), outcome, (0.0, 0.0)) for key, outcome in enumerate(outcomes))


PREFERENCES = table((3 * unit(100), 0), (-3 * unit(100), 0))


def test_the_pair_step_adds_the_signed_sum_of_directions_to_the_out_of_combat_weights_only():
    segments = carrying(make_segments(), 1, 2)
    steps = 1_000_000  # 预热到一半：这一批的学习率是起点的一半
    stepped, plain = candidate_learner(METHOD_PREFERRED, pair_weight=ETA), candidate_learner(METHOD_PREFERRED, pair_weight=ETA)
    start = stepped.network.score_weights[OUT_OF_COMBAT].detach().clone()

    report = stepped.learn(segments, steps, preferences=PREFERENCES, pairs=pairs_of(1, -1, 0))
    plain.learn(segments, steps, preferences=PREFERENCES)

    # 两个学习端的 32 步 PPO 一模一样：多出来的就是整局回报那一步。相等的那一对不出力。
    direction = unit(0) - unit(1)
    length = TAU * math.sqrt(WIDTH) / stepped.preference_scale
    step = ETA * length * (learning_rate(steps) / 3e-4) * direction
    moved = stepped.network.score_weights.detach() - plain.network.score_weights.detach()
    assert torch.allclose(moved[OUT_OF_COMBAT], step, rtol=1e-4, atol=1e-7)
    assert torch.equal(moved[IN_COMBAT], torch.zeros(WIDTH))
    for (name, ours), (_, theirs) in zip(stepped.network.named_parameters(), plain.network.named_parameters()):
        if name != "score_weights":
            assert torch.equal(ours, theirs), name
    # 不经 AdamW：它的状态和滑动平均权重都和没走这一步的一样，滑动平均在下一次权重更新时才带进去。
    for key, state in stepped.optimizer.state_dict()["state"].items():
        assert all(torch.equal(value, plain.optimizer.state_dict()["state"][key][name]) for name, value in state.items())
    assert all(torch.equal(value, plain.averaged_state()[name]) for name, value in stepped.averaged_state().items())

    ppo = plain.network.score_weights[OUT_OF_COMBAT].detach() - start
    assert report.preference_length == pytest.approx(length)
    assert report.pair_weight == ETA
    assert report.pair_direction_norm == pytest.approx(float(direction.norm()), rel=1e-5)
    assert report.pair_direction_ratio == pytest.approx(float(direction.norm()) / math.sqrt(2), rel=1e-5)
    assert report.pair_step_ratio == pytest.approx(float(step.norm() / ppo.norm()), rel=1e-3)
    assert report.pair_step_cosine == pytest.approx(float(torch.dot(step, ppo) / (step.norm() * ppo.norm())), rel=1e-3, abs=1e-5)


def test_a_batch_without_finished_pairs_moves_the_weights_like_the_alternative():
    segments = carrying(make_segments(), 1, 2)
    preferred, alternative = candidate_learner(METHOD_PREFERRED, pair_weight=ETA), candidate_learner(METHOD_ALTERNATIVE)

    report = preferred.learn(segments, 3_000_000, preferences=PREFERENCES)
    other = alternative.learn(segments, 3_000_000, preferences=PREFERENCES)

    assert all(torch.equal(a, b) for a, b in zip(preferred.network.parameters(), alternative.network.parameters()))
    assert report.pair_weight == ETA and report.pair_direction_norm is None and report.pair_step_ratio is None
    # 备选没有整局回报那一步，只多记偏好长度和分数最高的候选动作被换掉的行占比。
    assert other.pair_weight is None and other.preference_length == report.preference_length
    assert other.preference_flip_share == report.preference_flip_share is not None


def test_the_learner_recomputes_each_row_with_the_preference_it_was_sampled_with():
    learner = candidate_learner(METHOD_ALTERNATIVE)
    # 偏好大到能换掉战斗外的选择：带不带它，所选动作的概率差得远。
    preferences = table((40 * unit(7), None), (-40 * unit(7), None))
    segments = sampled(learner, carrying(make_segments(), 1, 2), preferences)
    frames = decision_frames(segments, ENTITY_LIMIT, CANDIDATE_LIMIT)
    ids = torch.tensor([decision.preference for segment in segments for decision in segment.decisions])
    recorded = torch.tensor([decision.log_prob for segment in segments for decision in segment.decisions])
    actions = torch.tensor([decision.action for segment in segments for decision in segment.decisions])
    in_combat = frames.globals[:, GLOBAL_IN_COMBAT] != 0
    with torch.no_grad():
        carried = learner_forward(learner.network, frames, preferences.tensor(WIDTH)[ids], fp16=False).scores
        bare = learner_forward(learner.network, frames, fp16=False).scores
    carried_log_p = torch.log_softmax(carried, dim=1).gather(1, actions[:, None]).squeeze(1)
    bare_log_p = torch.log_softmax(bare, dim=1).gather(1, actions[:, None]).squeeze(1)
    # 用采样时的同一份权重、带同一个偏好重算，概率和记下的一致；不带偏好时战斗外的行对不上，战斗内的行不受影响。
    assert torch.allclose(carried_log_p, recorded, atol=1e-5)
    assert torch.equal(bare_log_p[in_combat], carried_log_p[in_combat])
    assert (bare_log_p - recorded)[~in_combat].abs().max() > math.log(1.2)

    dropped = candidate_learner(METHOD_ALTERNATIVE).learn(segments, 3_000_000)
    report = learner.learn(segments, 3_000_000, preferences=preferences)

    # 学习端带着偏好表重算：第一步之前没有行在裁剪范围外；偏好表丢了就有。
    assert report.clipped_before_first_step == 0.0 < dropped.clipped_before_first_step
    assert 0 < report.preference_flip_share <= 1
    assert report.entropy_out_of_combat != dropped.entropy_out_of_combat


def test_the_pair_weight_is_rescaled_once_to_the_target_ratio_and_comes_back_from_the_learner_state():
    segments = carrying(make_segments(), 1, 2)
    settings = {"pair_weight": ETA, "pair_weight_target_ratio": 0.3, "pair_weight_rescale_at": 3_200_000}
    learner = candidate_learner(METHOD_PREFERRED, **settings)

    reports = [learner.learn(segments, steps, preferences=PREFERENCES, pairs=pairs_of(1, -1)) for steps in (3_000_000, 3_100_000, 3_200_000)]
    measured = [report.pair_step_ratio for report in reports[:2]]
    rescaled = ETA * 0.3 / (sum(measured) / 2)
    # 到点的那一批还用起始值，从下一批起换成缩放后的；只缩放一次。
    assert [report.pair_weight for report in reports] == [ETA, ETA, ETA]
    assert learner.pair_weight == pytest.approx(rescaled) and learner.pair_weight_scaled
    assert learner.learn(segments, 3_300_000, preferences=PREFERENCES, pairs=pairs_of(1, -1)).pair_weight == pytest.approx(rescaled)
    assert learner.pair_weight == pytest.approx(rescaled)

    state = learner.state()
    restored = candidate_learner(METHOD_PREFERRED, **settings)
    restored.load_state(state)
    assert (restored.pair_weight, restored.pair_weight_scaled) == (learner.pair_weight, True)
    # 分出另一次运行：整局回报那一项的权重照这次的设置从起始值起。
    forked = candidate_learner(METHOD_PREFERRED, **settings)
    forked.load_state(state, fork=True)
    assert (forked.pair_weight, forked.pair_weight_scaled) == (ETA, False)


def test_the_signal_check_keeps_per_pair_the_policy_gradient_on_the_out_of_combat_weights():
    learner = candidate_learner(METHOD_PREFERRED, probe=PROBE_SIGNAL_CHECK, probe_seeds=3)
    frozen = {name: parameter.detach().clone() for name, parameter in learner.network.named_parameters()}
    # 第一批里有镜像对 10 的一局和镜像对 20 的一局；第二批里有镜像对 10 的另一局和还没打完的镜像对 30 的一局。
    # 交第二批时镜像对 10 和 20 打完了：只算这两对。
    tables = (table((3 * unit(10), 10), (3 * unit(20), 20)), table((-3 * unit(10), 10), (3 * unit(30), 30)))
    batches = (sampled(learner, carrying(make_segments(seed=0), 1, 2), tables[0]), sampled(learner, carrying(make_segments(seed=1), 1, 2), tables[1]))
    finished = (FinishedPair(10, 4, TAU, tuple(unit(10).tolist()), 1, (0.05, 0.0)), FinishedPair(20, 5, TAU, tuple(unit(20).tolist()), 0, (0.0, 0.0)))

    learner.observe(batches[0], preferences=tables[0])
    report = learner.observe(batches[1], preferences=tables[1], pairs=finished)
    result = learner.signal_check_result()

    assert all(torch.equal(parameter, frozen[name]) for name, parameter in learner.network.named_parameters())
    assert learner.preference_scale is None and report["pairs"] == 2
    assert result["keys"].tolist() == [10, 20] and result["seed_indexes"].tolist() == [4, 5] and result["outcomes"].tolist() == [1, 0]
    assert torch.equal(result["directions"], torch.stack((unit(10), unit(20))))
    assert result["ratio_deviation_max"] < 1e-5

    # 照定义另算一遍：两对战斗外的行上，优势合起来标准化一次，策略那一部分的损失对战斗外那组权重求导。
    rows = {10: [], 20: []}
    for segments, preferences in zip(batches, tables):
        frames = decision_frames(segments, ENTITY_LIMIT, CANDIDATE_LIMIT)
        targets = compute_targets(segments, frames, lambda_in_combat=0.95, lambda_out_of_combat=0.95)
        decisions = [decision for segment in segments for decision in segment.decisions]
        for row, decision in enumerate(decisions):
            owner = preferences.pairs[decision.preference - 1]
            if owner in rows and not targets.in_combat[row]:
                rows[owner].append((frames, preferences, row, decision, float(targets.advantages[row])))
    advantages = torch.tensor([entry[4] for entries in rows.values() for entry in entries], dtype=torch.float64)
    mean, deviation = float(advantages.mean()), float(advantages.std(unbiased=False))
    assert result["advantage_mean"] == pytest.approx(mean) and result["advantage_std"] == pytest.approx(deviation)
    for index, key in enumerate((10, 20)):
        loss = torch.zeros(())
        for frames, preferences, row, decision, advantage in rows[key]:
            picked = torch.tensor([row])
            offsets = preferences.tensor(WIDTH)[[decision.preference]]
            scores = learner_forward(learner.network, take_rows(frames, picked), offsets, fp16=False).scores
            ratio = (torch.log_softmax(scores, dim=1)[0, decision.action] - decision.log_prob).exp()
            loss = loss - (advantage - mean) / (deviation + 1e-8) * ratio
        (gradient,) = torch.autograd.grad(loss, learner.network.score_weights)
        assert torch.allclose(result["gradients"][index].float(), gradient[OUT_OF_COMBAT], rtol=1e-4, atol=1e-6), key


def test_a_last_batch_without_preferred_out_of_combat_rows_still_finishes_its_pairs():
    learner, reference = (candidate_learner(METHOD_PREFERRED, probe=PROBE_SIGNAL_CHECK, probe_seeds=1) for _ in range(2))
    preferences = table((3 * unit(10), 10), (-3 * unit(10), 10))
    first = sampled(learner, carrying(make_segments(seed=0), 1, 2), preferences)
    # 最后交的没攒满的一批里没有一行带着镜像对的偏好；镜像对 10 在这一批收齐。
    last = carrying(make_segments(seed=1), 0, 0)
    finished = (FinishedPair(10, 4, TAU, tuple(unit(10).tolist()), 1, (0.05, 0.0)),)

    learner.observe(first, preferences=preferences)
    report = learner.observe(last, preferences=preferences, pairs=finished)
    reference.observe(first, preferences=preferences, pairs=finished)

    assert report["pairs"] == 1
    result, expected = learner.signal_check_result(), reference.signal_check_result()
    assert result["keys"].tolist() == [10]
    for name in ("advantage_weighted_sums", "weighted_sums", "advantage_moments", "gradients"):
        assert torch.equal(result[name], expected[name]), name
    assert result["ratio_deviation_max"] == expected["ratio_deviation_max"]
