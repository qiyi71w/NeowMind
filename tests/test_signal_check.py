"""信号检查的统计量和分流：手造的镜像对，三种去向各一组数据，加一个照文档逐条手算的参照算例。"""

import hashlib
import math

import pytest
import torch

import neowmind.signal_check as signal_check
from neowmind.signal_check import BRANCH_ALTERNATIVE, BRANCH_NONE, BRANCH_PREFERRED, analyse, branch, read

PAIRS = 200
WIDTH = 16


def pairs(seed: int, signal_noise: float | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ẑ 随机；c 按 ẑ 和一个固定方向 v 的内积加噪声取符号（signal_noise 为 None 时与 ẑ 无关）；PPO 的梯度是 v 加小噪声。"""
    generator = torch.Generator().manual_seed(seed)
    directions = torch.randn(PAIRS, WIDTH, generator=generator)
    directions /= directions.norm(dim=1, keepdim=True)
    target = torch.randn(WIDTH, generator=generator)
    target /= target.norm()
    if signal_noise is None:
        outcomes = torch.randint(-1, 2, (PAIRS,), generator=generator)
    else:
        outcomes = torch.sign(directions @ target + signal_noise * torch.randn(PAIRS, generator=generator)).long()
    gradients = target + 0.05 * torch.randn(PAIRS, WIDTH, generator=generator, dtype=torch.float64)
    return outcomes, directions, gradients


def test_a_consistent_pair_signal_stronger_than_ppo_goes_to_the_preferred_method():
    outcomes, directions, _ = pairs(1, 0.0)
    noise = torch.randn(PAIRS, WIDTH, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    result = analyse(outcomes, directions, noise)
    assert result["flip_p_value"] == 1 / 2001
    assert result["pair_cosine"] > result["ppo_cosine"]
    assert result["branch"] == BRANCH_PREFERRED


def test_a_pair_signal_clearly_below_ppo_switches_to_the_alternative():
    result = analyse(*pairs(3, 0.3))
    assert result["flip_passed"]
    assert result["difference_interval_95"][1] < 0
    assert result["branch"] == BRANCH_ALTERNATIVE


def test_signs_unrelated_to_the_directions_fail_the_flip_test():
    result = analyse(*pairs(4, None))
    assert not result["flip_passed"]
    assert result["branch"] == BRANCH_NONE


def test_cosines_and_interval_match_a_calculation_written_from_the_published_rules():
    """分法照公开的固定串重新派生，余弦、刀切逐项手算；80 对 3 维，小到能逐项循环。"""
    count, width = 80, 3
    generator = torch.Generator().manual_seed(6)
    outcomes = torch.randint(-1, 2, (count,), generator=generator)
    directions = torch.randn(count, width, generator=generator)
    gradients = torch.randn(count, width, generator=generator, dtype=torch.float64) + 0.5
    seed = int.from_bytes(hashlib.sha256(b"neowmind/signal-check-split/v1").digest()[:8], "big") >> 1
    split_generator = torch.Generator().manual_seed(seed)
    halves = [set(torch.randperm(count, generator=split_generator)[: count // 2].tolist()) for _ in range(1000)]
    steps = [[float(outcomes[i]) * float(directions[i, k]) for k in range(width)] for i in range(count)]
    ppo = gradients.tolist()

    def cosine(vectors, kept):
        total = 0.0
        for half in halves:
            first = [sum(vectors[i][k] for i in kept if i in half) for k in range(width)]
            second = [sum(vectors[i][k] for i in kept if i not in half) for k in range(width)]
            dot = sum(a * b for a, b in zip(first, second))
            total += dot / (math.hypot(*first) * math.hypot(*second))
        return total / len(halves)

    everyone = range(count)
    difference = cosine(steps, everyone) - cosine(ppo, everyone)
    leave_out = []
    for group in range(40):
        kept = [i for i in everyone if i // 2 != group]  # 80 对分 40 组，每组 2 对
        leave_out.append(cosine(steps, kept) - cosine(ppo, kept))
    mean = sum(leave_out) / 40
    error = math.sqrt(39 / 40 * sum((value - mean) ** 2 for value in leave_out))
    result = analyse(outcomes, directions, gradients)
    assert result["pair_cosine"] == pytest.approx(cosine(steps, everyone), abs=1e-12)
    assert result["ppo_cosine"] == pytest.approx(cosine(ppo, everyone), abs=1e-12)
    assert result["difference_interval_95"] == pytest.approx([difference - 2.0226909 * error, difference + 2.0226909 * error], abs=1e-12)


def test_all_tied_pairs_give_no_branch():
    _, directions, gradients = pairs(1, 0.0)
    with pytest.raises(ValueError, match="算不出"):
        analyse(torch.zeros(PAIRS, dtype=torch.long), directions, gradients)


def test_flipped_cosines_just_below_the_actual_one_are_not_counted(monkeypatch):
    """翻转后的余弦比实际值小一点点（float32 分不出、float64 分得出）时不算不低于实际值。"""
    calls = iter([0.5])
    monkeypatch.setattr(signal_check, "mean_half_cosine", lambda vectors, masks: next(calls, 0.5 - 1e-12))
    result = analyse(*pairs(1, 0.0))
    assert result["flip_exceed"] == 0


def test_branch_boundaries():
    assert branch(0.025, 0.0) == BRANCH_PREFERRED
    assert branch(0.025, -1e-9) == BRANCH_ALTERNATIVE
    assert branch(0.0251, 1.0) == BRANCH_NONE


def test_reading_the_file_orders_pairs_by_key(tmp_path):
    outcomes, directions, gradients = pairs(3, 0.3)
    order = torch.randperm(PAIRS, generator=torch.Generator().manual_seed(5))
    saved = {
        "keys": torch.arange(PAIRS)[order] * 2,
        "perturbations": torch.full((PAIRS,), 0.5, dtype=torch.float64),
        "directions": directions[order],
        "outcomes": outcomes[order],
        "gradients": gradients[order],
        "preference_scale": 1.5,
        "ratio_deviation_max": 0.001,
        "advantage_mean": 0.0,
        "advantage_std": 1.0,
    }
    torch.save(saved, tmp_path / "signal_check.pt")
    result = read(tmp_path / "signal_check.pt")
    assert {key: result[key] for key in ("pair_cosine", "ppo_cosine", "difference_interval_95")} == {
        key: value for key, value in analyse(outcomes, directions, gradients).items() if key in ("pair_cosine", "ppo_cosine", "difference_interval_95")
    }
    assert result["perturbations"] == [0.5]
