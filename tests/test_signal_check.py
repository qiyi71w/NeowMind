"""信号检查的统计量和分流：手造的镜像对，三种去向各一组数据。"""

import torch

from neowmind.signal_check import BRANCH_ALTERNATIVE, BRANCH_NONE, BRANCH_PREFERRED, analyse, read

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
