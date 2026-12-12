"""信号检查的统计量和分流（ADR 0018，docs/experiment-design.md 的"候选做法的试跑"）：读训练程序写下的
signal_check.pt，算两个调整方向在两半数据上的余弦、符号翻转检验和余弦之差的刀切区间，按事先写好的表分流。

- 整局回报那一步在一半镜像对上的调整方向是 Σ c ẑ；PPO 的是同一半对上损失里策略那一部分对战斗外那组权重的梯度之和
  （signal_check.pt 的 gradients，优势已在全部对上统一标准化一次）。
- 余弦：把镜像对随机分成两半（前 ⌊n/2⌋ 个进第一半），两半各算一个方向，取两个方向的余弦；1,000 种分法取平均。
  两种方向用同样的 1,000 种分法。
- 符号翻转检验：每一对的 c 随机乘 ±1，用同样的分法重算整局回报那一步的余弦，共 2,000 次；p = (1 + 翻转后不低于
  实际值的次数) / 2,001，不超过 0.025 算过（实际值排进 2,001 个值里最高的 2.5%）。
- 刀切：镜像对按编号（开局的先后）连续分成 40 组，每次去掉一组，分法照用、只去掉那一组的对，重算"整局回报那一步的
  余弦减 PPO 的余弦"；标准误 √((40 − 1)/40 · Σ(θ₋ₖ − θ̄)²)，95% 区间是全体的值加减 t(0.975, 39) 乘标准误。
- 分法和翻转的随机数由下面两条公开的固定串派生：SHA-256(固定串) 的前 8 个字节按大端读成整数、右移一位，给一个 CPU
  上的 torch 生成器定起点。不掺流名，同一份数据只有一种算法。
- 某种分法下一半的调整方向长度是 0 时（例如整局回报全部相等）余弦没有定义：报错，不给读数、不分流。

用法：python -m neowmind.signal_check <signal_check.pt>，打出 JSON。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

SPLIT_STRING = "neowmind/signal-check-split/v1"
FLIP_STRING = "neowmind/signal-check-flip/v1"
SPLITS = 1_000
FLIPS = 2_000
JACKKNIFE_GROUPS = 40
FLIP_LINE = 0.025
T_975_39 = 2.0226909  # t 分布自由度 39 的 0.975 分位点

BRANCH_PREFERRED = "preferred"  # 首选
BRANCH_ALTERNATIVE = "alternative"  # 换备选
BRANCH_NONE = "none"  # 不跑候选做法组


def fixed_generator(fixed: str) -> torch.Generator:
    return torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(fixed.encode()).digest()[:8], "big") >> 1)


def split_masks(pairs: int, splits: int = SPLITS) -> torch.Tensor:
    """splits × pairs 的 0/1 矩阵：每一行是一种分法里第一半的镜像对。"""
    generator = fixed_generator(SPLIT_STRING)
    masks = torch.zeros(splits, pairs, dtype=torch.float64)
    for row in masks:
        row[torch.randperm(pairs, generator=generator)[: pairs // 2]] = 1.0
    return masks


def flip_signs(pairs: int, flips: int = FLIPS) -> torch.Tensor:
    """flips × pairs 的 ±1。"""
    return torch.randint(2, (flips, pairs), generator=fixed_generator(FLIP_STRING)).to(torch.float64) * 2 - 1


def mean_half_cosine(vectors: torch.Tensor, masks: torch.Tensor) -> float:
    """每一对一个向量（pairs × d）：各种分法下两半之和的余弦，取平均。"""
    first = masks @ vectors
    second = vectors.sum(dim=0) - first
    cosine = (first * second).sum(dim=1) / (first.norm(dim=1) * second.norm(dim=1))
    return float(cosine.mean())


def branch(p_value: float, interval_upper: float) -> str:
    """分流表：翻转检验过了且区间上端不低于 0 走首选，过了且区间整个在 0 以下换备选，没过不跑候选做法组。"""
    if p_value > FLIP_LINE:
        return BRANCH_NONE
    return BRANCH_PREFERRED if interval_upper >= 0 else BRANCH_ALTERNATIVE


def analyse(outcomes: torch.Tensor, directions: torch.Tensor, gradients: torch.Tensor) -> dict[str, object]:
    """按编号排好的镜像对：c（pairs）、ẑ（pairs × d）、PPO 那一侧每一对的梯度（pairs × d）。"""
    count = len(outcomes)
    if count < JACKKNIFE_GROUPS * 2:
        raise ValueError(f"镜像对只有 {count} 对，分不成 {JACKKNIFE_GROUPS} 组刀切")
    signs = outcomes.to(torch.float64)
    steps = signs[:, None] * directions.to(torch.float64)
    gradients = gradients.to(torch.float64)
    masks = split_masks(count)
    pair_cosine = mean_half_cosine(steps, masks)
    ppo_cosine = mean_half_cosine(gradients, masks)
    _require_finite([pair_cosine, ppo_cosine])
    flips = flip_signs(count)
    flipped = torch.tensor([mean_half_cosine(flip[:, None] * steps, masks) for flip in flips], dtype=torch.float64)
    _require_finite(flipped.tolist())
    exceed = int((flipped >= pair_cosine).sum())
    p_value = (1 + exceed) / (len(flips) + 1)
    difference = pair_cosine - ppo_cosine
    leave_out = []
    for group in torch.arange(count).tensor_split(JACKKNIFE_GROUPS):
        keep = torch.ones(count, dtype=torch.bool)
        keep[group] = False
        part = masks[:, keep]
        leave_out.append(mean_half_cosine(steps[keep], part) - mean_half_cosine(gradients[keep], part))
    _require_finite(leave_out)
    centre = sum(leave_out) / len(leave_out)
    error = math.sqrt((len(leave_out) - 1) / len(leave_out) * sum((value - centre) ** 2 for value in leave_out))
    interval = (difference - T_975_39 * error, difference + T_975_39 * error)
    return {
        "pairs": count,
        "tied_share": float((outcomes == 0).to(torch.float64).mean()),
        "pair_cosine": pair_cosine,
        "ppo_cosine": ppo_cosine,
        "flip_p_value": p_value,
        "flip_exceed": exceed,
        "flip_passed": p_value <= FLIP_LINE,
        "cosine_difference": difference,
        "jackknife_standard_error": error,
        "difference_interval_95": list(interval),
        "branch": branch(p_value, interval[1]),
    }


def _require_finite(values: list[float]) -> None:
    """某种分法下一半的调整方向长度是 0 时（例如整局回报全部相等）余弦没有定义：不给读数，也不分流。"""
    if not all(math.isfinite(value) for value in values):
        raise ValueError("有一种分法下一半的调整方向长度是 0（例如整局回报全部相等），余弦算不出，不分流")


def read(path: Path) -> dict[str, object]:
    """读 signal_check.pt，按编号排好后分析；另带上同一份文件里的 τ、r 和概率比的读数。"""
    saved = torch.load(path, weights_only=True)
    order = torch.argsort(saved["keys"])
    result = analyse(saved["outcomes"][order], saved["directions"][order], saved["gradients"][order])
    perturbations = sorted({float(value) for value in saved["perturbations"]})
    return {
        **result,
        "perturbations": perturbations,
        "preference_scale": saved["preference_scale"],
        "ratio_deviation_max": saved["ratio_deviation_max"],
        "advantage_mean": saved["advantage_mean"],
        "advantage_std": saved["advantage_std"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="信号检查：两半数据上的余弦、符号翻转检验、余弦之差的刀切区间和分流")
    parser.add_argument("path", type=Path, help="训练段目录里的 signal_check.pt")
    arguments = parser.parse_args(argv)
    try:
        result = read(arguments.path)
    except ValueError as error:
        print(f"信号检查：{error}", file=sys.stderr)
        return 1
    json.dump(result, sys.stdout, ensure_ascii=False, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
