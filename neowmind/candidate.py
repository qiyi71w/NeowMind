"""候选做法（ADR 0005、0015）：组别、它们的取法各数、每个训练种子排哪几局、整局偏好怎么抽，以及采样端交给学习端的
偏好表和打完的镜像对。

组别有三种：对照组；首选，整局偏好加镜像对加整局回报那一步；备选，只加整局偏好。另有两种只给试跑的冻结权重的打法：
信号检查（打带偏好的镜像对，按对存下调整方向）和预查（同一个训练种子上打各档扰动幅度的镜像对和不带偏好的局）。
做法写在 docs/training-design.md 的"候选做法"一节；改这里要同时改那里。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch

METHOD_CONTROL = "control"  # 对照组
METHOD_PREFERRED = "preferred"  # 首选：整局偏好、镜像对、整局回报那一步
METHOD_ALTERNATIVE = "alternative"  # 备选：只加整局偏好
METHODS = (METHOD_CONTROL, METHOD_PREFERRED, METHOD_ALTERNATIVE)

PROBE_SIGNAL_CHECK = "signal_check"  # 信号检查
PROBE_PRE_CHECK = "pre_check"  # 预查
PROBES = (PROBE_SIGNAL_CHECK, PROBE_PRE_CHECK)
# 预查在每个训练种子上另打几局不带整局偏好的。
PRE_CHECK_PLAIN_RUNS = 2


@dataclass(frozen=True)
class CandidateSettings:
    """候选做法的几个数，属于取法各数：进检查点的身份项，正式训练里和检查点记下的不一样就拒绝启动。对照组全是空的。"""

    perturbation: float | None = None  # 扰动幅度 τ，nat
    pair_weight: float | None = None  # 整局回报那一项的权重 η（起始值）
    # 接续试跑：累计模拟步到了 pair_weight_rescale_at 时，按这之前各批"整局回报那一步挪的长度 ÷ 同批 PPO 挪的长度"的
    # 平均，把 η 按比例缩放到这个比值，只缩放一次。
    pair_weight_target_ratio: float | None = None
    pair_weight_rescale_at: int | None = None
    # 试跑：冻结权重的打法，排到训练种子的计数 probe_seeds 为止；预查另给各档扰动幅度。
    probe: str | None = None
    probe_seeds: int | None = None
    probe_perturbations: tuple[float, ...] = ()

    @classmethod
    def from_dict(cls, values: dict) -> CandidateSettings:
        """从 asdict 写成的 JSON 读回来：列表换回元组。"""
        return cls(**{**values, "probe_perturbations": tuple(values.get("probe_perturbations", ()))})

    def as_dict(self) -> dict:
        return asdict(self)


class PlannedRun(NamedTuple):
    """一个训练种子上排的一局。"""

    perturbation: float  # 这一局带的扰动幅度 τ；0 是不带整局偏好
    pair: int | None  # 它和同一个种子上 pair 相同的另一局是一个镜像对；None 是不成对


def run_plan(method: str, settings: CandidateSettings) -> tuple[PlannedRun, ...]:
    """每个训练种子上排的局，按开局的先后。镜像对的两局挨着排：宿主空出来时先接还缺另一半的。"""
    if settings.probe == PROBE_PRE_CHECK:
        pairs = [PlannedRun(tau, index) for index, tau in enumerate(settings.probe_perturbations) for _ in range(2)]
        return (*pairs, *(PlannedRun(0.0, None),) * PRE_CHECK_PLAIN_RUNS)
    if method == METHOD_PREFERRED:
        return (PlannedRun(settings.perturbation, 0), PlannedRun(settings.perturbation, 0))
    if method == METHOD_ALTERNATIVE:
        return (PlannedRun(settings.perturbation, None),)
    return (PlannedRun(0.0, None),)


def preference_length(perturbation: float, width: int, scale: float) -> float:
    """整局偏好的长度 L = τ√d / r：方向随机时，一个候选动作的分数相对本帧平均被挪动的量，均方根是 τ。"""
    return perturbation * math.sqrt(width) / scale


def draw_direction(generator: torch.Generator, width: int) -> torch.Tensor:
    """d 维里均匀随机的单位方向，float32。"""
    direction = torch.randn(width, generator=generator)
    return direction / direction.norm()


def draw_sign(generator: torch.Generator) -> int:
    return 1 if int(torch.randint(2, (), generator=generator)) else -1


class PreferenceTable(NamedTuple):
    """一批附的偏好表。行里记的编号从 1 起对着这里的第 编号 − 1 项；编号 0 是不带整局偏好。"""

    vectors: tuple[tuple[float, ...], ...]  # 每一项一个整局偏好，加在战斗外那组权重上
    pairs: tuple[int | None, ...]  # 它属于哪个镜像对（编号）；不成对是 None

    def tensor(self, width: int) -> torch.Tensor:
        """(1 + 项数, 宽度) float32，第 0 行是零。"""
        return torch.cat((torch.zeros(1, width), torch.tensor(self.vectors, dtype=torch.float32).reshape(-1, width)))


class FinishedPair(NamedTuple):
    """一个打完的镜像对：后打完那一局的最后一行落在交来的这一批里。"""

    key: int  # 镜像对的编号，和偏好表里的对得上
    seed_index: int  # 训练种子的计数
    perturbation: float  # τ
    direction: tuple[float, ...]  # ẑ：带 +ẑ 的那一局偏好是 +Lẑ，另一局是 −Lẑ
    outcome: int  # c：带 +ẑ 的那一局的整局回报减另一局的，取符号，相等是 0
    returns: tuple[float, float]  # 带 +ẑ、带 −ẑ 两局的整局回报
