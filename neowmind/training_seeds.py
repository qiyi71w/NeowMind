"""训练种子和它打哪个进阶：都由固定串、这一遍的流名和计数经 SHA-256 算出，不带任何随训练变化的状态。

规则写在 docs/training-design.md 的"训练种子和进阶"一节；两条固定串定后不改。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from neowmind.host_protocol import SEED_ALPHABET, SEED_LENGTH

TRAINING_SEED_STRING = "neowmind/training-seed/v1"
TRAINING_ASCENSION_STRING = "neowmind/training-ascension/v1"
# 一遍训练开头几处随机数的起点各用一条固定串：网络初始化、学习端打乱、采样端按概率挑动作、采样端抽整局偏好的方向和正负
# （最后一处在候选做法接进训练时用）。各条互不相同，定后不改；规则写在 docs/training-design.md 的"随机数从哪起"。
NETWORK_INIT_STRING = "neowmind/network-init/v1"
LEARNER_SHUFFLE_STRING = "neowmind/learner-shuffle/v1"
SAMPLER_ACTION_STRING = "neowmind/sampler-action/v1"
SAMPLER_PREFERENCE_STRING = "neowmind/sampler-preference/v1"

# 训练局只打这两个进阶（ADR 0009）：种子的哈希落在最前面这一份里的打低的那个。
LOW_ASCENSION = 0
HIGH_ASCENSION = 10
LOW_ASCENSION_SHARE = (1, 20)  # 5%
_ASCENSION_SPAN = 2**64


def stream_seed(fixed: str, stream: str) -> int:
    """这一遍在一处随机数上的起点：SHA-256(固定串 ‖ 换行 ‖ 流名) 的前 8 个字节按大端读成整数，右移一位（63 位的数）。"""
    return int.from_bytes(hashlib.sha256(f"{fixed}\n{stream}".encode()).digest()[:8], "big") >> 1


def training_seed(stream: str, index: int) -> str:
    """这一遍的第 index 个训练种子：SHA-256(固定串 ‖ 换行 ‖ 流名 ‖ 换行 ‖ 十进制计数) 的前 12 个字节，各自对 34 取余映到字母表。"""
    if "\n" in stream or not stream:
        raise ValueError("流名不能为空，也不能带换行")
    digest = hashlib.sha256(f"{TRAINING_SEED_STRING}\n{stream}\n{index}".encode()).digest()
    return "".join(SEED_ALPHABET[byte % len(SEED_ALPHABET)] for byte in digest[:SEED_LENGTH])


def training_ascension(seed: str) -> int:
    """一个训练种子打哪个进阶：SHA-256(固定串 ‖ 换行 ‖ 种子) 的前 8 个字节按大端读成整数，小于 2⁶⁴ 的 5% 时打进阶 0，否则进阶 10。"""
    value = int.from_bytes(hashlib.sha256(f"{TRAINING_ASCENSION_STRING}\n{seed}".encode()).digest()[:8], "big")
    numerator, denominator = LOW_ASCENSION_SHARE
    return LOW_ASCENSION if value * denominator < numerator * _ASCENSION_SPAN else HIGH_ASCENSION


@dataclass
class TrainingSeeds:
    """按计数往下发训练种子。count 是下一个要发的计数，接着训时从检查点里的数起。

    派生出的种子撞上任何一个评测种子（excluded，按字符串比）就跳过：那个计数用掉了，记进 skipped，接着派生下一个。"""

    stream: str
    count: int = 0
    excluded: frozenset[str] = frozenset()
    skipped: list[int] = field(default_factory=list)

    def take(self) -> tuple[int, str, int]:
        """（计数，种子，进阶）。"""
        while True:
            index = self.count
            self.count += 1
            seed = training_seed(self.stream, index)
            if seed not in self.excluded:
                return index, seed, training_ascension(seed)
            self.skipped.append(index)
