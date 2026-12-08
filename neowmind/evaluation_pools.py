"""评测的三个种子池：开发池、探索池、封存池。由公开的固定串经 SHA-256 派生，种子文件进仓库，定稿后不改。

    uv run python -m neowmind.evaluation_pools write   # 重新生成种子文件（得到的应与仓库里的逐字节相同）
    uv run python -m neowmind.evaluation_pools check   # 核对仓库里的种子文件

派生规则写在 docs/evaluation-protocol.md 的"种子池"一节；固定串和各池的大小定后不改。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from neowmind.host_protocol import SEED_ALPHABET, SEED_LENGTH

EVALUATION_SEED_STRING = "neowmind/evaluation-seed/v1"
DEVELOPMENT = "development"
EXPLORATION = "exploration"
SEALED = "sealed"
# 派生的先后：先填满开发池，再探索池，再封存池。
POOL_SIZES = {DEVELOPMENT: 2_000, EXPLORATION: 2_000, SEALED: 4_000}
POOL_DIRECTORY = Path(__file__).resolve().parents[1] / "evaluation" / "seeds"
# 定稿的种子文件的 SHA-256：采样端和评测端启动时拿它核对。
POOL_SHA256 = {
    DEVELOPMENT: "57ce0bae782c280e902c0c6d7913ce750ac61ff0ea4fdbbe4b29589b163b2ece",
    EXPLORATION: "9c4751bb1d1febf0f951051ad1b8d15a4fd68a9867adeb55816a53e53e198782",
    SEALED: "b3721b99e61f1d73040c78d5aafdb91af8064ba905ae2405aa05004b6dfb0ae3",
}


class PoolError(Exception):
    """种子文件不在、读不出来，或者和定稿的哈希对不上。"""


def evaluation_seed(index: int) -> str:
    """第 index 个候选：SHA-256(固定串 ‖ 换行 ‖ 十进制计数) 的前 12 个字节，各自对 34 取余映到游戏的种子字母表。"""
    digest = hashlib.sha256(f"{EVALUATION_SEED_STRING}\n{index}".encode()).digest()
    return "".join(SEED_ALPHABET[byte % len(SEED_ALPHABET)] for byte in digest[:SEED_LENGTH])


def derive_pools() -> dict[str, tuple[str, ...]]:
    """按计数从 0 起逐个派生候选，和已经取到的重复就跳过，依次填满开发池、探索池、封存池：三个池互不相交。"""
    taken: set[str] = set()
    pools: dict[str, tuple[str, ...]] = {}
    index = 0
    for name, size in POOL_SIZES.items():
        seeds: list[str] = []
        while len(seeds) < size:
            seed = evaluation_seed(index)
            index += 1
            if seed not in taken:
                taken.add(seed)
                seeds.append(seed)
        pools[name] = tuple(seeds)
    return pools


def pool_file(name: str, directory: Path = POOL_DIRECTORY) -> Path:
    return directory / f"{name}.txt"


def pool_bytes(seeds: tuple[str, ...]) -> bytes:
    """种子文件的内容：一行一个种子，换行是 LF，最后一行也带换行。"""
    return "".join(f"{seed}\n" for seed in seeds).encode("ascii")


def load_pools(directory: Path = POOL_DIRECTORY) -> dict[str, tuple[str, ...]]:
    """读三个池的种子文件，先拿定稿的 SHA-256 核对。对不上时抛 PoolError。"""
    pools: dict[str, tuple[str, ...]] = {}
    for name in POOL_SIZES:
        path = pool_file(name, directory)
        try:
            data = path.read_bytes()
        except OSError as error:
            raise PoolError(f"{name} 池的种子文件读不出来：{error}") from error
        digest = hashlib.sha256(data).hexdigest()
        if digest != POOL_SHA256[name]:
            raise PoolError(f"{name} 池的种子文件的 SHA-256 是 {digest}，定稿的是 {POOL_SHA256[name]}")
        pools[name] = tuple(data.decode("ascii").splitlines())
    return pools


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评测的三个种子池")
    parser.add_argument("command", choices=("write", "check"))
    parser.add_argument("--directory", type=Path, default=POOL_DIRECTORY, help="种子文件所在的目录")
    arguments = parser.parse_args(argv)
    if arguments.command == "write":
        arguments.directory.mkdir(parents=True, exist_ok=True)
        for name, seeds in derive_pools().items():
            data = pool_bytes(seeds)
            pool_file(name, arguments.directory).write_bytes(data)
            print(f"{name}\t{len(seeds)}\t{hashlib.sha256(data).hexdigest()}")
        return 0
    try:
        pools = load_pools(arguments.directory)
    except PoolError as error:
        print(error, file=sys.stderr)
        return 1
    for name, seeds in pools.items():
        print(f"{name}\t{len(seeds)}\t{POOL_SHA256[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
