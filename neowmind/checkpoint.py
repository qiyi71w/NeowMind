"""检查点文件：写、读、找最新的一份、只留最近几份续训检查点，以及接着训之前拿它和当前的配置比。

续训检查点、里程碑检查点、评测检查点是同一种文件，只有留多久不同。文件里有什么、什么时候写、接着训时怎么核对，写在
docs/training-design.md 的"检查点"一节；改这里要同时改那里。
"""

from __future__ import annotations

import io
import os
import re
import time
import zipfile
from pathlib import Path

import torch

CHECKPOINT_FORMAT = 1
KIND_RESUME = "resume"  # 续训检查点：只留最近 RESUME_KEPT 份
KIND_MILESTONE = "milestone"  # 里程碑检查点：不删
RESUME_KEPT = 3
_PARTIAL_SUFFIX = ".tmp"
_NAME = re.compile(r"checkpoint-(\d{6})-([a-z]+)\.pt")


class CheckpointError(Exception):
    """检查点读不出来，或者不是这个版本的。"""


class CheckpointRefused(Exception):
    """检查点和当前的配置或内容对不上，不能从它接着训。"""


def checkpoint_name(sequence: int, kind: str) -> str:
    """序号是这一遍里第几份检查点，从 1 起，只往上走；最新的一份就是序号最大的。"""
    return f"checkpoint-{sequence:06d}-{kind}.pt"


def write_checkpoint(directory: Path, name: str, payload: dict, *, pause: float = 0.0) -> None:
    """写一份检查点：先写成临时文件、落盘，再改成正式的名字。写到一半被杀只留下临时文件，正式名字下的都是完整的。

    pause 只给验收和测试：临时文件写了一半之后停这么久。
    """
    buffer = io.BytesIO()
    torch.save({"format": CHECKPOINT_FORMAT, **payload}, buffer)
    data = buffer.getbuffer()
    partial = directory / (name + _PARTIAL_SUFFIX)
    with open(partial, "wb") as file:
        half = len(data) // 2
        file.write(data[:half])
        file.flush()
        if pause:
            time.sleep(pause)
        file.write(data[half:])
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, directory / name)
    handle = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def read_checkpoint(path: Path) -> dict:
    """读一份检查点。读不出来、或者里面哪一块数据和文件自带的校验码对不上（盘上的内容坏了），都抛 CheckpointError。"""
    try:
        # torch.load 不核对校验码：张量数据坏了它照样读出来。
        with zipfile.ZipFile(path) as archive:
            damaged = archive.testzip()
        if damaged is not None:
            raise CheckpointError(f"检查点 {path.name} 里的 {damaged} 和它的校验码对不上")
        saved = torch.load(path, map_location="cpu", weights_only=True)
    except CheckpointError:
        raise
    except Exception as error:  # torch 对坏文件抛的异常种类不固定
        raise CheckpointError(f"检查点 {path.name} 读不出来：{error}") from error
    if not isinstance(saved, dict) or saved.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{path.name} 不是这个版本的检查点")
    return saved


def list_checkpoints(directory: Path) -> list[tuple[int, str, Path]]:
    """目录里的检查点，按序号从小到大：（序号，种类，路径）。临时文件不算。"""
    found = []
    if directory.is_dir():
        for path in directory.iterdir():
            match = _NAME.fullmatch(path.name)
            if match:
                found.append((int(match.group(1)), match.group(2), path))
    return sorted(found)


def latest_checkpoint(directory: Path) -> Path | None:
    found = list_checkpoints(directory)
    return found[-1][2] if found else None


def clear_partial(directory: Path) -> None:
    """去掉上一次写到一半留下的临时文件。只认检查点名字加临时后缀的，目录里别的文件不动。"""
    if directory.is_dir():
        for path in directory.iterdir():
            if path.name.endswith(_PARTIAL_SUFFIX) and _NAME.fullmatch(path.name.removesuffix(_PARTIAL_SUFFIX)):
                path.unlink()


def prune_resume_checkpoints(directory: Path) -> None:
    """续训检查点只留最近 RESUME_KEPT 份；别的种类不动。"""
    resume = [path for _, kind, path in list_checkpoints(directory) if kind == KIND_RESUME]
    for path in resume[:-RESUME_KEPT]:
        path.unlink()


def settings_changes(saved: dict, current: dict, *, partial: bool = False) -> dict[str, list]:
    """检查点里记下的定数清单各数、取法各数和当前的不一样的那些：键到 [检查点里的, 当前的]。

    saved 是检查点身份项里"写入时的取法和环境"那一组，current 是当前的同两份。partial 为真时只比 current 里有的键
    （主控起进程之前还不知道宿主握手才报的那几个数）。
    """
    changes: dict[str, list] = {}
    for group in ("fixing_list", "method_settings"):
        before, now = saved[group], current[group]
        for key in sorted(now.keys() if partial else before.keys() | now.keys()):
            if before.get(key) != now.get(key):
                changes[f"{group}.{key}"] = [before.get(key), now.get(key)]
    return changes


def check_start(saved: dict, *, stream: str, method: str, network_size: str, device: str, fork: bool) -> None:
    """起进程之前就能比的几样。对不上时抛 CheckpointRefused。

    接着训只认同一个流名和同一个组别；分出另一次运行要换流名，可以换组别。网络档位定了权重的形状，两种都不能换。
    """
    state, structure = saved["state"], saved["identity"]["structure"]
    if fork:
        if stream == state["stream"]:
            raise CheckpointRefused(f"分出另一次运行要换流名，检查点的流名也是 {stream!r}")
    else:
        if stream != state["stream"]:
            raise CheckpointRefused(f"检查点是流名 {state['stream']!r} 的，这次给的是 {stream!r}")
        if method != structure["method"]:
            raise CheckpointRefused(f"检查点记的组别是 {structure['method']!r}，当前配置是 {method!r}")
    if network_size != structure["network_size"]:
        raise CheckpointRefused(f"检查点的网络档位是 {structure['network_size']}，当前配置是 {network_size}")
    written_on = state["action_generator"]["device"]
    if torch.device(device).type != written_on:
        raise CheckpointRefused(f"检查点里采样端的随机数状态是 {written_on} 上的，这次的设备是 {device}")


def check_content(content: dict, vocabulary_sha256: bytes, content_columns_sha256: bytes) -> None:
    """检查点身份项里"内容"那一组，拿这次握手的词表哈希和内容表列清单的哈希来比。"""
    for key, current in (("vocabulary_sha256", vocabulary_sha256), ("content_columns_sha256", content_columns_sha256)):
        if content[key] != current.hex():
            raise CheckpointRefused(f"检查点的 {key} 是 {content[key]}，这次握手算出的是 {current.hex()}")
