"""整份替换一个文件：先写成带 .tmp 后缀的临时文件、落盘，再改成正式的名字，再同步目录。

写到一半被杀只留下临时文件，正式名字下的始终是某一次完整写下的内容。检查点、训练段的记录、意外中断的记录、
各遍的说明都这样写。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

PARTIAL_SUFFIX = ".tmp"


def write_atomically(path: Path, data: bytes | memoryview, *, pause: float = 0.0) -> None:
    """pause 只给验收和测试：临时文件写了一半之后停这么久。"""
    partial = path.with_name(path.name + PARTIAL_SUFFIX)
    with open(partial, "wb") as file:
        half = len(data) // 2
        file.write(data[:half])
        file.flush()
        if pause:
            time.sleep(pause)
        file.write(data[half:])
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)
    sync_directory(path.parent)


def sync_directory(directory: Path) -> None:
    handle = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def write_json(path: Path, value: object) -> None:
    write_atomically(path, (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))


def write_json_lines(path: Path, rows: list[dict]) -> None:
    write_atomically(path, "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))
