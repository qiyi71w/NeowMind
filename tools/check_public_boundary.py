"""公开边界检查：拦下不能进公开仓库的文件。

本仓库是公开的，推上去的内容事后撤不干净（ADR 0001）。这个脚本只按文件类型
和大小拦，是否复述游戏方法体、是否混进游戏文本，靠推送前人工核对。

拦下的文件：

- 程序集和可执行文件：扩展名 `.dll`、`.exe`，或内容是 PE、ELF 格式。
  按内容认，改了扩展名也拦得住。
- 资源包：扩展名 `.pck`，或内容是 Godot 资源包格式。
- 超过大小阈值的文件。

大小阈值是 2 MiB（2,097,152 字节）。取值依据：

- 要低于游戏主程序集。`v0.111.1` 的 `sts2.dll` 约 9.7 MB，阈值不到它的四分之一。
- 不拦正常源码和评测种子文件。最大的封存池 4,000 个种子，每个 12 个字符加换行，
  约 52 KB；评测的每局结果、曲线数字和锁文件也远在阈值之下。
- GitHub 对普通 git 里超过 50 MiB 的文件才警告，不能拿它当界线。

两种用法：

- `--staged`（默认）：查暂存区里新增和改动的文件，由提交前钩子
  `.githooks/pre-commit` 和自动合并时的 `.githooks/pre-merge-commit` 调用。
- `--commits <范围>`：查范围内每个提交新增和改动的文件，合并提交按它和第一个父提交
  的差别查，合并时才出现的文件也查得到。范围按 `git rev-list` 的写法给，例如
  `A..B`。远端 CI 用它查每次推送带上的提交，只起报警作用。

有文件被拦时逐个列出并以状态 1 退出。脚本只用标准库，不依赖项目的 Python 环境。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass

SIZE_LIMIT = 2 * 1024 * 1024

BLOCKED_EXTENSIONS = {
    ".dll": "程序集",
    ".exe": "可执行文件",
    ".pck": "资源包",
}

GITLINK_MODE = "160000"


@dataclass(frozen=True)
class Entry:
    path: str
    blob: str
    commit: str | None = None


def git(*args: str, input_bytes: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["git", *args], input=input_bytes, capture_output=True, check=False
    )
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip()
        raise SystemExit(f"git {' '.join(args)} 失败：{message}")
    return result.stdout


def parse_raw_diff(output: bytes, commit: str | None) -> list[Entry]:
    """解析 `--raw -z --no-abbrev` 的输出，只留下新内容是文件的条目。"""
    fields = output.split(b"\0")
    entries = []
    i = 0
    while i + 1 < len(fields):
        meta = fields[i].decode()
        path = fields[i + 1].decode("utf-8", "surrogateescape")
        i += 2
        if not meta.startswith(":"):
            continue
        _, new_mode, _, new_blob, _ = meta[1:].split(" ")
        if new_mode != GITLINK_MODE:
            entries.append(Entry(path, new_blob, commit))
    return entries


def empty_tree() -> str:
    return git("hash-object", "-t", "tree", "--stdin", input_bytes=b"").decode().strip()


def staged_entries() -> list[Entry]:
    has_head = (
        subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "HEAD"],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )
    base = "HEAD" if has_head else empty_tree()
    output = git(
        "diff", "--cached", "--raw", "-z", "--no-abbrev", "--no-renames",
        "--diff-filter=d", base,
    )
    return parse_raw_diff(output, None)


def commit_entries(revisions: str) -> list[Entry]:
    commits = git("rev-list", "--reverse", revisions).decode().split()
    entries = []
    for commit in commits:
        output = git(
            "diff-tree", "-r", "--root", "--raw", "-z", "--no-abbrev",
            "--no-renames", "--no-commit-id", "--diff-merges=first-parent",
            "--diff-filter=d", commit,
        )
        entries.extend(parse_raw_diff(output, commit))
    return entries


def blob_sizes(blobs: list[str]) -> dict[str, int]:
    output = git(
        "cat-file", "--batch-check=%(objectname) %(objectsize)",
        input_bytes="".join(f"{blob}\n" for blob in blobs).encode(),
    )
    sizes = {}
    for line in output.decode().splitlines():
        blob, size = line.split(" ")
        sizes[blob] = int(size)
    return sizes


def blob_contents(blobs: list[str]) -> dict[str, bytes]:
    output = git(
        "cat-file", "--batch",
        input_bytes="".join(f"{blob}\n" for blob in blobs).encode(),
    )
    contents = {}
    pos = 0
    while pos < len(output):
        header_end = output.index(b"\n", pos)
        blob, _, size = output[pos:header_end].decode().split(" ")
        start = header_end + 1
        contents[blob] = output[start : start + int(size)]
        pos = start + int(size) + 1
    return contents


def content_kind(data: bytes) -> str | None:
    """按文件头认出程序集、可执行文件和资源包。"""
    if data[:4] == b"GDPC":
        return "资源包（Godot 资源包格式）"
    if data[:4] == b"\x7fELF":
        return "可执行文件（ELF 格式）"
    if data[:2] == b"MZ" and len(data) >= 0x40:
        pe_offset = int.from_bytes(data[0x3C:0x40], "little")
        if data[pe_offset : pe_offset + 4] == b"PE\0\0":
            return "程序集或可执行文件（PE 格式）"
    return None


def find_violations(entries: list[Entry]) -> list[tuple[Entry, str]]:
    # 同一个文件内容在多个提交里出现时（例如合并带进来的），只报最早的那一处。
    first_seen: dict[tuple[str, str], Entry] = {}
    for entry in entries:
        first_seen.setdefault((entry.path, entry.blob), entry)
    unique = list(first_seen.values())
    blobs = list(dict.fromkeys(entry.blob for entry in unique))
    if not blobs:
        return []
    sizes = blob_sizes(blobs)
    contents = blob_contents([blob for blob in blobs if sizes[blob] <= SIZE_LIMIT])
    violations = []
    for entry in unique:
        name = entry.path.rsplit("/", 1)[-1].lower()
        extension = name[name.rfind(".") :] if "." in name else ""
        size = sizes[entry.blob]
        if extension in BLOCKED_EXTENSIONS:
            violations.append((entry, f"{BLOCKED_EXTENSIONS[extension]}（扩展名 {extension}）"))
        elif size > SIZE_LIMIT:
            violations.append((entry, f"{size:,} 字节，超过 {SIZE_LIMIT:,} 字节的阈值"))
        elif kind := content_kind(contents[entry.blob]):
            violations.append((entry, kind))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="公开边界检查：拦下程序集、资源包和超大文件。")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true", help="查暂存区（默认）")
    mode.add_argument("--commits", metavar="范围", help="查 git rev-list 范围内的每个提交")
    args = parser.parse_args(argv)

    entries = commit_entries(args.commits) if args.commits else staged_entries()
    violations = find_violations(entries)
    if not violations:
        return 0

    print("公开边界检查没通过，下列文件不能进公开仓库：", file=sys.stderr)
    for entry, reason in violations:
        where = f"[{entry.commit[:12]}] " if entry.commit else ""
        print(f"  {where}{entry.path}：{reason}", file=sys.stderr)
    print("规则和阈值见 tools/check_public_boundary.py。", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
