"""提交前检查和 CI 用的检查脚本：在临时仓库里真的提交，看拦没拦住。"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "tools" / "check_public_boundary.py"
HOOKS = REPO_ROOT / ".githooks"
SIZE_LIMIT = 2 * 1024 * 1024

# 最小的 PE 文件头：MZ 开头，0x3C 处指向 "PE\0\0"。
PE_HEADER = b"MZ" + bytes(0x3A) + (0x40).to_bytes(4, "little") + b"PE\0\0" + bytes(64)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """一个装了本仓库提交前钩子的空仓库，不读用户自己的 git 配置。"""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "测试")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")
    monkeypatch.chdir(tmp_path)
    run("git", "init", "-q", "-b", "main")
    run("git", "config", "core.hooksPath", str(HOOKS))
    return tmp_path


def run(*args):
    return subprocess.run(args, capture_output=True, text=True, check=False)


def head():
    return run("git", "rev-parse", "--verify", "--quiet", "HEAD").stdout.strip()


def commit(path, data, *options):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)
    run("git", "add", "-f", path)
    return run("git", "commit", "-q", *options, "-m", f"添加 {path}")


@pytest.mark.parametrize(
    "path, data",
    [
        ("lib/sts2.dll", b"\x01\x02\x03"),
        ("game/Data.PCK", b"\x01\x02\x03"),
        ("dump/large.bin", bytes(SIZE_LIMIT + 1)),
        ("notes/renamed.txt", PE_HEADER),
        ("notes/pack.txt", b"GDPC" + bytes(64)),
    ],
    ids=["assembly", "resource-pack", "over-size-limit", "pe-content", "pck-content"],
)
def test_commit_with_blocked_file_is_rejected_and_names_it(repo, path, data):
    commit("src/ok.py", b"x = 1\n")
    before = head()

    result = commit(path, data)

    assert result.returncode != 0
    assert path in result.stderr
    assert head() == before


def test_normal_source_commits_pass_including_first_commit(repo):
    first = commit("src/main.py", b"print(1)\n")
    assert first.returncode == 0, first.stderr

    second = commit("data/seeds.txt", b"ABCDEFGHJKLM\n" * 4000)
    assert second.returncode == 0, second.stderr

    at_limit = commit("data/at_limit.bin", bytes(SIZE_LIMIT))
    assert at_limit.returncode == 0, at_limit.stderr


def test_commit_range_reports_file_added_then_removed(repo):
    commit("src/ok.py", b"x = 1\n")
    start = head()
    commit("lib/sts2.dll", b"x", "--no-verify")
    run("git", "rm", "-q", "lib/sts2.dll")
    run("git", "commit", "-q", "-m", "删掉")
    commit("src/more.py", b"y = 2\n")

    flagged = run(sys.executable, str(SCRIPT), "--commits", f"{start}..HEAD")
    clean = run(sys.executable, str(SCRIPT), "--commits", start)

    assert flagged.returncode == 1
    assert "lib/sts2.dll" in flagged.stderr
    assert clean.returncode == 0, clean.stderr


def test_automatic_merge_bringing_blocked_file_is_rejected(repo):
    commit("src/ok.py", b"x = 1\n")
    run("git", "switch", "-q", "-c", "side")
    commit("game/data.pck", b"\x01", "--no-verify")
    run("git", "switch", "-q", "main")
    commit("src/main.py", b"y = 2\n")
    before = head()

    result = run("git", "merge", "-q", "--no-edit", "side")

    assert result.returncode != 0
    assert "game/data.pck" in result.stderr
    assert head() == before


def test_commit_range_reports_file_that_only_appears_in_merge(repo):
    commit("src/ok.py", b"x = 1\n")
    start = head()
    run("git", "switch", "-q", "-c", "side")
    commit("src/side.py", b"z = 3\n")
    run("git", "switch", "-q", "main")
    commit("src/main.py", b"y = 2\n")
    run("git", "merge", "-q", "--no-commit", "side")
    Path("game/data.pck").parent.mkdir()
    Path("game/data.pck").write_bytes(b"\x01")
    run("git", "add", "-f", "game/data.pck")
    run("git", "commit", "-q", "--no-verify", "-m", "合并")
    merge = head()

    result = run(sys.executable, str(SCRIPT), "--commits", f"{start}..HEAD")

    assert result.returncode == 1
    assert f"[{merge[:12]}] game/data.pck" in result.stderr
