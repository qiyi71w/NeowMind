import shutil
from pathlib import Path

import pytest

from neowmind.retention import ARCHIVE_VARIABLE, BACKUP_VARIABLE, LOCKSTEP_VARIABLE, WORKING_DISKS_VARIABLE
from qualified import Qualified, build


@pytest.fixture(autouse=True)
def no_local_storage(monkeypatch):
    """测试起的训练程序不碰本机设的存档、备份和对拍记录的目录；要用的测试自己给临时目录。"""
    for name in (ARCHIVE_VARIABLE, BACKUP_VARIABLE, LOCKSTEP_VARIABLE, WORKING_DISKS_VARIABLE):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def qualified(tmp_path_factory) -> Qualified:
    """资格检查点和它上面当前环境钥匙（每组 4 局、单局步数上限 20,000）的通过记录。"""
    return build(tmp_path_factory.mktemp("qualified"))


@pytest.fixture(scope="session")
def short_run_records(qualified: Qualified, tmp_path_factory) -> Path:
    """另一个记录目录：上面那条通过记录，加上同一份资格检查点上单局步数上限改成 9 的那把钥匙的通过记录。"""
    directory = tmp_path_factory.mktemp("short-runs")
    shutil.copytree(qualified.records, directory / "records")
    done = qualified.qualify(directory / "records", directory / "work", "--step-limit", "9")
    assert done.returncode == 0, done.stderr
    return directory / "records"
