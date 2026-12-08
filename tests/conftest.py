import pytest

from neowmind.retention import ARCHIVE_VARIABLE, BACKUP_VARIABLE, LOCKSTEP_VARIABLE, WORKING_DISKS_VARIABLE


@pytest.fixture(autouse=True)
def no_local_storage(monkeypatch):
    """测试起的训练程序不碰本机设的存档、备份和对拍记录的目录；要用的测试自己给临时目录。"""
    for name in (ARCHIVE_VARIABLE, BACKUP_VARIABLE, LOCKSTEP_VARIABLE, WORKING_DISKS_VARIABLE):
        monkeypatch.delenv(name, raising=False)
