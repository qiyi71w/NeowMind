"""检查点文件这一层：学习端写出去的那一份读回来之后，学习端接着学的和没停过的一样，采样端按概率挑动作的随机数接着抽的
也一样。整套进程怎么停下、怎么接着训在 test_train.py，采样端什么时候让学习端写在 test_sampler.py。
"""

import zipfile

import pytest
import torch

from neowmind.checkpoint import KIND_RESUME, CheckpointError, checkpoint_name, clear_partial, read_checkpoint
from neowmind.learner_process import save_checkpoint
from test_learner import learner_for, make_segments


def request(directory, generator: torch.Generator) -> dict:
    """采样端让学习端写检查点时交来的那一份。"""
    return {
        "directory": str(directory),
        "name": checkpoint_name(1, KIND_RESUME),
        "pause": 0.0,
        "state": {
            "simulation_steps": 3_000_000,
            "training_seconds": 12.5,
            "stream": "stream",
            "training_seed_count": 7,
            "action_generator": {"device": generator.device.type, "state": bytes(generator.get_state().tolist())},
        },
        "identity": {},
    }


def test_a_learner_restored_from_a_checkpoint_goes_on_exactly_like_one_that_never_stopped(tmp_path):
    earlier, later = make_segments(seed=0), make_segments(seed=1)
    straight = learner_for()
    straight.learn(earlier, simulation_steps=3_000_000)
    scale = straight.preference_scale
    name = save_checkpoint(straight, request(tmp_path, torch.Generator()))
    straight.learn(later, simulation_steps=3_100_000)

    # 另一个进程里新建的学习端：权重和打乱的起点都不同，全靠检查点带回来。
    restored = learner_for(shuffle_seed=99)
    with torch.no_grad():
        for parameter in restored.network.parameters():
            parameter.add_(0.5)
    restored.load_state(read_checkpoint(tmp_path / name)["state"])
    assert restored.preference_scale == scale is not None
    restored.learn(later, simulation_steps=3_100_000)

    assert all(torch.equal(a, b) for a, b in zip(straight.network.parameters(), restored.network.parameters()))
    averaged = restored.averaged_state()
    assert all(torch.equal(tensor, averaged[key]) for key, tensor in straight.averaged_state().items())
    assert torch.equal(straight.shuffle_state(), restored.shuffle_state())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="要显卡"))])
def test_the_state_of_the_action_generator_comes_back_from_a_checkpoint_as_it_was(tmp_path, device):
    probabilities = torch.rand(32, 16, device=device)
    generator = torch.Generator(device=device).manual_seed(5)
    torch.multinomial(probabilities, 1, generator=generator)
    name = save_checkpoint(learner_for(), request(tmp_path, generator))
    expected = [torch.multinomial(probabilities, 1, generator=generator) for _ in range(3)]

    saved = read_checkpoint(tmp_path / name)["state"]["action_generator"]
    restored = torch.Generator(device=device)
    restored.set_state(saved["state"])

    assert saved["device"] == device
    assert all(torch.equal(torch.multinomial(probabilities, 1, generator=restored), draw) for draw in expected)


def test_a_checkpoint_whose_tensor_data_was_damaged_on_disk_is_not_read(tmp_path):
    path = tmp_path / save_checkpoint(learner_for(), request(tmp_path, torch.Generator()))
    with zipfile.ZipFile(path) as archive:
        member = max(archive.infolist(), key=lambda info: info.file_size)
    # 改掉最大的那块张量数据中间的一个字节，文件的结构和长度都不变。
    data = bytearray(path.read_bytes())
    data[member.header_offset + member.file_size // 2 + 4096] ^= 0xFF
    path.write_bytes(data)

    with pytest.raises(CheckpointError):
        read_checkpoint(path)


def test_clearing_half_written_checkpoints_leaves_other_files_alone(tmp_path):
    half_written = tmp_path / (checkpoint_name(2, KIND_RESUME) + ".tmp")
    half_written.write_bytes(b"half")
    other = tmp_path / "archive-copy.tmp"
    other.write_bytes(b"someone else's")

    clear_partial(tmp_path)

    assert not half_written.exists()
    assert other.read_bytes() == b"someone else's"
