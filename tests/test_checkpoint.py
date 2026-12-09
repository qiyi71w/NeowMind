"""检查点文件这一层：学习端写出去的那一份读回来之后，学习端接着学的和没停过的一样，采样端按概率挑动作的随机数接着抽的
也一样；从检查点起的学习端进程手上的就是检查点里的状态。整套进程怎么停下、怎么接着训在 test_train.py，采样端什么时候
让学习端写在 test_sampler.py。
"""

import os
import threading
import zipfile
from multiprocessing import Pipe

import pytest
import torch

from neowmind.batch_slots import BatchSlot
from neowmind.candidate import METHOD_PREFERRED, CandidateSettings, draw_direction, draw_sign
from neowmind.checkpoint import KIND_RESUME, CheckpointError, checkpoint_name, clear_partial, read_checkpoint
from neowmind.learner import Learner, LearnerSettings
from neowmind.learner_process import read_weights_message, save_checkpoint, serve
from test_candidate import PREFERENCES, carrying, pairs_of
from test_learner import CANDIDATE_LIMIT, ENTITY_LIMIT, ROWS, SHUFFLE_SEED, learner_for, make_segments
from test_policy_network import network, tables


def request(directory, generator: torch.Generator, sequence: int = 1, preference: torch.Generator | None = None) -> dict:
    """采样端让学习端写检查点时交来的那一份。preference 是候选做法抽整局偏好用的随机数，对照组没有。"""
    return {
        "directory": str(directory),
        "name": checkpoint_name(sequence, KIND_RESUME),
        "pause": 0.0,
        "state": {
            "simulation_steps": 3_000_000,
            "training_seconds": 12.5,
            "stream": "stream",
            "training_seed_count": 7,
            "action_generator": {"device": generator.device.type, "state": bytes(generator.get_state().tolist())},
            "preference_generator": None if preference is None else bytes(preference.get_state().tolist()),
        },
        "identity": {},
    }


def same(a, b) -> bool:
    """两份状态逐项相同：张量逐位比，字典和列表逐项比。"""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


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


def test_a_preferred_run_restored_from_a_checkpoint_draws_the_same_preferences_and_keeps_its_pair_weight(tmp_path):
    settings = CandidateSettings(perturbation=0.5, pair_weight=0.01, pair_weight_target_ratio=0.3, pair_weight_rescale_at=3_100_000)

    def preferred() -> Learner:
        return Learner(
            network(), entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, shuffle_seed=SHUFFLE_SEED,
            settings=LearnerSettings(batch_decisions=ROWS), fp16=False, method=METHOD_PREFERRED, candidate=settings,
        )  # fmt: skip

    segments = carrying(make_segments(), 1, 2)
    straight = preferred()
    straight.learn(segments, 3_000_000, preferences=PREFERENCES, pairs=pairs_of(1, -1))
    straight.learn(segments, 3_100_000, preferences=PREFERENCES, pairs=pairs_of(1, 0))
    assert straight.pair_weight_scaled
    drawing = torch.Generator().manual_seed(3)
    draw_direction(drawing, 128)
    name = save_checkpoint(straight, request(tmp_path, torch.Generator(), preference=drawing))
    expected = [(draw_direction(drawing, 128), draw_sign(drawing)) for _ in range(3)]
    straight.learn(segments, 3_200_000, preferences=PREFERENCES, pairs=pairs_of(-1, 1))

    saved = read_checkpoint(tmp_path / name)["state"]
    assert saved["pair_weight"]["scaled"] and saved["pair_weight"]["value"] != 0.01
    restored = preferred()
    restored.load_state(saved)
    restored.learn(segments, 3_200_000, preferences=PREFERENCES, pairs=pairs_of(-1, 1))
    assert all(torch.equal(a, b) for a, b in zip(straight.network.parameters(), restored.network.parameters()))
    assert (restored.pair_weight, restored.pair_weight_scaled) == (straight.pair_weight, True)
    # 采样端抽整局偏好的随机数接着检查点里的状态抽，方向和正负都和没停过的一样。
    resumed = torch.Generator()
    resumed.set_state(saved["preference_generator"])
    assert all(torch.equal(draw_direction(resumed, 128), direction) and draw_sign(resumed) == sign for direction, sign in expected)


def test_a_learner_process_started_from_a_checkpoint_holds_exactly_the_state_written_into_it(tmp_path):
    # 学过一批、开着 fp16 的学习端：GradScaler 的状态不是空的，AdamW 的矩也有了。
    written = Learner(
        network(), entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, shuffle_seed=SHUFFLE_SEED,
        settings=LearnerSettings(batch_decisions=ROWS), fp16=True,
    )  # fmt: skip
    written.learn(make_segments(), simulation_steps=3_000_000)
    path = tmp_path / save_checkpoint(written, request(tmp_path, torch.Generator()))
    expected = read_checkpoint(path)["state"]
    assert expected["grad_scaler"]["_growth_tracker"] > 0 and expected["optimizer"]

    vocabulary, content_table = tables()
    step_bytes = len(make_segments()[0].decisions[0].payload)
    slots = [BatchSlot.create(f"nm-checkpoint-test-{os.getpid()}-{index}", ROWS, 1, step_bytes) for index in range(2)]
    ours, theirs = Pipe()
    # 别的流名：网络初始化和打乱的起点都和检查点里的不同，学习端进程手上的只能是从检查点读来的。
    start = {
        "stream": "another-stream", "device": "cpu", "network_size": "128x4", "vocabulary": vocabulary, "content_table": content_table,
        "entity_limit": ENTITY_LIMIT, "candidate_limit": CANDIDATE_LIMIT, "step_bytes": step_bytes, "hosts": 1, "fp16": True,
        "learner_delay": 0.0, "resume": str(path), "fork": False, "method": "control", "candidate": CandidateSettings().as_dict(),
        "learner_settings": LearnerSettings(batch_decisions=ROWS).__dict__, "slots": [slot.name for slot in slots],
    }  # fmt: skip
    thread = threading.Thread(target=serve, args=(theirs,), daemon=True)
    thread.start()
    try:
        ours.send(("init", start))
        assert ours.poll(60)
        kind, message = ours.recv()
        # 初始权重随带检查点里的折算量：采样端接着训的第一批就能给镜像对折算偏好长度。
        assert (kind, message) == ("weights", {"version": 0, "preference_scale": expected["preference_scale"]})
        # 发给采样端的初始权重就是检查点里的原始权重。
        assert same(read_weights_message(ours.recv_bytes()), expected["weights"])
        # 不学，马上再写一份：学习端这一侧的各项和读进来的一样。
        ours.send(("checkpoint", request(tmp_path, torch.Generator(), sequence=2)))
        assert ours.poll(60) and ours.recv() == ("checkpointed", {"name": checkpoint_name(2, KIND_RESUME)})
        again = read_checkpoint(tmp_path / checkpoint_name(2, KIND_RESUME))["state"]
        for key in ("weights", "averaged_weights", "optimizer", "grad_scaler", "shuffle_state", "preference_scale"):
            assert same(again[key], expected[key]), key
    finally:
        ours.send(("abort", None))
        thread.join(60)
        for slot in slots:
            slot.close(unlink=True)
    assert not thread.is_alive()
