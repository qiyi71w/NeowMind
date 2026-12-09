"""学习端进程：等采样端交来满的批位，学一批，把新的原始权重和新的折算量 r 发回去。

它连到采样端的控制套接字，先收一条开工消息（网络档位、词表、内容表、帧的上限、学习端的定数、组别和候选做法的几个数、
两个批位的名字、从哪份检查点起），建好网络和学习端的状态，把初始权重发回去；之后每收到一个批位就学一批。采样端要
检查点时，把自己的状态和采样端交来的那几项写成一份检查点。停下时写检查点和权重文件再退出；中止时什么都不写。冻结
权重的试跑（预查、信号检查）不学：每收到一批只记下量，停下时只写信号检查按对存下的量。
进程结构写在 docs/training-design.md 的"训练程序的进程"一节，检查点写在"检查点"一节，试跑写在"候选做法"一节。
"""

from __future__ import annotations

import argparse
import copy
import io
import sys
import time
from dataclasses import asdict
from multiprocessing.connection import Client, Connection
from pathlib import Path

import torch

from neowmind.batch_slots import BatchSlot
from neowmind.candidate import PROBE_SIGNAL_CHECK, CandidateSettings
from neowmind.checkpoint import prune_resume_checkpoints, read_checkpoint, write_checkpoint
from neowmind.learner import Learner, LearnerSettings
from neowmind.network_inputs import build_static_inputs
from neowmind.policy_network import PolicyNetwork, save_weights
from neowmind.training_seeds import LEARNER_SHUFFLE_STRING, NETWORK_INIT_STRING, stream_seed

RAW_WEIGHTS_FILE = "weights.pt"
AVERAGED_WEIGHTS_FILE = "averaged_weights.pt"
SIGNAL_CHECK_FILE = "signal_check.pt"  # 信号检查按对存下的量，写在训练段的目录里


def weights_message(network: PolicyNetwork) -> bytes:
    """原始权重，发给采样端的那种写法：参数名到 CPU 上张量的字典，用 torch.save 写成字节。"""
    buffer = io.BytesIO()
    torch.save({name: tensor.detach().cpu() for name, tensor in network.state_dict().items()}, buffer)
    return buffer.getvalue()


def read_weights_message(data: bytes) -> dict[str, torch.Tensor]:
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def save_checkpoint(learner: Learner, request: dict) -> str:
    """写一份检查点：学习端这一刻的状态，加采样端在同一个批的边界上交来的累计模拟步、累计训练时间、流名、训练种子的
    计数、按概率挑动作和抽整局偏好用的两份随机数状态，以及身份项。返回文件名。"""
    state = {**learner.state(), **request["state"]}
    generator = state["action_generator"]
    state["action_generator"] = {"device": generator["device"], "state": torch.frombuffer(bytearray(generator["state"]), dtype=torch.uint8)}
    if state["preference_generator"] is not None:
        state["preference_generator"] = torch.frombuffer(bytearray(state["preference_generator"]), dtype=torch.uint8)
    directory = Path(request["directory"])
    write_checkpoint(directory, request["name"], {"state": state, "identity": request["identity"]}, pause=request["pause"])
    prune_resume_checkpoints(directory)
    return request["name"]


def serve(connection: Connection) -> None:
    """学习端的主循环。connection 是到采样端的控制连接。"""
    kind, start = connection.recv()
    if kind == "abort":
        # 还没开打就停了。
        return
    if kind != "init":
        raise RuntimeError(f"学习端等的是开工消息，收到的是 {kind!r}")
    device = torch.device(start["device"])
    static = build_static_inputs(start["vocabulary"], start["content_table"])
    # 网络初始化只由流名定：先在 CPU 上按固定的随机数建好，再搬到显卡。
    torch.manual_seed(stream_seed(NETWORK_INIT_STRING, start["stream"]))
    network = PolicyNetwork(start["network_size"], static).to(device)
    settings = LearnerSettings(**start["learner_settings"])
    learner = Learner(
        network,
        entity_limit=start["entity_limit"],
        candidate_limit=start["candidate_limit"],
        shuffle_seed=stream_seed(LEARNER_SHUFFLE_STRING, start["stream"]),
        settings=settings,
        fp16=start["fp16"],
        method=start["method"],
        candidate=CandidateSettings.from_dict(start["candidate"]),
    )
    probe = learner.candidate.probe
    if start["resume"] is not None:
        # 从检查点起：权重、优化器、滑动平均、打乱用的随机数和折算量都换成检查点里的；分出另一次运行时整局回报那一项的
        # 权重照这次的设置从起始值起。
        learner.load_state(read_checkpoint(Path(start["resume"]))["state"], fork=start["fork"])
    slots = [BatchSlot.attach(name, settings.batch_decisions, start["hosts"], start["step_bytes"]) for name in start["slots"]]
    delay = start["learner_delay"]
    connection.send(("weights", {"version": 0, "preference_scale": learner.preference_scale}))
    connection.send_bytes(weights_message(network))
    try:
        while True:
            kind, message = connection.recv()
            if kind == "learn":
                started = time.monotonic()
                segments = slots[message["slot"]].segments(message["rows"])
                extras = {"preferences": message.get("preferences"), "pairs": message.get("pairs", ())}
                if probe is not None:
                    # 冻结权重的试跑：不学，权重不变，不发回去。
                    report = learner.observe(segments, **extras)
                    del segments
                    connection.send(
                        ("observed", {"slot": message["slot"], "batch": message["batch"], "report": report, "seconds": time.monotonic() - started})
                    )
                    continue
                report = learner.learn(segments, message["simulation_steps"], **extras)
                # 片段里的帧指着共享内存；交回批位之前放掉。
                del segments
                if delay:
                    time.sleep(delay)
                connection.send(
                    (
                        "learned",
                        {
                            "slot": message["slot"],
                            "batch": message["batch"],
                            "version": learner.batches,
                            "report": asdict(report),
                            "seconds": time.monotonic() - started,
                        },
                    )
                )
                connection.send_bytes(weights_message(network))
            elif kind == "checkpoint":
                name = save_checkpoint(learner, message)
                connection.send(("checkpointed", {"name": name}))
            elif kind == "stop":
                if message["checkpoint"] is None:
                    # 冻结权重的试跑停下：不写检查点和权重文件；信号检查写下按对存下的量。
                    if probe == PROBE_SIGNAL_CHECK:
                        torch.save(learner.signal_check_result(), Path(message["directory"]) / SIGNAL_CHECK_FILE)
                    connection.send(("stopped", {"batches": learner.batches, "checkpoint": None}))
                    return
                # 正常停下：写检查点，再把这一刻的原始权重和滑动平均权重各写一份权重文件。
                name = save_checkpoint(learner, message["checkpoint"])
                directory = Path(message["directory"])
                save_weights(network, directory / RAW_WEIGHTS_FILE)
                averaged = copy.deepcopy(network)
                averaged.load_state_dict(learner.averaged_state())
                save_weights(averaged, directory / AVERAGED_WEIGHTS_FILE)
                connection.send(("stopped", {"batches": learner.batches, "checkpoint": name}))
                return
            elif kind == "abort":
                return
            else:
                raise RuntimeError(f"学习端不认得消息 {kind!r}")
    finally:
        for slot in slots:
            slot.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="学习端进程，由主控起")
    parser.add_argument("--control", required=True, help="采样端的控制套接字")
    arguments = parser.parse_args(argv)
    torch.set_num_threads(1)
    with Client(arguments.control, family="AF_UNIX") as connection:
        connection.send(("hello", "learner"))
        serve(connection)
    return 0


if __name__ == "__main__":
    sys.exit(main())
