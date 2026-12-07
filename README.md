[English](README.en.md)

# NeowMind

NeowMind 为《Slay the Spire 2》自研强化学习智能体：一个不带界面的宿主进程加载使用者本机的原版游戏，训练程序用 PyTorch 训练，评测协议和实验设计在正式训练开始之前公开。

项目还在起步阶段。仓库里现在有项目用语（`GLOSSARY.md`）、设计决定（`docs/adr/`）、公开边界的检查工具，以及无界面宿主：客户端经协议驱动宿主打完整局（三幕到通关，或中途死亡、到了步数上限），留下的对局记录可以在新进程里逐字节重走，观测通过置换检查。宿主的设计见 [`docs/host-design.md`](docs/host-design.md)。实机对拍用的记录 mod 也在仓库里：它装进实机、只读不写，记下一局的过程和各时点的规则状态，见 [`docs/recorder.md`](docs/recorder.md)。宿主照这些记录重走同一局，与实机逐点比规则状态；一条命令重比存下的全部记录，留下绑定源码和程序集的通过记录和覆盖报告，见 `docs/host-design.md` 的"实机对拍"一节。

训练程序一侧现在能跑通训练：一条命令起主控、采样端、学习端和一组无界面宿主，用对照组做法训练，累计模拟步走到给定的目标时恰好停下。网络从宿主发来的帧算出每个候选动作的分数和价值头的 8 个输出；采样端攒批走编译过的前向、按概率选动作，把网络决策一批一批交给学习端；学习端按奖励表算奖励，沿两条链算优势和价值头的学习目标，用 PPO 走完一批的权重更新，并更新滑动平均权重。训练量按模拟步计，宿主崩溃或被杀不会让步数算错。训练随时可以停下，同一条命令再执行一次就从最新的检查点接着训；训练当中距上一份检查点过了 10 分钟，就在下一个批的边界上写一份续训检查点，累计训练时间每过一个整小时的那一份留作里程碑检查点，意外中断后回到上一份完整的检查点。评测还没有做。输入怎么变换、网络长什么样、学习端怎么更新、几个进程怎么并行和计步、检查点里存什么，见 [`docs/training-design.md`](docs/training-design.md)。

## 与 Mega Crit 的关系

本项目与 Mega Crit 没有关联，也没有得到 Mega Crit 的认可或背书。《Slay the Spire 2》是 Mega Crit 的作品。

运行本项目需要自备游戏：[Steam 商店页](https://store.steampowered.com/app/2868840/Slay_the_Spire_2/)。仓库不含游戏文件、反编译代码、美术、音频和游戏文本，也不发布编译好的宿主或 mod。

## 许可

源码按 MIT 许可放出，见 [`LICENSE`](LICENSE)。本项目发布的权重、评测结果、对局记录和曲线数字同样按 MIT 许可放出。

源码、配置、结果和发布物里出现的卡牌编号属于 Mega Crit，不在 MIT 许可范围内。

## 开发

训练程序一侧用 Python 3.14 和 [uv](https://docs.astral.sh/uv/)，测试命令是 `uv run pytest`。

宿主一侧用 .NET，SDK 版本钉在 `host/global.json`。在 `host/` 目录下执行 `dotnet build NeowMind.Host -c Release` 构建，`dotnet test NeowMind.Host.Tests -c Release` 测试。两者都要先把环境变量 `NEOWMIND_GAME_DIR` 设成本机一份 `v0.111.1` 游戏副本的游戏目录；宿主只认主程序集哈希相符的那一份，哈希不符时拒绝启动。

提交前检查拦下程序集、资源包和超过 2 MiB 的文件，克隆后在仓库根目录执行 `git config core.hooksPath .githooks` 启用。规则写在 `tools/check_public_boundary.py` 里；它只认文件类型和大小，是否混进游戏内容要在推送前人工核对。
