using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using NeowMind.Host.Observation;
using NeowMind.Protocol;

namespace NeowMind.Host.Session;

/// <summary>动作来自连接另一头的客户端：发一帧，阻塞在读上等回答。计步的局里，回答带来的额度记到计步上。</summary>
internal sealed class ChannelDecisionSource(Channel channel, StepMeter? meter = null) : IDecisionSource
{
    private readonly byte[] _reply = new byte[Wire.ActionBytes];

    public int Choose(int step, ReadOnlySpan<byte> frame, IReadOnlyList<int> keptCandidates, DecisionPoint point)
    {
        channel.Send(MessageType.Step, frame);
        try
        {
            channel.Receive(MessageType.Action, _reply);
        }
        catch (InvalidDataException e)
        {
            throw new HostFailure(ExitCode.Protocol, $"第 {step} 步等动作时收到的消息不合协议：{e.Message}");
        }
        ActionReply reply = ActionReply.Read(_reply);
        if (reply.Step != step)
        {
            throw new HostFailure(ExitCode.Protocol, $"客户端回答的是第 {reply.Step} 步，宿主在等第 {step} 步。");
        }
        if ((uint)reply.Candidate >= (uint)keptCandidates.Count)
        {
            throw new HostFailure(ExitCode.Protocol, $"第 {step} 步客户端选了第 {reply.Candidate} 个候选动作，帧里只有 {keptCandidates.Count} 个。");
        }
        if (meter is { Metered: true })
        {
            meter.Grant(reply.Grant);
        }
        else if (reply.Grant != 0)
        {
            throw new HostFailure(ExitCode.Protocol, $"第 {step} 步的回答带了 {reply.Grant} 步额度，这一局不计步。");
        }
        return keptCandidates[reply.Candidate];
    }
}

/// <summary>
/// 动作来自一份对局记录。半截对局记录的各步走完之后，宿主要下一个决策（不论是问来源、自己走还是小游戏里点一格）时，
/// 以 <see cref="RecordEnd" /> 停下这一局。
/// </summary>
internal sealed class RecordDecisionSource(RecordedRun recorded) : IDecisionSource
{
    /// <summary>半截记录走完了、宿主要下一个决策时停下这一局用的故障；没走到这里时是 null。</summary>
    public HostFailure? RecordEnd { get; private set; }

    public int Choose(int step, ReadOnlySpan<byte> frame, IReadOnlyList<int> keptCandidates, DecisionPoint point)
    {
        StopAfterPartialRecord(step);
        if (step >= recorded.Choices.Count)
        {
            throw new HostFailure(ExitCode.ReplayMismatch, $"原记录只有 {recorded.Choices.Count} 步，重走到了第 {step} 步还没结束。");
        }
        int chosen = recorded.Choices[step];
        if (!keptCandidates.Contains(chosen))
        {
            throw new HostFailure(ExitCode.ReplayMismatch, $"第 {step} 步原记录选的是截断前的第 {chosen} 个候选动作，重走时帧里没有它。");
        }
        return chosen;
    }

    public void Auto(int step, ReadOnlySpan<byte> frame, DecisionPoint point) => StopAfterPartialRecord(step);

    public CrystalSphereMove CrystalSphere(int step, CrystalSphereMinigame game)
    {
        StopAfterPartialRecord(step);
        return CrystalSphereRule.Next(game);
    }

    private void StopAfterPartialRecord(int step)
    {
        if (recorded.Failure != null && step >= recorded.Choices.Count)
        {
            throw RecordEnd = new HostFailure(ExitCode.FailureNotReproduced, $"半截对局记录的 {recorded.Choices.Count} 步走完了，宿主要第 {step} 步的决策。");
        }
    }
}
