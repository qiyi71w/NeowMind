using NeowMind.Protocol;

namespace NeowMind.Host.Session;

/// <summary>
/// 计步的局里宿主一侧的额度和完成记录。每个模拟步（客户端选的、宿主自己走的、Crystal Sphere 小游戏里的点击）执行之前
/// 用掉一步额度并登记在途，原版动作完成之后、下一个动作之前记下完成。两处都当场写进计步账本，宿主被杀之后客户端照样读得到。
/// 额度用完时停在动作之前：给客户端发一份完成回执，阻塞在读上等额度。宿主不知道额度的总量和目标，只知道自己手上还有几步。
/// </summary>
/// <param name="channel">与客户端的连接。</param>
/// <param name="ledger">计步账本。没给时不能打计步的局。</param>
internal sealed class StepMeter(Channel channel, StepLedger? ledger)
{
    private readonly byte[] _receipt = new byte[Wire.ReceiptBytes];
    private readonly byte[] _quota = new byte[Wire.QuotaBytes];
    private StepLedgerState _state;

    /// <summary>当前这一局计不计步。</summary>
    public bool Metered { get; private set; }

    private long Balance => _state.Granted - _state.Registered;

    /// <summary>开一局。训练段编号是 0 的局不计步；计步的局要有账本，一次启动只属于一个训练段、只用一个启动编号。</summary>
    public void BeginRun(StartRun start)
    {
        Metered = start.SegmentId != 0;
        if (!Metered)
        {
            if (start.Grant != 0 || start.LaunchId != 0)
            {
                throw new HostFailure(ExitCode.Protocol, "开局消息的训练段编号是 0（不计步），却带了额度或启动编号。");
            }
            return;
        }
        if (ledger == null)
        {
            throw new HostFailure(ExitCode.Protocol, "开局消息要求计步，宿主启动时没有给 --ledger。");
        }
        if (_state.SegmentId != 0 && (_state.SegmentId != start.SegmentId || _state.LaunchId != start.LaunchId))
        {
            throw new HostFailure(
                ExitCode.Protocol,
                $"这次启动已经记在训练段 {_state.SegmentId}、启动编号 {_state.LaunchId} 上，开局消息给的是 {start.SegmentId} 和 {start.LaunchId}。");
        }
        _state = _state with { SegmentId = start.SegmentId, LaunchId = start.LaunchId, RunId = start.RunId, RunCompleted = 0, RunRegistered = 0 };
        Grant(start.Grant);
        ledger.Write(_state);
    }

    /// <summary>收到一份额度。写进账本的时机是紧接着的那一次登记或开局。</summary>
    public void Grant(int count)
    {
        if (count < 0)
        {
            throw new HostFailure(ExitCode.Protocol, $"额度不能是负数，收到的是 {count}。");
        }
        _state = _state with { Granted = _state.Granted + count };
    }

    /// <summary>
    /// 执行一个动作之前：用掉一步额度，登记在途。手上没有额度时，<paramref name="waitForQuota" /> 为真就发完成回执、等额度
    /// （宿主自己走的步和小游戏里的点击）；为假就是客户端回了动作却没有给够额度，按协议错误处理。
    /// </summary>
    public void Register(bool waitForQuota)
    {
        if (!Metered)
        {
            return;
        }
        if (_state.InFlight)
        {
            throw new HostFailure(ExitCode.Unexpected, "上一个动作还没有记下完成，就要登记下一个。");
        }
        while (Balance == 0)
        {
            if (!waitForQuota)
            {
                throw new HostFailure(ExitCode.Protocol, "客户端回了动作，却没有给这一步的额度。");
            }
            // 额度是随消息到的，还没写进账本的那部分先写下，再停下来等。
            ledger!.Write(_state);
            new Receipt(_state.SegmentId, _state.LaunchId, _state.RunId, _state.RunCompleted, QuotaLeft: 0).Write(_receipt);
            try
            {
                channel.Send(MessageType.Receipt, _receipt);
                channel.Receive(MessageType.Quota, _quota);
            }
            catch (InvalidDataException e)
            {
                throw new HostFailure(ExitCode.Protocol, $"等额度时收到的消息不合协议：{e.Message}");
            }
            catch (Exception e) when (e is IOException or System.Net.Sockets.SocketException)
            {
                throw new HostFailure(ExitCode.Protocol, $"等额度时与客户端的连接出错：{e.Message}");
            }
            int grant = QuotaGrant.Read(_quota).Grant;
            if (grant <= 0)
            {
                throw new HostFailure(ExitCode.Protocol, $"额度消息要给正数，收到的是 {grant}。");
            }
            Grant(grant);
        }
        _state = _state with { InFlight = true, Registered = _state.Registered + 1, RunRegistered = _state.RunRegistered + 1 };
        ledger!.Write(_state);
    }

    /// <summary>原版动作完成之后、下一个动作之前：记下这一局的完成步序。没有在途的动作时什么都不做。</summary>
    public void Complete()
    {
        if (!Metered || !_state.InFlight)
        {
            return;
        }
        _state = _state with { InFlight = false, Completed = _state.Completed + 1, RunCompleted = _state.RunCompleted + 1 };
        ledger!.Write(_state);
    }
}
