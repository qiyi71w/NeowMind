namespace NeowMind.Host;

/// <summary>宿主进程的退出码。0 以外都是错误。</summary>
internal enum ExitCode
{
    Ok = 0,

    /// <summary>没归到下面任何一类的错误。</summary>
    Unexpected = 1,

    /// <summary>命令行或环境变量不对。</summary>
    Usage = 2,

    /// <summary>调到了没有真实现的引擎入口。</summary>
    EngineCall = 3,

    /// <summary>主程序集的哈希与宿主认的版本不符。</summary>
    GameMismatch = 4,

    /// <summary>找不到游戏文件。</summary>
    GameNotFound = 5,

    /// <summary>固定档案的哈希不符，或游戏没能载入它。</summary>
    Profile = 6,

    /// <summary>对端发来的消息不合协议，或连接断了。</summary>
    Protocol = 7,

    /// <summary>基本记录、唯一的候选动作或两个完整的候选动作装不进帧。</summary>
    FrameCapacity = 8,

    /// <summary>游戏逻辑没有走到下一个决策点，或游戏自己记了错误。</summary>
    GameStalled = 9,

    /// <summary>按对局记录重走时，结果与记录不同。</summary>
    ReplayMismatch = 10,

    /// <summary>对拍记录不能拿来重走：与宿主加载的不是同一份游戏，或者记录本身不完整。</summary>
    LockstepRecord = 11,

    /// <summary>置换检查不通过：打乱抽牌堆、改写随机流之后观测变了。</summary>
    PermutationMismatch = 12,

    /// <summary>按半截对局记录重走，没有重现记录末尾的故障：走到要下一个决策还没出错，或者这一局正常结束了。</summary>
    FailureNotReproduced = 13,
}

/// <summary>让宿主带着指定退出码结束的错误。消息写到标准错误。</summary>
internal sealed class HostFailure(ExitCode code, string message) : Exception(message)
{
    public ExitCode Code { get; } = code;
}
