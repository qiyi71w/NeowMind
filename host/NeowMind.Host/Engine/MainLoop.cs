using System.Collections.Concurrent;

namespace NeowMind.Host.Engine;

/// <summary>
/// 单线程同步上下文。游戏的异步代码假定续体在引擎的主线程上执行，引擎每帧抽一次队列；
/// 这里由宿主自己抽：续体按投递顺序在宿主线程上逐个执行。
/// </summary>
internal sealed class MainLoop : SynchronizationContext
{
    /// <summary>队列空着、等的条件又没成立时，最多等这么久；再没有续体来就算游戏逻辑卡住了。</summary>
    private static readonly TimeSpan StallTimeout = TimeSpan.FromSeconds(30);

    private readonly BlockingCollection<(SendOrPostCallback Callback, object? State)> _queue = new();
    private readonly Queue<TaskCompletionSource> _idle = new();
    private readonly int _ownerThread = Environment.CurrentManagedThreadId;

    public override void Post(SendOrPostCallback d, object? state)
    {
        _queue.Add((d, state));
    }

    public override void Send(SendOrPostCallback d, object? state)
    {
        if (Environment.CurrentManagedThreadId != _ownerThread)
        {
            throw new NotSupportedException("宿主不支持跨线程的同步投递。");
        }
        d(state);
    }

    public override SynchronizationContext CreateCopy() => this;

    /// <summary>
    /// 等到队列里再没有别的续体：实机上玩家在界面上做选择时，游戏已经把能做的都做完了。
    /// 一次等一个，按调用的先后。
    /// </summary>
    public Task WhenIdle()
    {
        TaskCompletionSource idle = new();
        _idle.Enqueue(idle);
        return idle.Task;
    }

    /// <summary>执行队列里现有的续体，不等待；队列空了再放行一个在等空闲的。</summary>
    public void Drain()
    {
        while (true)
        {
            if (_queue.TryTake(out (SendOrPostCallback Callback, object? State) item))
            {
                item.Callback(item.State);
            }
            else if (_idle.TryDequeue(out TaskCompletionSource? idle))
            {
                idle.SetResult();
            }
            else
            {
                return;
            }
        }
    }

    /// <summary>
    /// 抽队列，直到队列空了并且 <paramref name="condition" /> 成立。
    /// 队列空着而条件一直不成立时阻塞等新的续体，不轮询；等过 <see cref="StallTimeout" /> 就报游戏逻辑卡住。
    /// </summary>
    public void RunUntil(Func<bool> condition, string waitingFor)
    {
        while (true)
        {
            Drain();
            if (condition())
            {
                return;
            }
            if (!_queue.TryTake(out (SendOrPostCallback Callback, object? State) item, StallTimeout))
            {
                throw new HostFailure(ExitCode.GameStalled, $"游戏逻辑卡住了：等 {waitingFor}，{StallTimeout.TotalSeconds:0} 秒内没有新的续体。");
            }
            item.Callback(item.State);
        }
    }

    /// <summary>抽队列直到任务结束，并把任务里的异常抛出来。</summary>
    public void Run(Task task, string waitingFor)
    {
        RunUntil(() => task.IsCompleted, waitingFor);
        task.GetAwaiter().GetResult();
    }
}
