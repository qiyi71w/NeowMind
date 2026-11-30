namespace NeowMind.Host.Engine;

/// <summary>
/// 调到没有真实现的引擎入口时的出口：写明是哪一个、从哪里调来的，然后以错误码结束进程。
/// 不返回默认值——引擎一侧的返回槽没有初始化，调用方拿到的会是栈上的垃圾。
/// </summary>
internal static class EngineFault
{
    public static void Exit(string entryPoint)
    {
        Console.Error.WriteLine($"neowmind-host: 调到了没有真实现的引擎入口 {entryPoint}，进程退出。");
        Console.Error.WriteLine(Environment.StackTrace);
        Console.Error.Flush();
        Environment.Exit((int)ExitCode.EngineCall);
    }
}
