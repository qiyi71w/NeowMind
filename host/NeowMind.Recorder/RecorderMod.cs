using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Modding;

namespace NeowMind.Recorder;

/// <summary>
/// 游戏加载 mod 时调用的入口。
/// </summary>
/// <remarks>
/// 记录写到环境变量 <c>NEOWMIND_RECORD_DIR</c> 指的目录，由启动脚本给出。没设这个变量时什么都不做：
/// 不装挂钩、不写文件，游戏照常运行。
/// </remarks>
[ModInitializer(nameof(Init))]
public static class RecorderMod
{
    public const string RecordDirVariable = "NEOWMIND_RECORD_DIR";

    public static void Init()
    {
        string? recordDir = Environment.GetEnvironmentVariable(RecordDirVariable);
        if (string.IsNullOrEmpty(recordDir))
        {
            Log.Warn($"{Recorder.Tag} 没有设 {RecordDirVariable}，不记录");
            return;
        }
        try
        {
            Recorder.Start(recordDir);
        }
        catch (Exception e)
        {
            Log.Warn($"{Recorder.Tag} 没能开始记录：{e}");
        }
    }
}
