using System.Runtime.CompilerServices;
using System.Runtime.Loader;

namespace NeowMind.Host;

/// <summary>
/// 入口。这里不碰任何游戏类型：程序集解析要先于第一个用到游戏类型的方法被编译，
/// 主程序集的哈希要先于加载它核对。
/// </summary>
internal static class Program
{
    public const string GameDirVariable = "NEOWMIND_GAME_DIR";

    private static int Main(string[] args)
    {
        try
        {
            string gameDir = Environment.GetEnvironmentVariable(GameDirVariable)
                ?? throw new HostFailure(ExitCode.Usage, $"把环境变量 {GameDirVariable} 设成固定版本副本的游戏目录。");
            GameIdentity.VerifyMainAssembly(gameDir);

            string dataDir = Path.Combine(gameDir, GameIdentity.DataDirName);
            AssemblyLoadContext.Default.Resolving += (context, name) =>
            {
                string path = Path.Combine(dataDir, name.Name + ".dll");
                return File.Exists(path) ? context.LoadFromAssemblyPath(path) : null;
            };
            return Run(gameDir, args);
        }
        catch (HostFailure failure)
        {
            Console.Error.WriteLine($"neowmind-host: {failure.Message}");
            return (int)failure.Code;
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"neowmind-host: 未预料的错误：{exception}");
            return (int)ExitCode.Unexpected;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int Run(string gameDir, string[] args) => Commands.Run(gameDir, args);
}
