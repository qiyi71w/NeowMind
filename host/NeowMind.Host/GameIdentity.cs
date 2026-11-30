using System.Security.Cryptography;

namespace NeowMind.Host;

/// <summary>
/// 宿主认的那一份游戏：版本号、Steam buildid 和主程序集的 SHA-256。
/// 主程序集的哈希不符时宿主不启动（见 <see cref="VerifyMainAssembly" />）。
/// </summary>
internal static class GameIdentity
{
    public const string Version = "v0.111.1";

    public const string SteamBuildId = "26655341";

    public const string MainAssemblySha256 = "3fb1fa1bf0249087b706a5d0f062a60579e2f5b08df4ee477ddd6f2607f654d5";

    public const string DataDirName = "data_sts2_windows_x86_64";

    public const string MainAssemblyFile = "sts2.dll";

    public const string PackFile = "SlayTheSpire2.pck";

    /// <summary>核对主程序集的哈希。不符时抛 <see cref="HostFailure" />，消息里带期望值和实际值。</summary>
    public static void VerifyMainAssembly(string gameDir)
    {
        string path = Path.Combine(gameDir, DataDirName, MainAssemblyFile);
        if (!File.Exists(path))
        {
            throw new HostFailure(ExitCode.GameNotFound, $"找不到主程序集：{path}");
        }
        string actual;
        using (FileStream stream = File.OpenRead(path))
        {
            actual = Convert.ToHexStringLower(SHA256.HashData(stream));
        }
        if (actual != MainAssemblySha256)
        {
            throw new HostFailure(
                ExitCode.GameMismatch,
                $"主程序集的 SHA-256 与宿主认的 {Version} 不符，拒绝启动。\n  期望 {MainAssemblySha256}\n  实际 {actual}\n  文件 {path}");
        }
    }
}
