namespace NeowMind.Host.Lockstep;

/// <summary>
/// 对拍重走的两个输出（宿主一侧的比对输入、帧哈希），在启动游戏之前就打开，一直开到写完。
/// 它们不能是读过的记录里的某个文件（事件流、档案副本的各个文件），也不能是同一个文件；怎么认见 <see cref="OutputFiles" />。
/// </summary>
internal sealed class LockstepOutputs : IDisposable
{
    private LockstepOutputs(FileStream? capture, FileStream? frames)
    {
        Capture = capture;
        Frames = frames;
    }

    public FileStream? Capture { get; }

    public FileStream? Frames { get; }

    public static LockstepOutputs Open(string recordDir, LockstepRecord record, string? captureOut, string? framesOut)
    {
        OutputFile?[] opened = OutputFiles.Open(
            record.Files.Select(path => ($"记录里的 {Path.GetRelativePath(recordDir, path)}", path)),
            [("--capture-out", captureOut), ("--frames-out", framesOut)],
            static (flag, _, e) => new HostFailure(ExitCode.Usage, $"{flag} 打不开：{e.Message}"));
        return new LockstepOutputs(opened[0]?.Truncate(), opened[1]?.Truncate());
    }

    public void Dispose()
    {
        Capture?.Dispose();
        Frames?.Dispose();
    }
}
