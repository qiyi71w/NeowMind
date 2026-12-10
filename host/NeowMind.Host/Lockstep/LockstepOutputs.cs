namespace NeowMind.Host.Lockstep;

/// <summary>
/// 对拍重走的两个输出（宿主一侧的比对输入、帧哈希），在启动游戏之前就打开，一直开到写完。
/// 打开时不截断：先认打开的那个文件（设备号加 inode）是不是读过的记录里的某个文件（事件流、档案副本的各个文件），
/// 或者另一个输出打开的那个文件；是的话在写任何东西之前以用法错误拒绝，这次新建的输出删掉。都不是才截断成空的。
/// 认的是写入时实际打开的那个对象，所以路径里的符号链接、<c>..</c>、硬链接怎么绕都一样，打开之后目录项再变也不影响；
/// 两个还不存在的输出最终落到同一个文件（不区分大小写的目录里只差大小写的两个名字、指向另一个输出的悬空符号链接）也一样认得出。
/// 删的是新建出来的那个文件本身（按打开的句柄查到的路径），不是给的那个路径：经悬空符号链接新建的，删掉链接指向的文件，链接留着。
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
        (string Path, FileIdentity Id)[] inputs = record.Files.Select(static path => (path, FileIdentity.OfExisting(path))).ToArray();
        // 两个输出的路径先都认清，再打开任何一个：认不出的路径（例如空串）不会留下已经建好的另一个输出。
        var wanted = new List<(string Flag, string Output, string FullPath)>();
        foreach ((string flag, string? output) in (ReadOnlySpan<(string, string?)>)[("--capture-out", captureOut), ("--frames-out", framesOut)])
        {
            if (output == null)
            {
                continue;
            }
            try
            {
                wanted.Add((flag, output, Path.GetFullPath(output)));
            }
            catch (ArgumentException e)
            {
                throw new HostFailure(ExitCode.Usage, $"{flag} 不是一个能用的路径：{e.Message}");
            }
        }
        var opened = new List<(string Flag, string? CreatedPath, FileStream Stream, FileIdentity Id)>();
        try
        {
            foreach ((string flag, string output, string full) in wanted)
            {
                // 先只开已有的；没有（含悬空符号链接）才新建，记下新建的是哪个文件。
                bool existed = true;
                FileStream stream;
                try
                {
                    try
                    {
                        stream = new FileStream(full, FileMode.Open, FileAccess.Write, FileShare.Read);
                    }
                    catch (FileNotFoundException)
                    {
                        existed = false;
                        stream = new FileStream(full, FileMode.OpenOrCreate, FileAccess.Write, FileShare.Read);
                    }
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                    throw new HostFailure(ExitCode.Usage, $"{flag} 打不开：{e.Message}");
                }
                string? created = existed ? null : new FileInfo($"/proc/self/fd/{stream.SafeFileHandle.DangerousGetHandle()}").LinkTarget;
                opened.Add((flag, created, stream, default));
                FileIdentity id = FileIdentity.Of(stream.SafeFileHandle, output);
                opened[^1] = opened[^1] with { Id = id };
                foreach ((string input, FileIdentity inputId) in inputs)
                {
                    if (inputId == id)
                    {
                        throw new HostFailure(ExitCode.Usage, $"{flag} 和记录里的 {Path.GetRelativePath(recordDir, input)} 是同一个文件：写出去会盖掉要比的记录。");
                    }
                }
                foreach ((string other, _, _, FileIdentity otherId) in opened.SkipLast(1))
                {
                    if (otherId == id)
                    {
                        throw new HostFailure(ExitCode.Usage, $"{flag} 和 {other} 是同一个文件：后写的会盖掉先写的。");
                    }
                }
            }
        }
        catch (HostFailure)
        {
            foreach ((_, string? created, FileStream stream, _) in opened)
            {
                stream.Dispose();
                if (created != null)
                {
                    File.Delete(created);
                }
            }
            throw;
        }
        foreach ((_, _, FileStream stream, _) in opened)
        {
            stream.SetLength(0);
        }
        return new LockstepOutputs(
            opened.FirstOrDefault(static o => o.Flag == "--capture-out").Stream,
            opened.FirstOrDefault(static o => o.Flag == "--frames-out").Stream);
    }

    public void Dispose()
    {
        Capture?.Dispose();
        Frames?.Dispose();
    }
}
