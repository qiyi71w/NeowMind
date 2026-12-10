namespace NeowMind.Host;

/// <summary>
/// 一条命令的输出文件，在写任何东西之前就打开，一直开到写完；它们不能盖掉这条命令要读的输入，也不能互相盖掉。
/// 打开时不截断：先认打开的那个文件（设备号加 inode）是不是某个输入，或者另一个输出打开的那个文件；
/// 是的话在写任何东西之前以用法错误拒绝，这次新建的输出删掉。都不是才交给命令，由命令决定什么时候清空了写（<see cref="OutputFile.Truncate" />）。
/// 认的是写入时实际打开的那个对象，所以路径里的符号链接、<c>..</c>、硬链接怎么绕都一样，打开之后目录项再变也不影响；
/// 两个还不存在的输出最终落到同一个文件（不区分大小写的目录里只差大小写的两个名字、指向另一个输出的悬空符号链接）也一样认得出。
/// 删的是新建出来的那个文件本身（按打开的句柄查到的路径），不是给的那个路径：经悬空符号链接新建的，删掉链接指向的文件，链接留着。
/// </summary>
internal static class OutputFiles
{
    /// <param name="inputs">不能被盖掉的输入：错误信息里怎么称呼它，它的路径。都是已有的文件，认不出是哪一个就以用法错误拒绝。</param>
    /// <param name="outputs">各个输出的选项名和路径；路径是 null 的不开。</param>
    /// <param name="cannotOpen">输出打不开时报的错：给它选项名、给的路径和打开时的异常。</param>
    /// <returns>与 <paramref name="outputs" /> 一一对应、核对过还没截断的输出；没给路径的位置是 null。</returns>
    public static OutputFile?[] Open(
        IEnumerable<(string Name, string Path)> inputs,
        ReadOnlySpan<(string Flag, string? Path)> outputs,
        Func<string, string, Exception, HostFailure> cannotOpen)
    {
        (string Name, FileIdentity Id)[] inputIds = inputs.Select(static input => (input.Name, FileIdentity.OfExisting(input.Path))).ToArray();
        // 各个输出的路径先都认清，再打开任何一个：认不出的路径（例如空串）不会留下已经建好的另一个输出。
        var wanted = new List<(int Index, string Flag, string Output, string FullPath)>();
        for (int index = 0; index < outputs.Length; index++)
        {
            (string flag, string? output) = outputs[index];
            if (output == null)
            {
                continue;
            }
            try
            {
                wanted.Add((index, flag, output, Path.GetFullPath(output)));
            }
            catch (ArgumentException e)
            {
                throw new HostFailure(ExitCode.Usage, $"{flag} 不是一个能用的路径：{e.Message}");
            }
        }
        var files = new OutputFile?[outputs.Length];
        var opened = new List<(string Flag, OutputFile File, FileIdentity Id)>();
        try
        {
            foreach ((int index, string flag, string output, string full) in wanted)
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
                    throw cannotOpen(flag, output, e);
                }
                string? created = existed ? null : new FileInfo($"/proc/self/fd/{stream.SafeFileHandle.DangerousGetHandle()}").LinkTarget;
                OutputFile file = new(stream, created);
                opened.Add((flag, file, default));
                FileIdentity id = FileIdentity.Of(stream.SafeFileHandle, output, out bool regular);
                file.Regular = regular;
                opened[^1] = opened[^1] with { Id = id };
                foreach ((string name, FileIdentity inputId) in inputIds)
                {
                    if (inputId == id)
                    {
                        throw new HostFailure(ExitCode.Usage, $"{flag} 和 {name} 是同一个文件：写出去会把它盖掉。");
                    }
                }
                foreach ((string other, _, FileIdentity otherId) in opened.SkipLast(1))
                {
                    if (otherId == id)
                    {
                        throw new HostFailure(ExitCode.Usage, $"{flag} 和 {other} 是同一个文件：后写的会盖掉先写的。");
                    }
                }
                files[index] = file;
            }
        }
        catch (HostFailure)
        {
            foreach ((_, OutputFile file, _) in opened)
            {
                file.Dispose();
            }
            throw;
        }
        return files;
    }
}

/// <summary>
/// 一个核对过、还没写的输出。<see cref="Truncate" /> 之前关掉它（命令中途失败），原有的文件一个字节不动，这次新建的删掉；
/// 清空之后它就是写出的输出，关掉时留着。
/// </summary>
internal sealed class OutputFile(FileStream stream, string? createdPath) : IDisposable
{
    private string? _createdPath = createdPath;

    /// <summary>是不是普通文件；设备、命名管道之类不截断。</summary>
    internal bool Regular { private get; set; }

    /// <summary>清空成空的，交出来写。</summary>
    public FileStream Truncate()
    {
        if (Regular)
        {
            stream.SetLength(0);
        }
        _createdPath = null;
        return stream;
    }

    public void Dispose()
    {
        stream.Dispose();
        if (_createdPath != null)
        {
            File.Delete(_createdPath);
        }
    }
}
