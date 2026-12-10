namespace NeowMind.Host;

/// <summary>
/// 一条命令的输出文件，在写任何东西之前就打开，一直开到写完；它们不能盖掉这条命令要读的输入，也不能互相盖掉。
/// 打开时不截断：先认打开的那个文件（设备号加 inode）是不是某个输入，或者另一个输出打开的那个文件；
/// 是的话在写任何东西之前以用法错误拒绝，这次新建的输出删掉。都不是才截断成空的（设备、命名管道之类不是普通文件，不截断）。
/// 认的是写入时实际打开的那个对象，所以路径里的符号链接、<c>..</c>、硬链接怎么绕都一样，打开之后目录项再变也不影响；
/// 两个还不存在的输出最终落到同一个文件（不区分大小写的目录里只差大小写的两个名字、指向另一个输出的悬空符号链接）也一样认得出。
/// 删的是新建出来的那个文件本身（按打开的句柄查到的路径），不是给的那个路径：经悬空符号链接新建的，删掉链接指向的文件，链接留着。
/// </summary>
internal static class OutputFiles
{
    /// <param name="inputs">不能被盖掉的输入：错误信息里怎么称呼它，它的路径。都是已有的文件，认不出是哪一个就以用法错误拒绝。</param>
    /// <param name="outputs">各个输出的选项名和路径；路径是 null 的不开。</param>
    /// <param name="cannotOpen">输出打不开时报的错：给它选项名、给的路径和打开时的异常。</param>
    /// <returns>与 <paramref name="outputs" /> 一一对应、已截断的输出；没给路径的位置是 null。</returns>
    public static FileStream?[] Open(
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
        var opened = new List<(string Flag, string? CreatedPath, FileStream Stream, FileIdentity Id, bool Regular)>();
        try
        {
            foreach ((_, string flag, string output, string full) in wanted)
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
                opened.Add((flag, created, stream, default, false));
                FileIdentity id = FileIdentity.Of(stream.SafeFileHandle, output, out bool regular);
                opened[^1] = opened[^1] with { Id = id, Regular = regular };
                foreach ((string name, FileIdentity inputId) in inputIds)
                {
                    if (inputId == id)
                    {
                        throw new HostFailure(ExitCode.Usage, $"{flag} 和 {name} 是同一个文件：写出去会把它盖掉。");
                    }
                }
                foreach ((string other, _, _, FileIdentity otherId, _) in opened.SkipLast(1))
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
            foreach ((_, string? created, FileStream stream, _, _) in opened)
            {
                stream.Dispose();
                if (created != null)
                {
                    File.Delete(created);
                }
            }
            throw;
        }
        var streams = new FileStream?[outputs.Length];
        for (int i = 0; i < opened.Count; i++)
        {
            if (opened[i].Regular)
            {
                opened[i].Stream.SetLength(0);
            }
            streams[wanted[i].Index] = opened[i].Stream;
        }
        return streams;
    }
}
