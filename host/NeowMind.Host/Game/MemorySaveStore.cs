using System.Text;
using MegaCrit.Sts2.Core.Saves;

namespace NeowMind.Host.Game;

/// <summary>
/// 宿主交给游戏存档管理器的文件存储：全在内存里，不碰磁盘。
/// 每局开局前由 <see cref="Reset" /> 换回固定档案的那几个文件，上一局留下的存档随之丢掉。
/// </summary>
internal sealed class MemorySaveStore : ISaveStore
{
    private static readonly DateTimeOffset FixedTime = DateTimeOffset.UnixEpoch;

    private readonly Dictionary<string, string> _files = new(StringComparer.Ordinal);
    private readonly Dictionary<string, DateTimeOffset> _times = new(StringComparer.Ordinal);

    /// <summary>丢掉全部文件，换成 <paramref name="files" />（路径到内容）。</summary>
    public void Reset(IReadOnlyDictionary<string, string> files)
    {
        _files.Clear();
        _times.Clear();
        foreach ((string path, string content) in files)
        {
            _files[Normalize(path)] = content;
        }
    }

    public string? ReadFile(string path) => _files.GetValueOrDefault(Normalize(path));

    public Task<string?> ReadFileAsync(string path) => Task.FromResult(ReadFile(path));

    public void WriteFile(string path, string content)
    {
        _files[Normalize(path)] = content;
    }

    public void WriteFile(string path, byte[] content) => WriteFile(path, Encoding.UTF8.GetString(content));

    public Task WriteFileAsync(string path, string content)
    {
        WriteFile(path, content);
        return Task.CompletedTask;
    }

    public Task WriteFileAsync(string path, byte[] content)
    {
        WriteFile(path, content);
        return Task.CompletedTask;
    }

    public bool FileExists(string path) => _files.ContainsKey(Normalize(path));

    public bool DirectoryExists(string path) => true;

    public void DeleteFile(string path)
    {
        string key = Normalize(path);
        _files.Remove(key);
        _times.Remove(key);
    }

    public void RenameFile(string sourcePath, string destinationPath)
    {
        string source = Normalize(sourcePath);
        if (_files.Remove(source, out string? content))
        {
            string destination = Normalize(destinationPath);
            _files[destination] = content;
            if (_times.Remove(source, out DateTimeOffset time))
            {
                _times[destination] = time;
            }
        }
    }

    public string[] GetFilesInDirectory(string directoryPath)
    {
        string prefix = DirectoryPrefix(directoryPath);
        return _files.Keys
            .Where(path => path.StartsWith(prefix, StringComparison.Ordinal) && path.IndexOf('/', prefix.Length) < 0)
            .Select(path => path[prefix.Length..])
            .Order(StringComparer.Ordinal)
            .ToArray();
    }

    public string[] GetDirectoriesInDirectory(string directoryPath)
    {
        string prefix = DirectoryPrefix(directoryPath);
        return _files.Keys
            .Where(path => path.StartsWith(prefix, StringComparison.Ordinal) && path.IndexOf('/', prefix.Length) >= 0)
            .Select(path => path[prefix.Length..path.IndexOf('/', prefix.Length)])
            .Distinct(StringComparer.Ordinal)
            .Order(StringComparer.Ordinal)
            .ToArray();
    }

    public void CreateDirectory(string directoryPath)
    {
    }

    public void DeleteDirectory(string directoryPath)
    {
        string prefix = DirectoryPrefix(directoryPath);
        foreach (string path in _files.Keys.Where(path => path.StartsWith(prefix, StringComparison.Ordinal)).ToArray())
        {
            DeleteFile(path);
        }
    }

    public void DeleteTemporaryFiles(string directoryPath)
    {
        string prefix = DirectoryPrefix(directoryPath);
        foreach (string path in _files.Keys.Where(path => path.StartsWith(prefix, StringComparison.Ordinal) && path.EndsWith(".tmp", StringComparison.Ordinal)).ToArray())
        {
            DeleteFile(path);
        }
    }

    // 存档里的时间不进规则；给一个固定值，免得同一局两次的存储内容不同。
    public DateTimeOffset GetLastModifiedTime(string path) => _times.GetValueOrDefault(Normalize(path), FixedTime);

    public int GetFileSize(string path)
    {
        return Encoding.UTF8.GetByteCount(ReadFile(path) ?? throw new FileNotFoundException(path));
    }

    public void SetLastModifiedTime(string path, DateTimeOffset time)
    {
        _times[Normalize(path)] = time;
    }

    public string GetFullPath(string filename) => Normalize(filename);

    private static string Normalize(string path) => path.Replace('\\', '/');

    private static string DirectoryPrefix(string directoryPath)
    {
        string normalized = Normalize(directoryPath);
        return normalized.EndsWith('/') ? normalized : normalized + "/";
    }
}
