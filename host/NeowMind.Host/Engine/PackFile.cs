using System.Text;

namespace NeowMind.Host.Engine;

/// <summary>
/// 从游戏的资源包里原地读文件（包格式版本 3，目录未加密）。宿主只用它读本地化表，
/// 读出的内容留在进程内，不落盘。
/// </summary>
internal sealed class PackFile
{
    private readonly string _path;
    private readonly Dictionary<string, (long Offset, long Size)> _entries = new(StringComparer.Ordinal);

    public PackFile(string path)
    {
        _path = path;
        using FileStream stream = File.OpenRead(path);
        using BinaryReader reader = new(stream);
        if (Encoding.ASCII.GetString(reader.ReadBytes(4)) != "GDPC")
        {
            throw new HostFailure(ExitCode.GameNotFound, $"不是资源包：{path}");
        }
        uint formatVersion = reader.ReadUInt32();
        if (formatVersion != 3)
        {
            throw new HostFailure(ExitCode.GameNotFound, $"不认识的资源包格式版本 {formatVersion}：{path}");
        }
        stream.Seek(3 * sizeof(uint), SeekOrigin.Current); // 引擎的主、次、补丁版本号
        uint flags = reader.ReadUInt32();
        if ((flags & 1) != 0)
        {
            throw new HostFailure(ExitCode.GameNotFound, $"资源包的目录是加密的：{path}");
        }
        long fileBase = reader.ReadInt64();
        long directoryOffset = reader.ReadInt64();

        stream.Position = directoryOffset;
        uint count = reader.ReadUInt32();
        for (uint i = 0; i < count; i++)
        {
            int pathLength = reader.ReadInt32();
            string entryPath = Encoding.UTF8.GetString(reader.ReadBytes(pathLength)).TrimEnd('\0');
            long offset = reader.ReadInt64();
            long size = reader.ReadInt64();
            stream.Seek(16 + sizeof(uint), SeekOrigin.Current); // MD5 和这个文件自己的标志
            _entries[entryPath] = (fileBase + offset, size);
        }
    }

    /// <summary>某个目录下的全部文件路径，按序数排序。<paramref name="directory" /> 以 "/" 结尾。</summary>
    public IReadOnlyList<string> List(string directory)
    {
        return _entries.Keys.Where(path => path.StartsWith(directory, StringComparison.Ordinal)).Order(StringComparer.Ordinal).ToArray();
    }

    public string ReadText(string entryPath)
    {
        (long offset, long size) = _entries[entryPath];
        using FileStream stream = File.OpenRead(_path);
        stream.Position = offset;
        byte[] bytes = new byte[size];
        stream.ReadExactly(bytes);
        return Encoding.UTF8.GetString(bytes);
    }
}
