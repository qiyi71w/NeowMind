using System.Runtime.InteropServices;

namespace NeowMind.Host;

/// <summary>
/// 一个路径指的是哪一个文件，用来判断要写的文件会不会盖掉要读的文件。存在的文件按设备号加 inode：
/// 同一个路径、经符号链接的别名、硬链接的别名都是同一个。还不存在的按它将来所在目录的设备号加 inode 再加文件名
/// （悬空的符号链接按它指向的路径），目录经符号链接到同一处的两个路径也是同一个。宿主只在 Linux 上跑。
/// </summary>
internal readonly partial record struct FileIdentity(ulong Device, ulong Inode, string? Name)
{
    public static FileIdentity Of(string path)
    {
        if (Stat(path) is (ulong device, ulong inode))
        {
            return new FileIdentity(device, inode, null);
        }
        if (new FileInfo(path).LinkTarget != null && File.ResolveLinkTarget(path, returnFinalTarget: true) is { } target)
        {
            path = target.FullName;
        }
        string directory = Path.GetDirectoryName(path) is { Length: > 0 } parent ? parent : ".";
        return Stat(directory) is (ulong directoryDevice, ulong directoryInode)
            ? new FileIdentity(directoryDevice, directoryInode, Path.GetFileName(path))
            : new FileIdentity(0, 0, Path.GetFullPath(path));
    }

    // x86-64 Linux 的 struct stat 开头是 st_dev、st_ino 两个 64 位数，整个结构 144 字节。
    private static unsafe (ulong Device, ulong Inode)? Stat(string path)
    {
        byte* buffer = stackalloc byte[256];
        if (StatNative(path, buffer) != 0)
        {
            return null;
        }
        return (*(ulong*)buffer, *(ulong*)(buffer + sizeof(ulong)));
    }

    [LibraryImport("libc.so.6", EntryPoint = "stat", StringMarshalling = StringMarshalling.Utf8)]
    private static unsafe partial int StatNative(string path, byte* buffer);
}
