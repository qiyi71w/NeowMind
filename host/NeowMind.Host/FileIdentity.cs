using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace NeowMind.Host;

/// <summary>
/// 一个文件是哪一个：设备号加 inode。同一个路径、经符号链接的别名、硬链接的别名都是同一个。宿主只在 Linux 上跑。
/// </summary>
internal readonly partial record struct FileIdentity(ulong Device, ulong Inode)
{
    /// <summary>已打开的文件。</summary>
    public static FileIdentity Of(SafeFileHandle handle, string path)
    {
        return Read(FstatNative((int)handle.DangerousGetHandle(), out StatHead head), head, path);
    }

    /// <summary>一个已有的文件，按 .NET 打开它时用的同一个路径（<see cref="Path.GetFullPath(string)" />）认。认不出就拒绝。</summary>
    public static FileIdentity OfExisting(string path)
    {
        return Read(StatNative(Path.GetFullPath(path), out StatHead head), head, path);
    }

    private static FileIdentity Read(int result, StatHead head, string path)
    {
        if (result != 0)
        {
            throw new HostFailure(ExitCode.Usage, $"认不出 {path} 是哪一个文件（errno {Marshal.GetLastPInvokeError()}）。");
        }
        return new FileIdentity(head.Device, head.Inode);
    }

    // x86-64 Linux 的 struct stat 开头是 st_dev、st_ino 两个 64 位数，整个结构 144 字节。
    [StructLayout(LayoutKind.Sequential, Size = 144)]
    private struct StatHead
    {
        public ulong Device;
        public ulong Inode;
    }

    [LibraryImport("libc.so.6", EntryPoint = "stat", StringMarshalling = StringMarshalling.Utf8, SetLastError = true)]
    private static partial int StatNative(string path, out StatHead buffer);

    [LibraryImport("libc.so.6", EntryPoint = "fstat", SetLastError = true)]
    private static partial int FstatNative(int fd, out StatHead buffer);
}
