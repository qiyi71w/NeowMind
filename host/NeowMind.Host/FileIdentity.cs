using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace NeowMind.Host;

/// <summary>
/// 一个文件是哪一个：设备号加 inode。同一个路径、经符号链接的别名、硬链接的别名都是同一个。宿主只在 Linux 上跑。
/// </summary>
internal readonly partial record struct FileIdentity(ulong Device, ulong Inode)
{
    private const uint FileTypeMask = 0xF000;
    private const uint RegularFile = 0x8000;

    /// <summary>已打开的文件；<paramref name="regularFile" /> 是它是不是普通文件（不是设备、命名管道之类）。</summary>
    public static FileIdentity Of(SafeFileHandle handle, string path, out bool regularFile)
    {
        FileIdentity identity = Read(FstatNative((int)handle.DangerousGetHandle(), out StatHead head), head, path);
        regularFile = (head.Mode & FileTypeMask) == RegularFile;
        return identity;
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

    // x86-64 Linux 的 struct stat 开头是 st_dev、st_ino、st_nlink 三个 64 位数，接着是 32 位的 st_mode，整个结构 144 字节。
    [StructLayout(LayoutKind.Sequential, Size = 144)]
    private struct StatHead
    {
        public ulong Device;
        public ulong Inode;
        public ulong LinkCount;
        public uint Mode;
    }

    [LibraryImport("libc.so.6", EntryPoint = "stat", StringMarshalling = StringMarshalling.Utf8, SetLastError = true)]
    private static partial int StatNative(string path, out StatHead buffer);

    [LibraryImport("libc.so.6", EntryPoint = "fstat", SetLastError = true)]
    private static partial int FstatNative(int fd, out StatHead buffer);
}
