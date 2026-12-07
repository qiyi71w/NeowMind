using System.Buffers.Binary;
using Microsoft.Win32.SafeHandles;

namespace NeowMind.Protocol;

/// <summary>计步账本里的一份状态。各字段的偏移见 <see cref="StepLedger" />。</summary>
/// <param name="InFlight">有一个动作已经登记、还没有记下完成。</param>
/// <param name="SegmentId">训练段编号。还没开过计步的局时是 0。</param>
/// <param name="LaunchId">宿主这一次启动的编号。</param>
/// <param name="RunId">当前这一局的编号。</param>
/// <param name="RunCompleted">这一局的完成步序：已经完成的模拟步数，一局之内只增不减。</param>
/// <param name="RunRegistered">这一局已经登记的模拟步数，比完成步序多 0 或 1。</param>
/// <param name="Granted">这一次启动以来收到的额度合计。</param>
/// <param name="Registered">这一次启动以来登记过的模拟步数合计，也就是用掉的额度。</param>
/// <param name="Completed">这一次启动以来完成的模拟步数合计。</param>
public readonly record struct StepLedgerState(
    bool InFlight,
    ulong SegmentId,
    ulong LaunchId,
    ulong RunId,
    int RunCompleted,
    int RunRegistered,
    long Granted,
    long Registered,
    long Completed);

/// <summary>
/// 计步账本：宿主一次启动一个文件，记这台宿主的额度、在途标志和完成步序。宿主退出之后（包括被杀掉）客户端仍读得到。
/// 文件只有一条 64 字节的定长记录，每次整条重写、一次系统调用写完，所以进程在任何时刻被杀，文件里都是某一次写完整的状态。
/// 机器掉电不在保证之内。全部整数按小端序。
/// </summary>
/// <remarks>
/// 偏移 0：魔数 "NWML"；4：版本（16 位）；6：在途标志（16 位，0 或 1）；8：训练段编号；16：启动编号；24：局编号（都是 64 位）；
/// 32：这一局的完成步序；36：这一局已登记的步数（都是 32 位）；40：收到的额度合计；48：登记过的步数合计；56：完成的步数合计（都是 64 位）。
/// </remarks>
public sealed class StepLedger : IDisposable
{
    public const int Bytes = 64;
    public const uint Magic = 0x4C4D574E;
    public const ushort Version = 1;

    private readonly SafeFileHandle _file;
    private readonly byte[] _record = new byte[Bytes];

    /// <summary>新建账本文件并写下全零的状态。文件已经在的话报错：一次启动一个文件，不接着别的启动写。</summary>
    public StepLedger(string path)
    {
        _file = File.OpenHandle(path, FileMode.CreateNew, FileAccess.Write, FileShare.Read);
        Write(default);
    }

    public void Write(StepLedgerState state)
    {
        Span<byte> record = _record;
        BinaryPrimitives.WriteUInt32LittleEndian(record, Magic);
        BinaryPrimitives.WriteUInt16LittleEndian(record[4..], Version);
        BinaryPrimitives.WriteUInt16LittleEndian(record[6..], state.InFlight ? (ushort)1 : (ushort)0);
        BinaryPrimitives.WriteUInt64LittleEndian(record[8..], state.SegmentId);
        BinaryPrimitives.WriteUInt64LittleEndian(record[16..], state.LaunchId);
        BinaryPrimitives.WriteUInt64LittleEndian(record[24..], state.RunId);
        BinaryPrimitives.WriteInt32LittleEndian(record[32..], state.RunCompleted);
        BinaryPrimitives.WriteInt32LittleEndian(record[36..], state.RunRegistered);
        BinaryPrimitives.WriteInt64LittleEndian(record[40..], state.Granted);
        BinaryPrimitives.WriteInt64LittleEndian(record[48..], state.Registered);
        BinaryPrimitives.WriteInt64LittleEndian(record[56..], state.Completed);
        RandomAccess.Write(_file, record, 0);
    }

    /// <summary>读一份账本文件。魔数、版本或长度不对时抛 <see cref="InvalidDataException" />。</summary>
    public static StepLedgerState Read(string path)
    {
        using SafeFileHandle file = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        Span<byte> record = stackalloc byte[Bytes];
        if (RandomAccess.Read(file, record, 0) != Bytes
            || BinaryPrimitives.ReadUInt32LittleEndian(record) != Magic
            || BinaryPrimitives.ReadUInt16LittleEndian(record[4..]) != Version)
        {
            throw new InvalidDataException($"{path} 不是这个版本的计步账本。");
        }
        return new StepLedgerState(
            BinaryPrimitives.ReadUInt16LittleEndian(record[6..]) != 0,
            BinaryPrimitives.ReadUInt64LittleEndian(record[8..]),
            BinaryPrimitives.ReadUInt64LittleEndian(record[16..]),
            BinaryPrimitives.ReadUInt64LittleEndian(record[24..]),
            BinaryPrimitives.ReadInt32LittleEndian(record[32..]),
            BinaryPrimitives.ReadInt32LittleEndian(record[36..]),
            BinaryPrimitives.ReadInt64LittleEndian(record[40..]),
            BinaryPrimitives.ReadInt64LittleEndian(record[48..]),
            BinaryPrimitives.ReadInt64LittleEndian(record[56..]));
    }

    public void Dispose()
    {
        _file.Dispose();
    }
}
