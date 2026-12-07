using System.Buffers.Binary;
using System.Net.Sockets;
using NeowMind.Protocol;
using Xunit;

namespace NeowMind.Host.Tests;

/// <summary>各条消息的定长布局，和一条真实的 Unix 域套接字连接上的收发。</summary>
public class WireTests
{
    [Fact]
    public void 开局消息按固定的偏移摆放各字段()
    {
        byte[] payload = new byte[Wire.StartRunBytes];
        new StartRun("YJEEMT76YSMP", 10, 345, 5000, 0x1122334455667788).Write(payload);

        Assert.Equal("YJEEMT76YSMP"u8.ToArray(), payload[..12]);
        Assert.All(payload[12..16], static value => Assert.Equal(0, value));
        Assert.Equal(10, BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(16)));
        Assert.Equal(345, BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(20)));
        Assert.Equal(5000, BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(24)));
        Assert.Equal(0x1122334455667788UL, BinaryPrimitives.ReadUInt64LittleEndian(payload.AsSpan(32)));
        Assert.Equal(new StartRun("YJEEMT76YSMP", 10, 345, 5000, 0x1122334455667788), StartRun.Read(payload));
    }

    [Fact]
    public void 计步用的字段追加在开局和动作消息原有字段之后_不带时是零()
    {
        byte[] start = new byte[Wire.StartRunBytes];
        StartRun metered = new("YJEEMT76YSMP", 10, 345, 5000, 7, Grant: 16, SegmentId: 3, LaunchId: 0x0000000500000002);
        metered.Write(start);

        Assert.Equal(16, BinaryPrimitives.ReadInt32LittleEndian(start.AsSpan(40)));
        Assert.Equal(3UL, BinaryPrimitives.ReadUInt64LittleEndian(start.AsSpan(48)));
        Assert.Equal(0x0000000500000002UL, BinaryPrimitives.ReadUInt64LittleEndian(start.AsSpan(56)));
        Assert.Equal(metered, StartRun.Read(start));

        // 不计步的局：原有字段的摆法不变，追加的位置全是零。
        new StartRun("YJEEMT76YSMP", 10, 345, 5000, 7).Write(start);
        Assert.All(start[40..], static value => Assert.Equal(0, value));

        byte[] action = new byte[Wire.ActionBytes];
        new ActionReply(Candidate: 3, Step: 41, Grant: 5).Write(action);
        Assert.Equal(3, BinaryPrimitives.ReadInt32LittleEndian(action));
        Assert.Equal(41, BinaryPrimitives.ReadInt32LittleEndian(action.AsSpan(4)));
        Assert.Equal(5, BinaryPrimitives.ReadInt32LittleEndian(action.AsSpan(8)));
        Assert.Equal(new ActionReply(3, 41, 5), ActionReply.Read(action));
    }

    [Fact]
    public void 额度和完成回执按固定的偏移摆放各字段()
    {
        byte[] quota = new byte[Wire.QuotaBytes];
        new QuotaGrant(9).Write(quota);
        Assert.Equal(9, BinaryPrimitives.ReadInt32LittleEndian(quota));
        Assert.Equal(new QuotaGrant(9), QuotaGrant.Read(quota));

        byte[] payload = new byte[Wire.ReceiptBytes];
        Receipt receipt = new(SegmentId: 3, LaunchId: 0x0000000500000002, RunId: 77, CompletedSteps: 41, QuotaLeft: 2);
        receipt.Write(payload);
        Assert.Equal(3UL, BinaryPrimitives.ReadUInt64LittleEndian(payload));
        Assert.Equal(0x0000000500000002UL, BinaryPrimitives.ReadUInt64LittleEndian(payload.AsSpan(8)));
        Assert.Equal(77UL, BinaryPrimitives.ReadUInt64LittleEndian(payload.AsSpan(16)));
        Assert.Equal(41, BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(24)));
        Assert.Equal(2, BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(28)));
        Assert.Equal(receipt, Receipt.Read(payload));
    }

    [Fact]
    public void 计步账本是一条定长记录_每次整条重写_不接着已有的文件写()
    {
        using TemporaryDirectory directory = new();
        string path = Path.Combine(directory.Path, "launch.ledger");
        StepLedgerState state = new(InFlight: true, SegmentId: 3, LaunchId: 0x0000000500000002, RunId: 77, RunCompleted: 40, RunRegistered: 41, Granted: 1016, Registered: 1001, Completed: 1000);
        using (StepLedger ledger = new(path))
        {
            Assert.Equal(default, StepLedger.Read(path));
            ledger.Write(state with { InFlight = false, RunRegistered = 40, Registered = 1000 });
            ledger.Write(state);
        }

        byte[] bytes = File.ReadAllBytes(path);
        Assert.Equal(StepLedger.Bytes, bytes.Length);
        Assert.Equal("NWML"u8.ToArray(), bytes[..4]);
        Assert.Equal(1, BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(6)));
        Assert.Equal(40, BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(32)));
        Assert.Equal(41, BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(36)));
        Assert.Equal(1016L, BinaryPrimitives.ReadInt64LittleEndian(bytes.AsSpan(40)));
        Assert.Equal(1001L, BinaryPrimitives.ReadInt64LittleEndian(bytes.AsSpan(48)));
        Assert.Equal(1000L, BinaryPrimitives.ReadInt64LittleEndian(bytes.AsSpan(56)));
        Assert.Equal(state, StepLedger.Read(path));
        Assert.Throws<IOException>(() => new StepLedger(path));
    }

    [Fact]
    public void 结局消息读回来与写进去的相同()
    {
        Outcome outcome = new()
        {
            RunId = 77,
            EndReason = EndReason.StepLimit,
            Hp = 36,
            MaxHp = 80,
            Steps = 20,
            ClientDecisions = 17,
            ActIndex = 0,
            TotalFloor = 2,
            ActFloor = 2,
            EnteredSecondAct = false,
            EnteredThirdAct = true,
            ReachedFinalBoss = false,
            OverflowFrames = 1,
            MaxEntitiesBeforeTruncation = 74,
            MaxCandidatesBeforeTruncation = 6,
            CrystalSphereEncounters = 2,
            CrystalSphereCurses = 1,
            ElitesFought = [1, 2, 3],
            ElitesWon = [1, 1, 0],
            Facts = [new Fact(FactKind.EnteredFloor, 0, 2), new Fact(FactKind.DefeatedBoss, 400, 0)],
            RecordSha256 = Enumerable.Range(0, 32).Select(static value => (byte)value).ToArray(),
        };
        byte[] payload = new byte[Wire.OutcomeBytes];
        outcome.Write(payload);
        Outcome read = Outcome.Read(payload);

        Assert.Equal(outcome with { ElitesFought = [], ElitesWon = [], Facts = [], RecordSha256 = [] }, read with { ElitesFought = [], ElitesWon = [], Facts = [], RecordSha256 = [] });
        Assert.Equal(outcome.ElitesFought, read.ElitesFought);
        Assert.Equal(outcome.ElitesWon, read.ElitesWon);
        Assert.Equal(outcome.Facts, read.Facts);
        Assert.Equal(outcome.RecordSha256, read.RecordSha256);
    }

    [Fact]
    public void 握手的定长段读回来与写进去的相同_其后留有空位()
    {
        Hello hello = new()
        {
            EntityLimit = 192,
            CandidateLimit = 128,
            VocabularySize = 2449,
            NamespaceFirstIds = [2, 1662, 1791, 2094],
            NamespaceCounts = [1660, 129, 303, 357],
            VocabularySha256 = Filled(1),
            ContentTableSha256 = Filled(2),
            MainAssemblySha256 = Filled(3),
            ProfileProgressSha256 = Filled(4),
            ProfileManifestSha256 = Filled(5),
            VocabularyBytes = 79000,
            ContentTableBytes = 543000,
            Language = "zhs",
            GameVersion = "v0.111.1",
            SteamBuildId = "26655341",
            ProfileName = "full-unlock-v0.111.1-r1",
        };
        byte[] payload = new byte[Wire.HelloFixedBytes];
        hello.Write(payload);
        Hello read = Hello.Read(payload);

        Assert.Equal(192, read.EntityLimit);
        Assert.Equal(128, read.CandidateLimit);
        Assert.Equal(Wire.GlobalFieldCount, read.GlobalFieldCount);
        Assert.Equal(hello.NamespaceFirstIds, read.NamespaceFirstIds);
        Assert.Equal(hello.NamespaceCounts, read.NamespaceCounts);
        Assert.Equal(hello.VocabularySha256, read.VocabularySha256);
        Assert.Equal(hello.ProfileManifestSha256, read.ProfileManifestSha256);
        Assert.Equal(79000, read.VocabularyBytes);
        Assert.Equal(543000, read.ContentTableBytes);
        Assert.Equal(("zhs", "v0.111.1", "26655341", "full-unlock-v0.111.1-r1"), (read.Language, read.GameVersion, read.SteamBuildId, read.ProfileName));
        // 定长段的末尾空着，留给以后追加的字段。
        Assert.All(payload[^32..], static value => Assert.Equal(0, value));
    }

    [Fact]
    public void 定宽文本过长时在字符边界上截断()
    {
        byte[] payload = new byte[Wire.FaultBytes];
        new Fault(FaultCode.Internal, new string('错', 200)).Write(payload);

        Fault read = Fault.Read(payload);

        Assert.Equal(FaultCode.Internal, read.Code);
        Assert.Equal(new string('错', (Wire.FaultBytes - sizeof(int)) / 3), read.Message);
    }

    [Fact]
    public void 连接上按序收发_头里带魔数格式版本和序号()
    {
        using TemporarySocket socket = new();
        using ChannelListener listener = new(socket.Path);
        using Channel host = Channel.Connect(socket.Path);
        using Channel client = listener.Accept();

        byte[] action = new byte[Wire.ActionBytes];
        new ActionReply(Candidate: 3, Step: 41).Write(action);
        client.Send(MessageType.Action, action);
        client.Send(MessageType.Action, action);

        byte[] received = new byte[Wire.ActionBytes];
        host.Receive(MessageType.Action, received);
        Assert.Equal(new ActionReply(3, 41), ActionReply.Read(received));
        Assert.Equal((MessageType.Action, Wire.ActionBytes), host.ReceiveHeader());
        host.ReceivePayload(received);

        // 种类不符：等的是动作，来的是开局。
        client.Send(MessageType.StartRun, new byte[Wire.StartRunBytes]);
        Assert.Throws<InvalidDataException>(() => host.Receive(MessageType.Action, received));
    }

    [Fact]
    public void 对端在两条消息之间关连接算正常结束_在消息中途关算错误()
    {
        using TemporarySocket socket = new();
        using ChannelListener listener = new(socket.Path);
        using Channel host = Channel.Connect(socket.Path);
        Channel client = listener.Accept();
        client.Dispose();
        Assert.Null(host.ReceiveHeader());

        using TemporarySocket second = new();
        using ChannelListener secondListener = new(second.Path);
        using Socket raw = new(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
        raw.Connect(new UnixDomainSocketEndPoint(second.Path));
        using Channel accepted = secondListener.Accept();
        raw.Send(new byte[5]);
        raw.Dispose();
        Assert.Throws<EndOfStreamException>(() => accepted.ReceiveHeader());
    }

    [Theory]
    [InlineData(0, 0x12345678u)]
    [InlineData(4, 1u)]
    [InlineData(12, 9u)]
    public void 魔数格式版本或序号不对的消息头被拒绝(int offset, uint value)
    {
        using TemporarySocket socket = new();
        using ChannelListener listener = new(socket.Path);
        using Socket raw = new(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
        raw.Connect(new UnixDomainSocketEndPoint(socket.Path));
        using Channel accepted = listener.Accept();

        byte[] header = new byte[Wire.HeaderBytes];
        BinaryPrimitives.WriteUInt32LittleEndian(header, Wire.Magic);
        BinaryPrimitives.WriteUInt16LittleEndian(header.AsSpan(4), Wire.FormatVersion);
        BinaryPrimitives.WriteUInt16LittleEndian(header.AsSpan(6), (ushort)MessageType.Action);
        if (offset == 4)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(header.AsSpan(offset), (ushort)value);
        }
        else
        {
            BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(offset), value);
        }
        raw.Send(header);

        Assert.Throws<InvalidDataException>(() => accepted.ReceiveHeader());
    }

    private static byte[] Filled(byte value) => Enumerable.Repeat(value, 32).ToArray();
}

/// <summary>一个用完就删的套接字路径。</summary>
internal sealed class TemporarySocket : IDisposable
{
    private readonly TemporaryDirectory _directory = new();

    public string Path => System.IO.Path.Combine(_directory.Path, "host.sock");

    public void Dispose()
    {
        _directory.Dispose();
    }
}
