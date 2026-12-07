using System.Buffers.Binary;
using System.Text;

namespace NeowMind.Protocol;

/// <summary>握手里长度固定的那一段。其后紧跟词表和内容表两段，长度在这里给出。</summary>
public sealed record Hello
{
    public required int EntityLimit { get; init; }
    public required int CandidateLimit { get; init; }
    public int GlobalFieldCount { get; init; } = Wire.GlobalFieldCount;
    public int EntityFieldCount { get; init; } = Wire.EntityFieldCount;
    public int CandidateFieldCount { get; init; } = Wire.CandidateFieldCount;
    public int FactSlotCount { get; init; } = Wire.FactSlotCount;

    /// <summary>词表的容量：实际条数加上保留的 0 和 1。</summary>
    public required int VocabularySize { get; init; }

    /// <summary>四个命名空间各自的第一个编号和条数，顺序是模型、枚举值、事件选项键、怪物招式。</summary>
    public required int[] NamespaceFirstIds { get; init; }
    public required int[] NamespaceCounts { get; init; }

    public required byte[] VocabularySha256 { get; init; }
    public required byte[] ContentTableSha256 { get; init; }
    public required byte[] MainAssemblySha256 { get; init; }
    public required byte[] ProfileProgressSha256 { get; init; }
    public required byte[] ProfileManifestSha256 { get; init; }
    public required int VocabularyBytes { get; init; }
    public required int ContentTableBytes { get; init; }
    public required string Language { get; init; }
    public required string GameVersion { get; init; }
    public required string SteamBuildId { get; init; }
    public required string ProfileName { get; init; }

    public const int NamespaceCount = 4;
    private const int HashBytes = 32;
    private const int LanguageBytes = 8;
    private const int GameVersionBytes = 16;
    private const int SteamBuildIdBytes = 16;
    private const int ProfileNameBytes = 48;

    public void Write(Span<byte> destination)
    {
        destination[..Wire.HelloFixedBytes].Clear();
        int offset = 0;
        foreach (int value in (ReadOnlySpan<int>)[EntityLimit, CandidateLimit, GlobalFieldCount, EntityFieldCount, CandidateFieldCount, FactSlotCount, VocabularySize, NamespaceCount])
        {
            Fields.WriteInt(destination, ref offset, value);
        }
        for (int i = 0; i < NamespaceCount; i++)
        {
            Fields.WriteInt(destination, ref offset, NamespaceFirstIds[i]);
        }
        for (int i = 0; i < NamespaceCount; i++)
        {
            Fields.WriteInt(destination, ref offset, NamespaceCounts[i]);
        }
        foreach (byte[] hash in (ReadOnlySpan<byte[]>)[VocabularySha256, ContentTableSha256, MainAssemblySha256, ProfileProgressSha256, ProfileManifestSha256])
        {
            hash.AsSpan(0, HashBytes).CopyTo(destination[offset..]);
            offset += HashBytes;
        }
        Fields.WriteInt(destination, ref offset, VocabularyBytes);
        Fields.WriteInt(destination, ref offset, ContentTableBytes);
        Fields.WriteText(destination, ref offset, Language, LanguageBytes);
        Fields.WriteText(destination, ref offset, GameVersion, GameVersionBytes);
        Fields.WriteText(destination, ref offset, SteamBuildId, SteamBuildIdBytes);
        Fields.WriteText(destination, ref offset, ProfileName, ProfileNameBytes);
    }

    public static Hello Read(ReadOnlySpan<byte> source)
    {
        int offset = 0;
        int entityLimit = Fields.ReadInt(source, ref offset);
        int candidateLimit = Fields.ReadInt(source, ref offset);
        int globalFieldCount = Fields.ReadInt(source, ref offset);
        int entityFieldCount = Fields.ReadInt(source, ref offset);
        int candidateFieldCount = Fields.ReadInt(source, ref offset);
        int factSlotCount = Fields.ReadInt(source, ref offset);
        int vocabularySize = Fields.ReadInt(source, ref offset);
        int namespaceCount = Fields.ReadInt(source, ref offset);
        if (namespaceCount != NamespaceCount)
        {
            throw new InvalidDataException($"握手里的命名空间数是 {namespaceCount}，本格式版本是 {NamespaceCount}。");
        }
        int[] firstIds = new int[NamespaceCount];
        int[] counts = new int[NamespaceCount];
        for (int i = 0; i < NamespaceCount; i++)
        {
            firstIds[i] = Fields.ReadInt(source, ref offset);
        }
        for (int i = 0; i < NamespaceCount; i++)
        {
            counts[i] = Fields.ReadInt(source, ref offset);
        }
        byte[][] hashes = new byte[5][];
        for (int i = 0; i < hashes.Length; i++)
        {
            hashes[i] = source.Slice(offset, HashBytes).ToArray();
            offset += HashBytes;
        }
        return new Hello
        {
            EntityLimit = entityLimit,
            CandidateLimit = candidateLimit,
            GlobalFieldCount = globalFieldCount,
            EntityFieldCount = entityFieldCount,
            CandidateFieldCount = candidateFieldCount,
            FactSlotCount = factSlotCount,
            VocabularySize = vocabularySize,
            NamespaceFirstIds = firstIds,
            NamespaceCounts = counts,
            VocabularySha256 = hashes[0],
            ContentTableSha256 = hashes[1],
            MainAssemblySha256 = hashes[2],
            ProfileProgressSha256 = hashes[3],
            ProfileManifestSha256 = hashes[4],
            VocabularyBytes = Fields.ReadInt(source, ref offset),
            ContentTableBytes = Fields.ReadInt(source, ref offset),
            Language = Fields.ReadText(source, ref offset, LanguageBytes),
            GameVersion = Fields.ReadText(source, ref offset, GameVersionBytes),
            SteamBuildId = Fields.ReadText(source, ref offset, SteamBuildIdBytes),
            ProfileName = Fields.ReadText(source, ref offset, ProfileNameBytes),
        };
    }
}

/// <summary>开局参数。</summary>
/// <param name="Seed">游戏自己的种子字符串。</param>
/// <param name="Ascension">进阶。</param>
/// <param name="Character">角色的词表编号。</param>
/// <param name="StepLimit">单局步数上限，由宿主执行。</param>
/// <param name="RunId">客户端给这一局起的编号，结局里原样带回，对局记录的文件名也用它。</param>
/// <param name="Grant">格式版本 6 追加：随开局发给这台宿主的计步额度。只在计步的局里有意义。</param>
/// <param name="SegmentId">格式版本 6 追加：训练段编号。0 表示这一局不计步（评测、对拍和核对用的局），其余各追加字段都要是 0。</param>
/// <param name="LaunchId">格式版本 6 追加：客户端给宿主这一次启动起的编号，完成回执里原样带回。</param>
public readonly record struct StartRun(string Seed, int Ascension, int Character, int StepLimit, ulong RunId, int Grant = 0, ulong SegmentId = 0, ulong LaunchId = 0)
{
    public void Write(Span<byte> destination)
    {
        destination[..Wire.StartRunBytes].Clear();
        int offset = 0;
        Fields.WriteText(destination, ref offset, Seed, Wire.SeedBytes);
        Fields.WriteInt(destination, ref offset, Ascension);
        Fields.WriteInt(destination, ref offset, Character);
        Fields.WriteInt(destination, ref offset, StepLimit);
        offset += sizeof(int);
        Fields.WriteULong(destination, ref offset, RunId);
        Fields.WriteInt(destination, ref offset, Grant);
        offset += sizeof(int);
        Fields.WriteULong(destination, ref offset, SegmentId);
        Fields.WriteULong(destination, ref offset, LaunchId);
    }

    public static StartRun Read(ReadOnlySpan<byte> source)
    {
        int offset = 0;
        string seed = Fields.ReadText(source, ref offset, Wire.SeedBytes);
        int ascension = Fields.ReadInt(source, ref offset);
        int character = Fields.ReadInt(source, ref offset);
        int stepLimit = Fields.ReadInt(source, ref offset);
        offset += sizeof(int);
        ulong runId = Fields.ReadULong(source, ref offset);
        int grant = Fields.ReadInt(source, ref offset);
        offset += sizeof(int);
        return new StartRun(seed, ascension, character, stepLimit, runId, grant, Fields.ReadULong(source, ref offset), Fields.ReadULong(source, ref offset));
    }
}

/// <summary>客户端的回答。</summary>
/// <param name="Candidate">选帧里的第几个候选动作。</param>
/// <param name="Step">所回答的那一帧的步序，用来发现两侧走岔。</param>
/// <param name="Grant">格式版本 6 追加：随这个回答追加给这台宿主的计步额度。</param>
public readonly record struct ActionReply(int Candidate, int Step, int Grant = 0)
{
    public void Write(Span<byte> destination)
    {
        destination[..Wire.ActionBytes].Clear();
        int offset = 0;
        Fields.WriteInt(destination, ref offset, Candidate);
        Fields.WriteInt(destination, ref offset, Step);
        Fields.WriteInt(destination, ref offset, Grant);
    }

    public static ActionReply Read(ReadOnlySpan<byte> source)
    {
        int offset = 0;
        return new ActionReply(Fields.ReadInt(source, ref offset), Fields.ReadInt(source, ref offset), Fields.ReadInt(source, ref offset));
    }
}

/// <summary>格式版本 6 追加。给一台等着额度的宿主追加计步额度。</summary>
/// <param name="Grant">追加多少步，要是正数。</param>
public readonly record struct QuotaGrant(int Grant)
{
    public void Write(Span<byte> destination)
    {
        destination[..Wire.QuotaBytes].Clear();
        int offset = 0;
        Fields.WriteInt(destination, ref offset, Grant);
    }

    public static QuotaGrant Read(ReadOnlySpan<byte> source)
    {
        int offset = 0;
        return new QuotaGrant(Fields.ReadInt(source, ref offset));
    }
}

/// <summary>
/// 格式版本 6 追加。完成回执：这台宿主在这一局里已经完成了多少个模拟步。按训练段、宿主这一次启动和局三样识别，
/// 同一份回执送到几次，客户端都只算一次。
/// </summary>
/// <param name="SegmentId">训练段编号。</param>
/// <param name="LaunchId">宿主这一次启动的编号。</param>
/// <param name="RunId">局的编号。</param>
/// <param name="CompletedSteps">这一局已经完成的模拟步数。一局之内只增不减。</param>
/// <param name="QuotaLeft">这台宿主手上还没用的额度。</param>
public readonly record struct Receipt(ulong SegmentId, ulong LaunchId, ulong RunId, int CompletedSteps, int QuotaLeft)
{
    public void Write(Span<byte> destination)
    {
        destination[..Wire.ReceiptBytes].Clear();
        int offset = 0;
        Fields.WriteULong(destination, ref offset, SegmentId);
        Fields.WriteULong(destination, ref offset, LaunchId);
        Fields.WriteULong(destination, ref offset, RunId);
        Fields.WriteInt(destination, ref offset, CompletedSteps);
        Fields.WriteInt(destination, ref offset, QuotaLeft);
    }

    public static Receipt Read(ReadOnlySpan<byte> source)
    {
        int offset = 0;
        return new Receipt(
            Fields.ReadULong(source, ref offset),
            Fields.ReadULong(source, ref offset),
            Fields.ReadULong(source, ref offset),
            Fields.ReadInt(source, ref offset),
            Fields.ReadInt(source, ref offset));
    }
}

/// <summary>一局的结局，连同每局摘要里只有宿主知道的字段。</summary>
public sealed record Outcome
{
    public const int ActSlots = 3;

    public required ulong RunId { get; init; }
    public required EndReason EndReason { get; init; }
    public required int Hp { get; init; }
    public required int MaxHp { get; init; }

    /// <summary>模拟步数：客户端选的和宿主自己走的都算。</summary>
    public required int Steps { get; init; }

    /// <summary>发给客户端并得到回答的帧数。</summary>
    public required int ClientDecisions { get; init; }
    public required int ActIndex { get; init; }
    public required int TotalFloor { get; init; }
    public required int ActFloor { get; init; }
    public required bool EnteredSecondAct { get; init; }
    public required bool EnteredThirdAct { get; init; }
    public required bool ReachedFinalBoss { get; init; }
    public required int OverflowFrames { get; init; }
    public required int MaxEntitiesBeforeTruncation { get; init; }
    public required int MaxCandidatesBeforeTruncation { get; init; }
    public required int CrystalSphereEncounters { get; init; }
    public required int CrystalSphereCurses { get; init; }
    public required int[] ElitesFought { get; init; }
    public required int[] ElitesWon { get; init; }

    /// <summary>最后一帧以来的公开奖励事实。</summary>
    public required Fact[] Facts { get; init; }

    /// <summary>这一局对局记录的 SHA-256。宿主有没有把记录写盘都给。</summary>
    public required byte[] RecordSha256 { get; init; }

    public void Write(Span<byte> destination)
    {
        destination[..Wire.OutcomeBytes].Clear();
        BinaryPrimitives.WriteUInt64LittleEndian(destination, RunId);
        int offset = sizeof(ulong);
        foreach (int value in (ReadOnlySpan<int>)
            [
                (int)EndReason, Hp, MaxHp, Steps, ClientDecisions, ActIndex, TotalFloor, ActFloor,
                EnteredSecondAct ? 1 : 0, EnteredThirdAct ? 1 : 0, ReachedFinalBoss ? 1 : 0,
                OverflowFrames, MaxEntitiesBeforeTruncation, MaxCandidatesBeforeTruncation,
                CrystalSphereEncounters, CrystalSphereCurses,
            ])
        {
            Fields.WriteInt(destination, ref offset, value);
        }
        for (int i = 0; i < ActSlots; i++)
        {
            Fields.WriteInt(destination, ref offset, ElitesFought[i]);
        }
        for (int i = 0; i < ActSlots; i++)
        {
            Fields.WriteInt(destination, ref offset, ElitesWon[i]);
        }
        Fields.WriteInt(destination, ref offset, Facts.Length);
        for (int i = 0; i < Wire.FactSlotCount; i++)
        {
            Fact fact = i < Facts.Length ? Facts[i] : default;
            Fields.WriteInt(destination, ref offset, (int)fact.Kind);
            Fields.WriteInt(destination, ref offset, fact.Value1);
            Fields.WriteInt(destination, ref offset, fact.Value2);
        }
        RecordSha256.AsSpan(0, 32).CopyTo(destination[offset..]);
    }

    public static Outcome Read(ReadOnlySpan<byte> source)
    {
        ulong runId = BinaryPrimitives.ReadUInt64LittleEndian(source);
        int offset = sizeof(ulong);
        int[] head = new int[16];
        for (int i = 0; i < head.Length; i++)
        {
            head[i] = Fields.ReadInt(source, ref offset);
        }
        int[] fought = new int[ActSlots];
        int[] won = new int[ActSlots];
        for (int i = 0; i < ActSlots; i++)
        {
            fought[i] = Fields.ReadInt(source, ref offset);
        }
        for (int i = 0; i < ActSlots; i++)
        {
            won[i] = Fields.ReadInt(source, ref offset);
        }
        Fact[] facts = new Fact[Fields.ReadInt(source, ref offset)];
        for (int i = 0; i < Wire.FactSlotCount; i++)
        {
            Fact fact = new((FactKind)Fields.ReadInt(source, ref offset), Fields.ReadInt(source, ref offset), Fields.ReadInt(source, ref offset));
            if (i < facts.Length)
            {
                facts[i] = fact;
            }
        }
        return new Outcome
        {
            RunId = runId,
            EndReason = (EndReason)head[0],
            Hp = head[1],
            MaxHp = head[2],
            Steps = head[3],
            ClientDecisions = head[4],
            ActIndex = head[5],
            TotalFloor = head[6],
            ActFloor = head[7],
            EnteredSecondAct = head[8] != 0,
            EnteredThirdAct = head[9] != 0,
            ReachedFinalBoss = head[10] != 0,
            OverflowFrames = head[11],
            MaxEntitiesBeforeTruncation = head[12],
            MaxCandidatesBeforeTruncation = head[13],
            CrystalSphereEncounters = head[14],
            CrystalSphereCurses = head[15],
            ElitesFought = fought,
            ElitesWon = won,
            Facts = facts,
            RecordSha256 = source.Slice(offset, 32).ToArray(),
        };
    }
}

/// <summary>宿主停下的原因。</summary>
public readonly record struct Fault(FaultCode Code, string Message)
{
    public void Write(Span<byte> destination)
    {
        destination[..Wire.FaultBytes].Clear();
        int offset = 0;
        Fields.WriteInt(destination, ref offset, (int)Code);
        Fields.WriteText(destination, ref offset, Message, Wire.FaultBytes - sizeof(int));
    }

    public static Fault Read(ReadOnlySpan<byte> source)
    {
        int offset = 0;
        FaultCode code = (FaultCode)Fields.ReadInt(source, ref offset);
        return new Fault(code, Fields.ReadText(source, ref offset, Wire.FaultBytes - sizeof(int)));
    }
}

internal static class Fields
{
    public static void WriteInt(Span<byte> destination, ref int offset, int value)
    {
        BinaryPrimitives.WriteInt32LittleEndian(destination[offset..], value);
        offset += sizeof(int);
    }

    public static void WriteULong(Span<byte> destination, ref int offset, ulong value)
    {
        BinaryPrimitives.WriteUInt64LittleEndian(destination[offset..], value);
        offset += sizeof(ulong);
    }

    public static ulong ReadULong(ReadOnlySpan<byte> source, ref int offset)
    {
        ulong value = BinaryPrimitives.ReadUInt64LittleEndian(source[offset..]);
        offset += sizeof(ulong);
        return value;
    }

    public static int ReadInt(ReadOnlySpan<byte> source, ref int offset)
    {
        int value = BinaryPrimitives.ReadInt32LittleEndian(source[offset..]);
        offset += sizeof(int);
        return value;
    }

    /// <summary>定宽的 UTF-8 文本，不足的字节补 0，过长时在字符边界上截断。</summary>
    public static void WriteText(Span<byte> destination, ref int offset, string text, int width)
    {
        Span<byte> field = destination.Slice(offset, width);
        field.Clear();
        int length = text.Length;
        while (Encoding.UTF8.GetByteCount(text.AsSpan(0, length)) > width)
        {
            length--;
        }
        Encoding.UTF8.GetBytes(text.AsSpan(0, length), field);
        offset += width;
    }

    public static string ReadText(ReadOnlySpan<byte> source, ref int offset, int width)
    {
        ReadOnlySpan<byte> field = source.Slice(offset, width);
        int end = field.IndexOf((byte)0);
        offset += width;
        return Encoding.UTF8.GetString(end < 0 ? field : field[..end]);
    }
}
