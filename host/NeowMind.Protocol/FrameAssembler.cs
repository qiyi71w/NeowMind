using System.Buffers.Binary;

namespace NeowMind.Protocol;

/// <summary>截断前的一条实体记录。<see cref="Owner" /> 是它在截断前列表里所归属记录的下标，没有归属时为 -1。</summary>
public struct EntityDraft
{
    public EntityKind Kind;
    public int VocabularyId;
    public Zone Zone;
    public int Owner;
    public int AuxiliaryId;
    public EntityValues Values;

    public EntityDraft(EntityKind kind, int vocabularyId, Zone zone = Zone.None, int owner = -1, int auxiliaryId = 0)
    {
        Kind = kind;
        VocabularyId = vocabularyId;
        Zone = zone;
        Owner = owner;
        AuxiliaryId = auxiliaryId;
    }
}

/// <summary>实体记录的数值段，定长。</summary>
[System.Runtime.CompilerServices.InlineArray(Wire.EntityValueCount)]
public struct EntityValues
{
    private int _first;
}

/// <summary>截断前的一个候选动作。两个指针是截断前实体列表里的下标，没有时为 -1。</summary>
public readonly record struct CandidateDraft(
    CandidateCategory Category,
    int First = -1,
    int Second = -1,
    int Value0 = 0,
    int Value1 = 0,
    int Value2 = 0);

/// <summary>一条公开奖励事实。</summary>
public readonly record struct Fact(FactKind Kind, int Value1, int Value2);

/// <summary>基本记录、唯一的候选动作或两个完整的候选动作装不进帧。</summary>
public sealed class FrameCapacityException(string message) : Exception(message);

/// <summary>
/// 把一个决策点的全局字段、事实、实体记录和候选动作装成一帧定长的载荷。
/// 超出上限时实体和候选动作联动截断：
/// 先留基本记录（玩家、敌人、意图）；再按候选动作在列表里的顺序，为每个候选动作留下它的全部依赖
/// （两个指针指的记录、这些记录的归属链、被指选项的全部成员），放不下整个候选动作就整个不留；
/// 余下的位置按手牌、选项、药水、能力、遗物、地图点、牌堆记录的顺序填。
/// 留下的记录保持原来的相对顺序，指针随之改写。
/// </summary>
public sealed class FrameAssembler(int entityLimit, int candidateLimit)
{
    private static readonly EntityKind[] FillOrder =
    [
        EntityKind.HandCard, EntityKind.Option, EntityKind.Potion, EntityKind.Power,
        EntityKind.Relic, EntityKind.MapPoint, EntityKind.PileRecord,
    ];

    private readonly List<int> _keptCandidates = [];
    private readonly List<int> _needed = [];
    private bool[] _keep = [];
    private int[] _remap = [];

    public int EntityLimit { get; } = entityLimit;

    public int CandidateLimit { get; } = candidateLimit;

    public int StepBytes { get; } = Wire.StepBytes(entityLimit, candidateLimit);

    /// <summary>帧里第 i 个候选动作在截断前列表里的下标。每次 <see cref="Assemble" /> 后有效，到下一次为止。</summary>
    public IReadOnlyList<int> KeptCandidates => _keptCandidates;

    /// <summary>
    /// 装一帧。<paramref name="globals" /> 里的条数、截断前条数和溢出标志由这里填。
    /// </summary>
    /// <returns>有没有溢出。</returns>
    public bool Assemble(
        Span<int> globals,
        ReadOnlySpan<Fact> facts,
        ReadOnlySpan<EntityDraft> entities,
        ReadOnlySpan<CandidateDraft> candidates,
        Span<byte> destination)
    {
        if (globals.Length != Wire.GlobalFieldCount || destination.Length != StepBytes)
        {
            throw new ArgumentException("全局字段或目标缓冲区的长度不对。");
        }
        if (facts.Length > Wire.FactSlotCount)
        {
            throw new FrameCapacityException($"两帧之间有 {facts.Length} 条公开奖励事实，帧里只有 {Wire.FactSlotCount} 个位置。");
        }

        int kept = SelectEntities(entities, candidates);
        bool overflow = entities.Length > EntityLimit || candidates.Length > CandidateLimit;

        globals[GlobalField.Overflow] = overflow ? 1 : 0;
        globals[GlobalField.EntityCount] = kept;
        globals[GlobalField.CandidateCount] = _keptCandidates.Count;
        globals[GlobalField.EntitiesBeforeTruncation] = entities.Length;
        globals[GlobalField.CandidatesBeforeTruncation] = candidates.Length;
        globals[GlobalField.FactCount] = facts.Length;

        destination.Clear();
        int offset = 0;
        foreach (int value in globals)
        {
            WriteInt(destination, ref offset, value);
        }
        foreach (Fact fact in facts)
        {
            WriteInt(destination, ref offset, (int)fact.Kind);
            WriteInt(destination, ref offset, fact.Value1);
            WriteInt(destination, ref offset, fact.Value2);
        }
        offset = sizeof(int) * (Wire.GlobalFieldCount + Wire.FactSlotCount * Wire.FactFieldCount);

        for (int i = 0; i < entities.Length; i++)
        {
            if (!_keep[i])
            {
                continue;
            }
            ref readonly EntityDraft entity = ref entities[i];
            WriteInt(destination, ref offset, (int)entity.Kind);
            WriteInt(destination, ref offset, entity.VocabularyId);
            WriteInt(destination, ref offset, (int)entity.Zone);
            WriteInt(destination, ref offset, entity.Owner < 0 ? -1 : _remap[entity.Owner]);
            WriteInt(destination, ref offset, entity.AuxiliaryId);
            ReadOnlySpan<int> values = entity.Values;
            foreach (int value in values)
            {
                WriteInt(destination, ref offset, value);
            }
        }
        offset = sizeof(int) * (Wire.GlobalFieldCount + Wire.FactSlotCount * Wire.FactFieldCount + EntityLimit * Wire.EntityFieldCount);

        foreach (int index in _keptCandidates)
        {
            CandidateDraft candidate = candidates[index];
            WriteInt(destination, ref offset, (int)candidate.Category);
            WriteInt(destination, ref offset, candidate.First < 0 ? -1 : _remap[candidate.First]);
            WriteInt(destination, ref offset, candidate.Second < 0 ? -1 : _remap[candidate.Second]);
            WriteInt(destination, ref offset, candidate.Value0);
            WriteInt(destination, ref offset, candidate.Value1);
            WriteInt(destination, ref offset, candidate.Value2);
            offset += sizeof(int) * (Wire.CandidateFieldCount - Wire.CandidateValueCount - CandidateField.FirstValue);
        }
        return overflow;
    }

    private int SelectEntities(ReadOnlySpan<EntityDraft> entities, ReadOnlySpan<CandidateDraft> candidates)
    {
        if (_keep.Length < entities.Length)
        {
            _keep = new bool[entities.Length];
            _remap = new int[entities.Length];
        }
        Array.Clear(_keep, 0, entities.Length);
        _keptCandidates.Clear();

        int kept = 0;
        for (int i = 0; i < entities.Length; i++)
        {
            if (entities[i].Kind is EntityKind.Player or EntityKind.Enemy or EntityKind.Intent)
            {
                _keep[i] = true;
                kept++;
            }
        }
        if (kept > EntityLimit)
        {
            throw new FrameCapacityException($"基本记录有 {kept} 条，超过实体记录上限 {EntityLimit}。");
        }

        for (int c = 0; c < candidates.Length && _keptCandidates.Count < CandidateLimit; c++)
        {
            _needed.Clear();
            Require(entities, candidates[c].First);
            Require(entities, candidates[c].Second);
            if (kept + _needed.Count > EntityLimit)
            {
                foreach (int index in _needed)
                {
                    _keep[index] = false;
                }
                continue;
            }
            kept += _needed.Count;
            _keptCandidates.Add(c);
        }
        if (_keptCandidates.Count < Math.Min(2, candidates.Length))
        {
            throw new FrameCapacityException(
                $"{candidates.Length} 个候选动作里只装得下 {_keptCandidates.Count} 个完整的（实体记录上限 {EntityLimit}，候选动作上限 {CandidateLimit}）。");
        }

        foreach (EntityKind kind in FillOrder)
        {
            for (int i = 0; i < entities.Length && kept < EntityLimit; i++)
            {
                if (_keep[i] || entities[i].Kind != kind)
                {
                    continue;
                }
                _needed.Clear();
                Require(entities, i);
                if (kept + _needed.Count > EntityLimit)
                {
                    foreach (int index in _needed)
                    {
                        _keep[index] = false;
                    }
                    continue;
                }
                kept += _needed.Count;
            }
        }

        int next = 0;
        for (int i = 0; i < entities.Length; i++)
        {
            _remap[i] = _keep[i] ? next++ : -1;
        }
        return kept;
    }

    /// <summary>
    /// 把一条记录和它的全部依赖标成要留，新标上的记到 <see cref="_needed" /> 里，放不下时由调用方撤回。
    /// </summary>
    private void Require(ReadOnlySpan<EntityDraft> entities, int index)
    {
        while (index >= 0 && !_keep[index])
        {
            _keep[index] = true;
            _needed.Add(index);
            if (entities[index].Kind == EntityKind.Option)
            {
                for (int member = 0; member < entities.Length; member++)
                {
                    if (!_keep[member] && entities[member].Kind == EntityKind.OptionMember && entities[member].Owner == index)
                    {
                        _keep[member] = true;
                        _needed.Add(member);
                    }
                }
            }
            index = entities[index].Owner;
        }
    }

    private static void WriteInt(Span<byte> destination, ref int offset, int value)
    {
        BinaryPrimitives.WriteInt32LittleEndian(destination[offset..], value);
        offset += sizeof(int);
    }
}
