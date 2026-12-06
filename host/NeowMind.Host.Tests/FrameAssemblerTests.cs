using System.Buffers.Binary;
using NeowMind.Protocol;
using Xunit;

namespace NeowMind.Host.Tests;

/// <summary>实体和候选动作的联动截断：规则见设计文档"截断"一节。</summary>
public class FrameAssemblerTests
{
    private const int EntityLimit = 192;
    private const int CandidateLimit = 128;

    [Fact]
    public void 多出一条实体时舍掉没人指的那条_被指的牌仍然可选()
    {
        // 玩家、191 张没人指的牌堆记录，第 193 条是唯一被候选动作指着的那张牌。
        List<EntityDraft> entities = [new EntityDraft(EntityKind.Player, 2)];
        for (int i = 0; i < 191; i++)
        {
            entities.Add(new EntityDraft(EntityKind.PileRecord, 100 + i, Zone.Deck));
        }
        entities.Add(new EntityDraft(EntityKind.PileRecord, 999, Zone.Deck));
        CandidateDraft[] candidates = [new(CandidateCategory.PickCard, First: 192), new(CandidateCategory.Skip)];

        Frame frame = Assemble(entities, candidates);

        Assert.True(frame.Overflow);
        Assert.Equal(193, frame.Globals[GlobalField.EntitiesBeforeTruncation]);
        Assert.Equal(EntityLimit, frame.Globals[GlobalField.EntityCount]);
        Assert.Equal(2, frame.Globals[GlobalField.CandidateCount]);
        int pointer = frame.Candidate(0)[CandidateField.FirstPointer];
        Assert.InRange(pointer, 0, EntityLimit - 1);
        Assert.Equal(999, frame.Entity(pointer)[EntityField.VocabularyId]);
        Assert.Equal([0, 1], frame.KeptCandidates);
    }

    [Fact]
    public void 必须舍掉候选动作时_留下的每个候选动作的指针都指向帧里的记录()
    {
        // 300 张各不相同的牌，每张一个候选动作：实体上限先到，后面的候选动作整个不留。
        List<EntityDraft> entities = [new EntityDraft(EntityKind.Player, 2)];
        List<CandidateDraft> candidates = [];
        for (int i = 0; i < 300; i++)
        {
            entities.Add(new EntityDraft(EntityKind.PileRecord, 100 + i, Zone.Deck));
            candidates.Add(new CandidateDraft(CandidateCategory.PickCard, First: i + 1));
        }

        Frame frame = Assemble(entities, candidates.ToArray());

        Assert.True(frame.Overflow);
        Assert.Equal(300, frame.Globals[GlobalField.CandidatesBeforeTruncation]);
        int kept = frame.Globals[GlobalField.CandidateCount];
        Assert.InRange(kept, 2, CandidateLimit);
        for (int i = 0; i < kept; i++)
        {
            int pointer = frame.Candidate(i)[CandidateField.FirstPointer];
            Assert.InRange(pointer, 0, frame.Globals[GlobalField.EntityCount] - 1);
            // 帧里第 i 个候选动作是截断前的第 KeptCandidates[i] 个，它指的应当还是原来那张牌。
            Assert.Equal(100 + frame.KeptCandidates[i], frame.Entity(pointer)[EntityField.VocabularyId]);
        }
    }

    [Fact]
    public void 候选动作的依赖带着归属链一起留()
    {
        // 意图归属于敌人；能力归属于敌人。指向能力的候选动作要把能力和它的敌人都留下，指针随截断改写。
        List<EntityDraft> entities =
        [
            new EntityDraft(EntityKind.Player, 2),
            new EntityDraft(EntityKind.Relic, 50),
            new EntityDraft(EntityKind.Enemy, 60),
            new EntityDraft(EntityKind.Power, 70, owner: 2),
        ];
        Frame frame = Assemble(entities, [new CandidateDraft(CandidateCategory.PlayCard, First: 3, Second: 2), new CandidateDraft(CandidateCategory.EndTurn)], entityLimit: 3);

        Assert.True(frame.Overflow);
        Assert.Equal(3, frame.Globals[GlobalField.EntityCount]);
        ReadOnlySpan<int> candidate = frame.Candidate(0);
        ReadOnlySpan<int> power = frame.Entity(candidate[CandidateField.FirstPointer]);
        Assert.Equal(70, power[EntityField.VocabularyId]);
        Assert.Equal(candidate[CandidateField.SecondPointer], power[EntityField.Owner]);
        Assert.Equal(60, frame.Entity(power[EntityField.Owner])[EntityField.VocabularyId]);
    }

    [Fact]
    public void 整包选的选项带着全部成员_放不下就整个不留()
    {
        // 两个包各三张牌。实体上限只够玩家加一个完整的包：第二个包整个不留，不留半个。
        List<EntityDraft> entities = [new EntityDraft(EntityKind.Player, 2)];
        foreach (int option in (ReadOnlySpan<int>)[1, 5])
        {
            entities.Add(new EntityDraft(EntityKind.Option, 10 + option, Zone.Offered));
            for (int member = 0; member < 3; member++)
            {
                entities.Add(new EntityDraft(EntityKind.OptionMember, 20 + option + member, Zone.Offered, owner: option));
            }
        }
        CandidateDraft[] candidates = [new(CandidateCategory.PickOption, First: 1), new(CandidateCategory.PickOption, First: 5), new(CandidateCategory.Skip)];

        Frame frame = Assemble(entities, candidates, entityLimit: 6);

        Assert.Equal([0, 2], frame.KeptCandidates);
        Assert.Equal(5, frame.Globals[GlobalField.EntityCount]);
        int option0 = frame.Candidate(0)[CandidateField.FirstPointer];
        int members = 0;
        for (int i = 0; i < frame.Globals[GlobalField.EntityCount]; i++)
        {
            if (frame.Entity(i)[EntityField.Kind] == (int)EntityKind.OptionMember)
            {
                Assert.Equal(option0, frame.Entity(i)[EntityField.Owner]);
                members++;
            }
        }
        Assert.Equal(3, members);
    }

    [Fact]
    public void 连两个完整候选动作都放不下时报格式容量不足()
    {
        // 两个候选动作各要 150 条自己的记录，上限 192 只放得下一个。
        List<EntityDraft> entities = [new EntityDraft(EntityKind.Player, 2)];
        List<CandidateDraft> candidates = [];
        foreach (int option in (ReadOnlySpan<int>)[1, 151])
        {
            entities.Add(new EntityDraft(EntityKind.Option, 10, Zone.Offered));
            for (int member = 0; member < 149; member++)
            {
                entities.Add(new EntityDraft(EntityKind.OptionMember, 20, Zone.Offered, owner: option));
            }
            candidates.Add(new CandidateDraft(CandidateCategory.PickOption, First: option));
        }

        Assert.Throws<FrameCapacityException>(() => Assemble(entities, candidates.ToArray()));
    }

    [Fact]
    public void 基本记录超过上限时报格式容量不足()
    {
        List<EntityDraft> entities = [new EntityDraft(EntityKind.Player, 2)];
        for (int i = 0; i < EntityLimit; i++)
        {
            entities.Add(new EntityDraft(EntityKind.Enemy, 3));
        }

        Assert.Throws<FrameCapacityException>(() => Assemble(entities, [new CandidateDraft(CandidateCategory.EndTurn)]));
    }

    [Fact]
    public void 没超上限时原样装进去_不置溢出标志()
    {
        EntityDraft hand = new(EntityKind.HandCard, 300, Zone.Hand, auxiliaryId: 7);
        hand.Values[EntityValue.CardCost] = -1;
        hand.Values[EntityValue.HandPreviewDamage] = Wire.Absent;
        List<EntityDraft> entities = [new EntityDraft(EntityKind.Player, 2), hand];
        Fact[] facts = [new Fact(FactKind.EnteredFloor, 0, 3)];

        Frame frame = Assemble(entities, [new CandidateDraft(CandidateCategory.PlayCard, First: 1, Value0: 9), new CandidateDraft(CandidateCategory.EndTurn)], facts: facts);

        Assert.False(frame.Overflow);
        Assert.Equal(0, frame.Globals[GlobalField.Overflow]);
        Assert.Equal(1, frame.Globals[GlobalField.FactCount]);
        Assert.Equal([(int)FactKind.EnteredFloor, 0, 3], frame.Fact(0).ToArray());
        ReadOnlySpan<int> entity = frame.Entity(1);
        Assert.Equal((int)EntityKind.HandCard, entity[EntityField.Kind]);
        Assert.Equal((int)Zone.Hand, entity[EntityField.Zone]);
        Assert.Equal(-1, entity[EntityField.Owner]);
        Assert.Equal(7, entity[EntityField.AuxiliaryId]);
        // 哨兵值照原样传：费用 -1 和"没有值"都不改写。
        Assert.Equal(-1, entity[EntityField.FirstValue + EntityValue.CardCost]);
        Assert.Equal(Wire.Absent, entity[EntityField.FirstValue + EntityValue.HandPreviewDamage]);
        Assert.Equal(9, frame.Candidate(0)[CandidateField.FirstValue + CandidateField.PlayDamageValue]);
        // 没用到的位置全是 0：种类 0 就是补齐。
        Assert.Equal((int)EntityKind.Padding, frame.Entity(2)[EntityField.Kind]);
        Assert.Equal((int)CandidateCategory.Padding, frame.Candidate(2)[CandidateField.Category]);
    }

    private static Frame Assemble(
        List<EntityDraft> entities,
        CandidateDraft[] candidates,
        int entityLimit = EntityLimit,
        int candidateLimit = CandidateLimit,
        Fact[]? facts = null)
    {
        FrameAssembler assembler = new(entityLimit, candidateLimit);
        int[] globals = new int[Wire.GlobalFieldCount];
        byte[] payload = new byte[assembler.StepBytes];
        bool overflow = assembler.Assemble(globals, facts ?? [], entities.ToArray(), candidates, payload);
        return new Frame(payload, entityLimit, overflow, assembler.KeptCandidates.ToArray());
    }

    /// <summary>按帧的布局读回一帧，用来对照装进去的东西。</summary>
    private sealed class Frame(byte[] payload, int entityLimit, bool overflow, int[] keptCandidates)
    {
        private readonly int[] _values = Decode(payload);

        public bool Overflow { get; } = overflow;

        public int[] KeptCandidates { get; } = keptCandidates;

        public ReadOnlySpan<int> Globals => _values.AsSpan(0, Wire.GlobalFieldCount);

        public ReadOnlySpan<int> Fact(int index) => _values.AsSpan(Wire.GlobalFieldCount + (index * Wire.FactFieldCount), Wire.FactFieldCount);

        public ReadOnlySpan<int> Entity(int index) => _values.AsSpan(EntityBase + (index * Wire.EntityFieldCount), Wire.EntityFieldCount);

        public ReadOnlySpan<int> Candidate(int index)
        {
            return _values.AsSpan(EntityBase + (entityLimit * Wire.EntityFieldCount) + (index * Wire.CandidateFieldCount), Wire.CandidateFieldCount);
        }

        private static int EntityBase => Wire.GlobalFieldCount + (Wire.FactSlotCount * Wire.FactFieldCount);

        private static int[] Decode(byte[] payload)
        {
            int[] values = new int[payload.Length / sizeof(int)];
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = BinaryPrimitives.ReadInt32LittleEndian(payload.AsSpan(i * sizeof(int)));
            }
            return values;
        }
    }
}
