namespace NeowMind.Protocol;

/// <summary>
/// 帧格式的常量。全部整数按小端序。各字段的含义见 docs/host-design.md；
/// 这里的编号一经发布只追加，不改已有编号的含义。
/// </summary>
public static class Wire
{
    /// <summary>每条消息开头的四个字节："NWMH"。</summary>
    public const uint Magic = 0x484D574E;

    /// <summary>格式版本。填进空位也加 1：同一局面的帧内容变了，旧的对局记录要用对应版本的宿主重走。</summary>
    public const ushort FormatVersion = 7;

    /// <summary>消息头的字节数：魔数、格式版本、消息种类、载荷字节数、序号。</summary>
    public const int HeaderBytes = 16;

    /// <summary>"这个字段在这里不适用或没有值"。与游戏自己的哨兵值（例如费用 -1）不同，后者照原样传。</summary>
    public const int Absent = int.MinValue;

    /// <summary>词表编号 0：补齐。</summary>
    public const int PaddingId = 0;

    /// <summary>词表编号 1：未知编号。</summary>
    public const int UnknownId = 1;

    /// <summary>词表里第一个真实条目的编号。</summary>
    public const int FirstVocabularyId = 2;

    public const int DefaultEntityLimit = 192;
    public const int DefaultCandidateLimit = 128;

    public const int GlobalFieldCount = 40;
    public const int EntityFieldCount = 20;
    public const int EntityValueCount = 15;
    public const int CandidateFieldCount = 8;
    public const int CandidateValueCount = 3;
    public const int FactSlotCount = 8;
    public const int FactFieldCount = 3;

    // 各定长消息的载荷字节数。都比现有字段占的多，空着的字节填 0，留给以后追加的字段。
    public const int SeedBytes = 16;
    public const int StartRunBytes = 64;
    public const int ActionBytes = 16;
    public const int OutcomeBytes = 256;
    public const int FaultBytes = 256;
    public const int HelloFixedBytes = 384;
    public const int QuotaBytes = 16;
    public const int ReceiptBytes = 48;

    /// <summary>一帧的载荷字节数，由握手里给的两个上限决定。</summary>
    public static int StepBytes(int entityLimit, int candidateLimit)
    {
        return sizeof(int) * (GlobalFieldCount + FactSlotCount * FactFieldCount + entityLimit * EntityFieldCount + candidateLimit * CandidateFieldCount);
    }
}

/// <summary>消息种类。</summary>
public enum MessageType : ushort
{
    /// <summary>宿主到客户端，连接后发一次：握手。</summary>
    Hello = 1,

    /// <summary>客户端到宿主：开一局。</summary>
    StartRun = 2,

    /// <summary>宿主到客户端：一个决策点的帧。</summary>
    Step = 3,

    /// <summary>客户端到宿主：选哪个候选动作。</summary>
    Action = 4,

    /// <summary>宿主到客户端：这一局的结局。</summary>
    Outcome = 5,

    /// <summary>宿主到客户端：宿主停下的原因，之后宿主退出。</summary>
    Fault = 6,

    /// <summary>格式版本 6 追加。客户端到宿主：给一台等着额度的宿主追加计步额度。</summary>
    Quota = 7,

    /// <summary>格式版本 6 追加。宿主到客户端：完成回执。额度用完、停在动作之前时发，之后宿主等一条额度消息。</summary>
    Receipt = 8,
}

/// <summary>决策场合。</summary>
public enum Occasion
{
    None = 0,
    Combat = 1,
    EventOption = 2,
    Map = 3,
    CardSelection = 4,
    CardReward = 5,

    /// <summary>一组奖励：一次拿一项，或者带着没拿的离开。</summary>
    Rewards = 6,

    /// <summary>格式版本 3 追加：整包选牌，几包里选一包。每包是一个选项，包里的牌是它的选项成员。</summary>
    Bundle = 7,

    /// <summary>格式版本 4 追加：休息点，选一项，或者已经做过一项之后离开。</summary>
    RestSite = 8,

    /// <summary>格式版本 4 追加：商店，买一件、删一张牌，或者离开。</summary>
    Shop = 9,

    /// <summary>格式版本 4 追加：宝箱打开之后，拿一件遗物或者跳过。</summary>
    Treasure = 10,
}

/// <summary>实体记录的种类。充能球、星、友方生物只占编号，本格式版本不写它们的编码。</summary>
public enum EntityKind
{
    Padding = 0,
    Player = 1,
    Enemy = 2,
    Intent = 3,
    Power = 4,
    HandCard = 5,
    PileRecord = 6,
    Relic = 7,
    Potion = 8,
    Option = 9,
    OptionMember = 10,
    MapPoint = 11,
    Orb = 12,
    Star = 13,
    Ally = 14,
}

/// <summary>实体所在的区域。</summary>
public enum Zone
{
    None = 0,
    Hand = 1,
    DrawPile = 2,
    DiscardPile = 3,
    ExhaustPile = 4,
    Deck = 5,
    PlayPile = 6,
    Offered = 7,
}

/// <summary>候选动作的类别。</summary>
public enum CandidateCategory
{
    Padding = 0,
    PlayCard = 1,
    EndTurn = 2,
    UsePotion = 3,
    DiscardPotion = 4,
    PickCard = 5,
    Confirm = 6,
    Skip = 7,
    Cancel = 8,
    PickOption = 9,
    TravelToMapPoint = 10,
    LeaveOrContinue = 11,
}

/// <summary>选牌是选来做什么的。</summary>
public enum SelectionPurpose
{
    None = 0,
    Other = 1,
    Discard = 2,
    Exhaust = 3,
    Upgrade = 4,
    Transform = 5,
    Enchant = 6,
    Remove = 7,
    Obtain = 8,
}

/// <summary>公开奖励事实的种类。</summary>
public enum FactKind
{
    None = 0,

    /// <summary>到了新的一层。值一：第几幕（从 0 起）；值二：整局的层数。</summary>
    EnteredFloor = 1,

    /// <summary>打赢了一个 Boss。值一：遭遇的词表编号；值二：第几幕（从 0 起）。</summary>
    DefeatedBoss = 2,
}

/// <summary>一局怎么结束。</summary>
public enum EndReason
{
    None = 0,
    Victory = 1,
    Death = 2,

    /// <summary>触顶：到了开局时给的单局步数上限。</summary>
    StepLimit = 3,
}

/// <summary>宿主停下的原因。</summary>
public enum FaultCode
{
    None = 0,

    /// <summary>格式容量不足：基本记录或两个完整的候选动作装不进帧。</summary>
    FrameCapacity = 1,

    /// <summary>客户端发来的消息不合协议。</summary>
    Protocol = 2,

    /// <summary>宿主内部错误。</summary>
    Internal = 3,
}

/// <summary>全局字段在帧里的下标。</summary>
public static class GlobalField
{
    public const int Step = 0;
    public const int Occasion = 1;
    public const int Ascension = 2;
    public const int ActIndex = 3;
    public const int TotalFloor = 4;
    public const int ActFloor = 5;
    public const int ActBoss = 6;
    public const int InCombat = 7;
    public const int TurnNumber = 8;
    public const int AttacksPlayedThisTurn = 9;
    public const int SkillsPlayedThisTurn = 10;
    public const int PowersPlayedThisTurn = 11;
    public const int CardsPlayedThisCombat = 12;
    public const int IntentDamageTotal = 13;
    public const int IntentDamageMinusBlock = 14;
    public const int SelectionSource = 15;
    public const int SelectionPurpose = 16;
    public const int SelectionMin = 17;
    public const int SelectionMax = 18;
    public const int SelectionCount = 19;
    public const int Overflow = 20;
    public const int EntityCount = 21;
    public const int CandidateCount = 22;
    public const int EntitiesBeforeTruncation = 23;
    public const int CandidatesBeforeTruncation = 24;
    public const int AutoStepsSinceLastFrame = 25;
    public const int FactCount = 26;

    // 格式版本 2 追加：游戏的战斗历史里，官方内容会读、而上面没有的量。只在战斗中有值。
    public const int CardsPlayedThisTurn = 27;
    public const int CardsExhaustedThisTurn = 28;
    public const int EtherealPlaysThisCombat = 29;
    public const int EnergySpentThisTurn = 30;
    public const int StatusCardsDrawnThisTurn = 31;
    public const int HpLossesThisTurn = 32;
    public const int HpLossesThisCombat = 33;
    public const int DoomAppliedThisTurn = 34;
    public const int LastAttackPlayedThisTurn = 35;
}

/// <summary>实体记录里各字段的下标。前五个是公共字段，其后是数值。</summary>
public static class EntityField
{
    public const int Kind = 0;
    public const int VocabularyId = 1;
    public const int Zone = 2;
    public const int Owner = 3;
    public const int AuxiliaryId = 4;
    public const int FirstValue = 5;
}

/// <summary>各种实体的数值下标（从 <see cref="EntityField.FirstValue" /> 起算）。</summary>
public static class EntityValue
{
    // 带一张牌的记录（手牌、牌堆记录、是牌的选项、选项成员）共用的六个；附魔的编号放在辅助编号里。
    public const int CardCost = 0;
    public const int CardCostsX = 1;
    public const int CardUpgradeLevel = 2;
    public const int CardEnchantmentAmount = 3;
    public const int CardAffliction = 4;
    public const int CardAfflictionAmount = 5;

    // 带一张牌的四种记录共用的三个（格式版本 7 填进空位）：牌面上各数值变量相对内容表里同一张卡、同一升级级数的差。
    // 伤害变量、格挡变量各一格，其余数值变量的差加在一起占一格；没变或没有这种变量时是 0。
    public const int CardDamageChange = 12;
    public const int CardBlockChange = 13;
    public const int CardOtherChange = 14;

    public const int HandPlayable = 6;
    public const int HandPreviewDamage = 7;
    public const int HandPreviewBlock = 8;
    public const int HandSelected = 9;
    public const int HandPlayedThisTurn = 10;

    public const int PileCount = 6;
    public const int PilePlayedThisTurn = 7;
    public const int PileSelectedCount = 9;

    public const int OptionAmount = 6;
    public const int OptionLocked = 7;
    public const int OptionDeclaredDamage = 8;
    public const int OptionSelected = 9;
    public const int OptionDeclaredMaxHpLoss = 10;
    public const int OptionNamedRelic = 11;

    public const int MemberCount = 6;

    public const int PlayerHp = 0;
    public const int PlayerMaxHp = 1;
    public const int PlayerGold = 2;
    public const int PlayerPotionSlots = 3;
    public const int PlayerBlock = 4;
    public const int PlayerEnergy = 5;
    public const int PlayerMaxEnergy = 6;

    public const int EnemyHp = 0;
    public const int EnemyMaxHp = 1;
    public const int EnemyBlock = 2;
    public const int EnemyLastMove = 3;
    public const int EnemyMoveBeforeLast = 4;
    public const int EnemyMoveTwoBeforeLast = 5;
    public const int EnemyAttackedThisTurn = 6;

    public const int IntentSingleDamage = 0;
    public const int IntentHits = 1;

    public const int PowerAmount = 0;

    public const int RelicShowsCounter = 0;
    public const int RelicCounter = 1;

    public const int PotionSlot = 0;

    public const int MapRow = 0;
    public const int MapColumn = 1;
    public const int MapVisited = 2;
    public const int MapCurrent = 3;
    public const int MapChildColumns = 4;
}

/// <summary>候选动作里各字段的下标。</summary>
public static class CandidateField
{
    public const int Category = 0;
    public const int FirstPointer = 1;
    public const int SecondPointer = 2;
    public const int FirstValue = 3;

    /// <summary>出牌：对第二个指针指的目标计入修正后的伤害。</summary>
    public const int PlayDamageValue = 0;
}
