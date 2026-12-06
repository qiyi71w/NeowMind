using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using NeowMind.Protocol;

namespace NeowMind.Host.Observation;

/// <summary>一个候选动作在游戏里对应什么。绑定只留在宿主进程内，不进帧。</summary>
internal enum BindingKind
{
    PlayCard,
    EndTurn,
    UsePotion,
    DiscardPotion,
    PickCard,
    Confirm,
    Skip,
    Cancel,
    PickEventOption,
    PickRewardCard,
    PickRewardAlternative,
    Travel,
    TakeReward,
    LeaveRewards,
    PickBundle,
    PickRestOption,
    BuyShopEntry,
    OpenChest,
    PickTreasureRelic,
    SkipTreasureRelic,

    /// <summary>离开休息点或商店，之后是地图。</summary>
    LeaveRoom,
}

/// <summary>
/// 候选动作到原版实例的绑定。<see cref="Label" /> 是它的公开描述，写进对局记录，重走时拿来核对。
/// </summary>
internal readonly record struct Binding(
    BindingKind Kind,
    string Label,
    CardModel? Card = null,
    PotionModel? Potion = null,
    Creature? Target = null,
    MapPoint? MapPoint = null,
    MegaCrit.Sts2.Core.Rewards.Reward? Reward = null,
    int Index = 0,
    RestSiteOption? RestOption = null,
    MerchantEntry? ShopEntry = null);

/// <summary>一个决策点：全局字段、截断前的实体记录和候选动作，以及每个候选动作的绑定。逐个决策复用。</summary>
internal sealed class DecisionPoint
{
    public readonly int[] Globals = new int[Wire.GlobalFieldCount];
    public readonly List<EntityDraft> Entities = [];
    public readonly List<CandidateDraft> Candidates = [];
    public readonly List<Binding> Bindings = [];

    public Occasion Occasion => (Occasion)Globals[GlobalField.Occasion];

    /// <summary>选牌场合：这次进行中的选牌。</summary>
    public SelectionState? Selection { get; set; }

    /// <summary>一组奖励的场合：这组奖励。</summary>
    public MegaCrit.Sts2.Core.Rewards.RewardsSet? Rewards { get; set; }

    /// <summary>一组奖励的场合：这组是不是终结的（要点"继续"才离开，离开时没领的不算跳过）。</summary>
    public bool RewardsTerminal { get; set; }

    /// <summary>选牌奖励的场合：游戏摆出的牌（选牌奖励界面上的那几张）。</summary>
    public IReadOnlyList<CardCreationResult>? CardRewardOptions { get; set; }

    /// <summary>选牌奖励的场合：游戏给的替代选项（跳过等），顺序同候选动作。</summary>
    public IReadOnlyList<CardRewardAlternative>? CardRewardAlternatives { get; set; }

    public void Clear()
    {
        Array.Clear(Globals);
        Entities.Clear();
        Candidates.Clear();
        Bindings.Clear();
        Selection = null;
        Rewards = null;
        RewardsTerminal = false;
        CardRewardOptions = null;
        CardRewardAlternatives = null;
    }

    public void Add(CandidateDraft candidate, Binding binding)
    {
        Candidates.Add(candidate);
        Bindings.Add(binding);
    }
}

/// <summary>一次进行中的选牌：游戏给的可选牌（按游戏给的顺序）、张数要求和已经选了的。</summary>
internal sealed class SelectionState(Game.SelectionRequest request, List<CardModel> options, int minSelect, int maxSelect)
{
    public Game.SelectionRequest Request { get; } = request;

    public List<CardModel> Options { get; } = options;

    public int MinSelect { get; } = minSelect;

    public int MaxSelect { get; } = maxSelect;

    public List<CardModel> Picked { get; } = [];

    public bool CanConfirm => Picked.Count >= MinSelect || Picked.Count == Options.Count;

    public bool CanPickMore => Picked.Count < MaxSelect && Picked.Count < Options.Count;
}
