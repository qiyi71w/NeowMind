using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.ValueProps;
using NeowMind.Host.Game;
using NeowMind.Protocol;

namespace NeowMind.Host.Observation;

/// <summary>
/// 把一个决策点编成实体记录和候选动作。信息边界在这里执行：只读屏幕上此刻显示的、本局之前显示过的，
/// 以及由这两者按规则确定地算出的数（ADR 0002）。读了哪些成员逐条列在设计文档里，供人工核对。
///
/// 不读的：抽牌堆的顺序、种子和各随机流、敌人下一招的内部编号、"?" 房间的真实类型、还没显示的奖励和遭遇。
/// 牌堆一律按公开状态分组、按组的键排序后给出，与堆里的顺序无关。
/// </summary>
internal sealed class ObservationEncoder(Vocabulary vocabulary, CardLevels cardLevels)
{
    // 特殊选牌奖励（例如还回被偷的牌）上画着的那张牌：屏幕上显示，游戏对象上没有公开的读法。
    private static readonly AccessTools.FieldRef<SpecialCardReward, CardModel?> SpecialCard =
        AccessTools.FieldRefAccess<SpecialCardReward, CardModel?>("_card");

    // 这场战斗建出的全部牌，按建出的先后（开战时按牌组的先后复制进来，在洗牌之前；之后按生成的先后）：游戏没有公开的读法。
    // 只用来给公开状态相同的几张定绑定的先后，不进帧。
    private static readonly AccessTools.FieldRef<CombatState, List<CardModel>> CombatCards =
        AccessTools.FieldRefAccess<CombatState, List<CardModel>>("_allCards");

    // 有记录的生物和它的记录下标，按记录的先后：玩家，然后是活着的敌人。
    private readonly List<(Creature Creature, int Entity)> _creatures = [];
    private readonly Dictionary<CardModel, int> _cardIndex = [];
    private readonly Dictionary<PotionModel, int> _potionIndex = [];
    private readonly Dictionary<MonsterModel, (int Last, int BeforeLast, int TwoBeforeLast)> _performedMoves = [];
    // 本回合打出过的牌，值是它最后一次打出在战斗历史里的下标。
    private readonly Dictionary<CardModel, int> _lastPlayThisTurn = [];
    private readonly Dictionary<Creature, int> _attackedThisTurn = [];
    private readonly List<(CardKey Key, CardModel Card)> _pileScratch = [];
    private readonly List<(int Entity, int Created, CardModel Card)> _pickScratch = [];
    private readonly Dictionary<MapPoint, int> _mapPointIndex = [];

    // 跟踪从抽牌堆出来的牌（见 WatchCombat）。_ambiguous 是玩家分不清"本回合打出过没有"的牌，
    // 值是标记时战斗历史的条数和玩家的回合数；之后再被打出就又分得清了。
    private readonly HashSet<CardModel> _inDrawPile = [];
    private readonly Dictionary<CardModel, (int Entries, int Turn)> _ambiguous = [];
    private readonly List<CardModel> _leavingGroup = [];
    private Player? _watched;
    private int _turn;

    /// <summary>
    /// 一场战斗开始时调：看着玩家的五个战斗牌堆，记下哪些牌离开了抽牌堆。
    /// 抽牌堆的顺序看不到，从里面出来的牌玩家只认得它的公开状态；堆里同样公开状态的牌打出与否不一样时，
    /// 就分不清出来的是哪一张，留在堆里的也一样。
    /// </summary>
    public void WatchCombat(Player me)
    {
        StopWatching();
        PlayerCombatState fight = me.PlayerCombatState!;
        _watched = me;
        _inDrawPile.UnionWith(fight.DrawPile.Cards);
        fight.DrawPile.CardAdded += OnDrawPileCardAdded;
        fight.Hand.CardAdded += OnOtherPileCardAdded;
        fight.DiscardPile.CardAdded += OnOtherPileCardAdded;
        fight.ExhaustPile.CardAdded += OnOtherPileCardAdded;
        fight.PlayPile.CardAdded += OnOtherPileCardAdded;
    }

    /// <summary>不再看着上一场战斗的牌堆。</summary>
    public void StopWatching()
    {
        if (_watched?.PlayerCombatState is { } fight)
        {
            fight.DrawPile.CardAdded -= OnDrawPileCardAdded;
            fight.Hand.CardAdded -= OnOtherPileCardAdded;
            fight.DiscardPile.CardAdded -= OnOtherPileCardAdded;
            fight.ExhaustPile.CardAdded -= OnOtherPileCardAdded;
            fight.PlayPile.CardAdded -= OnOtherPileCardAdded;
        }
        _watched = null;
        _inDrawPile.Clear();
        _ambiguous.Clear();
    }

    private void OnDrawPileCardAdded(CardModel card)
    {
        _inDrawPile.Add(card);
    }

    // 一张牌出现在别的牌堆里：要是它原来在抽牌堆里，就是刚从抽牌堆出来（抽到、被拿走、被消耗……）。
    private void OnOtherPileCardAdded(CardModel card)
    {
        if (!_inDrawPile.Remove(card) || _watched?.PlayerCombatState is not { } fight || CombatManager.Instance.DebugOnlyGetState() is not { } combat)
        {
            return;
        }
        CardKey key = CardKey.Of(vocabulary, card, selectable: false, playedThisTurn: Wire.Absent);
        _leavingGroup.Clear();
        _leavingGroup.Add(card);
        foreach (CardModel other in fight.DrawPile.Cards)
        {
            if (CardKey.Of(vocabulary, other, selectable: false, playedThisTurn: Wire.Absent) == key)
            {
                _leavingGroup.Add(other);
            }
        }
        ReadPlaysThisTurn(combat, _watched);
        int turn = fight.TurnNumber;
        int? status = null;
        bool mixed = false;
        foreach (CardModel member in _leavingGroup)
        {
            int played = PlayedThisTurn(member, turn);
            if (played == Wire.Absent || (status != null && status != played))
            {
                mixed = true;
                break;
            }
            status = played;
        }
        if (mixed)
        {
            int entries = CombatManager.Instance.History.Entries.Count();
            foreach (CardModel member in _leavingGroup)
            {
                _ambiguous[member] = (entries, turn);
            }
        }
    }

    private void ReadPlaysThisTurn(CombatState combat, Player me)
    {
        _lastPlayThisTurn.Clear();
        int index = 0;
        foreach (CombatHistoryEntry entry in CombatManager.Instance.History.Entries)
        {
            if (entry is CardPlayFinishedEntry play && play.CardPlay.Player == me && play.HappenedThisTurn(combat))
            {
                _lastPlayThisTurn[play.CardPlay.Card] = index;
            }
            index++;
        }
    }

    // 这张牌本回合打出过没有：1、0，或者玩家分不清时没有值。
    private int PlayedThisTurn(CardModel card, int turn)
    {
        bool played = _lastPlayThisTurn.TryGetValue(card, out int lastPlay);
        if (_ambiguous.TryGetValue(card, out (int Entries, int Turn) mark) && mark.Turn == turn && !(played && lastPlay >= mark.Entries))
        {
            return Wire.Absent;
        }
        return played ? 1 : 0;
    }

    /// <summary>战斗里轮到玩家出牌。</summary>
    public void EncodeCombat(DecisionPoint point, RunState run, Player me)
    {
        Begin(point, Occasion.Combat, run, me, selection: null);
        CombatState combat = CombatManager.Instance.DebugOnlyGetState()!;

        point.Add(new CandidateDraft(CandidateCategory.EndTurn), new Binding(BindingKind.EndTurn, "end_turn"));

        IReadOnlyList<CardModel> hand = me.PlayerCombatState!.Hand.Cards;
        for (int i = 0; i < hand.Count; i++)
        {
            CardModel card = hand[i];
            if (!card.CanPlay())
            {
                continue;
            }
            int cardEntity = _cardIndex[card];
            if (card.TargetType is TargetType.AnyEnemy or TargetType.AnyAlly)
            {
                foreach (Creature target in combat.Creatures)
                {
                    // 没有记录的生物（友方生物在本格式版本里不编码）不能当目标给出。
                    if (TryGetCreatureEntity(target, out int targetEntity) && card.IsValidTarget(target) && card.CanPlayTargeting(target))
                    {
                        int damage = PreviewDamage(card, target);
                        point.Add(
                            new CandidateDraft(CandidateCategory.PlayCard, cardEntity, targetEntity, damage),
                            new Binding(BindingKind.PlayCard, $"play {card.Id}[{i}] > {Describe(combat, target)}", Card: card, Target: target));
                    }
                }
                PreviewDamage(card, null);
            }
            else if (card.IsValidTarget(null) && card.CanPlayTargeting(null))
            {
                point.Add(
                    new CandidateDraft(CandidateCategory.PlayCard, cardEntity, -1, Wire.Absent),
                    new Binding(BindingKind.PlayCard, $"play {card.Id}[{i}]", Card: card));
            }
        }
        AddPotionCandidates(point, me, combat);
    }

    /// <summary>事件给出了选项。</summary>
    public void EncodeEvent(DecisionPoint point, RunState run, Player me, EventModel gameEvent)
    {
        Begin(point, Occasion.EventOption, run, me, selection: null);
        int eventId = vocabulary.Model(gameEvent.Id);
        IReadOnlyList<EventOption> options = gameEvent.CurrentOptions;
        for (int i = 0; i < options.Count; i++)
        {
            EventOption option = options[i];
            (string key, ModelId? namedRelic) = OptionIdentity(option);
            EntityDraft entity = new(EntityKind.Option, vocabulary.EventOption(key), Zone.Offered, auxiliaryId: eventId);
            SetNoCard(ref entity);
            entity.Values[EntityValue.OptionAmount] = Wire.Absent;
            entity.Values[EntityValue.OptionLocked] = option.IsLocked ? 1 : 0;
            // 选项声明的伤害和最大生命损失在游戏对象上不是数，只是一个"会不会致死"的判断，这里给不出。
            entity.Values[EntityValue.OptionDeclaredDamage] = Wire.Absent;
            entity.Values[EntityValue.OptionDeclaredMaxHpLoss] = Wire.Absent;
            entity.Values[EntityValue.OptionNamedRelic] = namedRelic is { } relic ? vocabulary.Model(relic) : vocabulary.Model(option.Relic);
            point.Entities.Add(entity);
            if (!option.IsLocked)
            {
                point.Add(
                    new CandidateDraft(CandidateCategory.PickOption, point.Entities.Count - 1),
                    new Binding(BindingKind.PickEventOption, namedRelic == null ? $"option {key}" : $"option {key} {namedRelic}", Index: i));
            }
        }
        AddPotionCandidates(point, me, combat: null);
    }

    /// <summary>
    /// 选项在词表里的键，和它点名的遗物。几乎所有选项的键都是事件表里的键。DollRoom 拿玩偶的选项把遗物名的译文当键（随语言变），
    /// 标题是遗物表里那件遗物的名字、描述是事件表里的同一条：键取描述的那一条（去掉 ".description"），点名的遗物是标题所指的那一件。
    /// </summary>
    private static (string Key, ModelId? NamedRelic) OptionIdentity(EventOption option)
    {
        const string descriptionSuffix = ".description";
        if (option.Title is { LocTable: "relics" } title && RelicsByTitleKey.Value.TryGetValue(title.LocEntryKey, out ModelId? relic)
            && option.Description is { LocTable: "events" } description && description.LocEntryKey.EndsWith(descriptionSuffix, StringComparison.Ordinal))
        {
            return (description.LocEntryKey[..^descriptionSuffix.Length], relic);
        }
        return (option.TextKey, null);
    }

    // 遗物表里每件遗物名字的条目 → 那件遗物。
    private static readonly Lazy<Dictionary<string, ModelId>> RelicsByTitleKey =
        new(static () => ModelDb.All.OfType<RelicModel>().ToDictionary(static relic => relic.Title.LocEntryKey, static relic => relic.Id, StringComparer.Ordinal));

    /// <summary>在地图上选下一个地图点。</summary>
    public void EncodeMap(DecisionPoint point, RunState run, Player me, IReadOnlyList<MapPoint> travelable)
    {
        Begin(point, Occasion.Map, run, me, selection: null);
        foreach (MapPoint destination in travelable)
        {
            point.Add(
                new CandidateDraft(CandidateCategory.TravelToMapPoint, _mapPointIndex[destination]),
                new Binding(BindingKind.Travel, $"travel {destination.coord.col},{destination.coord.row}", MapPoint: destination));
        }
        AddPotionCandidates(point, me, combat: null);
    }

    /// <summary>选牌进行到一半：还能选哪些、能不能确认、跳过或取消。</summary>
    public void EncodeSelection(DecisionPoint point, RunState run, Player me, SelectionState selection)
    {
        Begin(point, Occasion.CardSelection, run, me, selection);
        point.Selection = selection;
        SelectionRequest request = selection.Request;
        point.Globals[GlobalField.SelectionSource] = SourceOf(request);
        point.Globals[GlobalField.SelectionPurpose] = (int)request.Purpose;
        point.Globals[GlobalField.SelectionMin] = selection.MinSelect;
        point.Globals[GlobalField.SelectionMax] = selection.MaxSelect;
        point.Globals[GlobalField.SelectionCount] = selection.Picked.Count;

        // 不在这一帧任何牌堆里的可选牌（现生成的、或所在的堆这一帧不带）各占一条选项记录。
        foreach (CardModel card in selection.Options)
        {
            if (!_cardIndex.ContainsKey(card))
            {
                EntityDraft entity = new(EntityKind.Option, vocabulary.Model(card.Id), ZoneOf(card.Pile?.Type), auxiliaryId: vocabulary.Model(card.Enchantment));
                SetCard(ref entity, card);
                SetNoOptionNumbers(ref entity);
                entity.Values[EntityValue.OptionSelected] = selection.Picked.Contains(card) ? 1 : 0;
                _cardIndex[card] = point.Entities.Count;
                point.Entities.Add(entity);
            }
        }

        // 不要求手动确认的选择在选满时自己结束；没选满而已够最少张数时可以确认。
        if (selection.CanConfirm && (request.RequiresManualConfirmation || selection.CanPickMore))
        {
            point.Add(new CandidateDraft(CandidateCategory.Confirm), new Binding(BindingKind.Confirm, "confirm"));
        }
        if (request.CanSkip)
        {
            point.Add(new CandidateDraft(CandidateCategory.Skip), new Binding(BindingKind.Skip, "skip"));
        }
        if (request.Cancelable)
        {
            point.Add(new CandidateDraft(CandidateCategory.Cancel), new Binding(BindingKind.Cancel, "cancel"));
        }
        if (!selection.CanPickMore)
        {
            return;
        }

        // 游戏让玩家分别点的每一张各出一个候选动作，绑定到它自己的那张；公开状态相同、并在一条牌堆记录里的几张
        // 指向同一条记录，帧里不给它们造出区别。
        // 候选动作按所指记录的下标排。指向同一条记录的几张不沿用游戏给的先后（抽牌堆的可选牌是按堆里的顺序稳定排序的），
        // 按与堆里顺序无关的先后排：战斗中是这场战斗建出它们的先后，不在战斗中是牌组里的先后。
        IReadOnlyList<CardModel> created = CurrentCombat() is { } combat ? CombatCards(combat) : me.Deck.Cards;
        _pickScratch.Clear();
        foreach (CardModel card in selection.Options)
        {
            if (!selection.Picked.Contains(card))
            {
                _pickScratch.Add((_cardIndex[card], IndexOf(created, card), card));
            }
        }
        _pickScratch.Sort(static (a, b) => a.Entity != b.Entity ? a.Entity.CompareTo(b.Entity) : a.Created.CompareTo(b.Created));
        foreach ((int entity, _, CardModel card) in _pickScratch)
        {
            EntityDraft record = point.Entities[entity];
            point.Add(
                new CandidateDraft(CandidateCategory.PickCard, entity),
                new Binding(BindingKind.PickCard, $"pick {card.Id}+{card.CurrentUpgradeLevel} {record.Zone}#{entity}", Card: card));
        }
    }

    /// <summary>选牌奖励：选一张，或选一个替代选项（跳过等）。</summary>
    public void EncodeCardReward(
        DecisionPoint point,
        RunState run,
        Player me,
        IReadOnlyList<CardCreationResult> cards,
        IReadOnlyList<CardRewardAlternative> alternatives)
    {
        Begin(point, Occasion.CardReward, run, me, selection: null);
        point.Globals[GlobalField.SelectionPurpose] = (int)SelectionPurpose.Obtain;
        point.Globals[GlobalField.SelectionMin] = 0;
        point.Globals[GlobalField.SelectionMax] = 1;
        point.CardRewardOptions = cards;
        point.CardRewardAlternatives = alternatives;
        for (int i = 0; i < cards.Count; i++)
        {
            CardModel card = cards[i].Card;
            EntityDraft entity = new(EntityKind.Option, vocabulary.Model(card.Id), Zone.Offered, auxiliaryId: vocabulary.Model(card.Enchantment));
            SetCard(ref entity, card);
            SetNoOptionNumbers(ref entity);
            point.Entities.Add(entity);
            point.Add(
                new CandidateDraft(CandidateCategory.PickOption, point.Entities.Count - 1),
                new Binding(BindingKind.PickRewardCard, $"reward_card {card.Id}+{card.CurrentUpgradeLevel}", Index: i));
        }
        for (int i = 0; i < alternatives.Count; i++)
        {
            EntityDraft entity = new(EntityKind.Option, vocabulary.CardRewardAlternative(alternatives[i].OptionId), Zone.Offered);
            SetNoCard(ref entity);
            SetNoOptionNumbers(ref entity);
            point.Entities.Add(entity);
            point.Add(
                new CandidateDraft(CandidateCategory.PickOption, point.Entities.Count - 1),
                new Binding(BindingKind.PickRewardAlternative, $"reward_alternative {alternatives[i].OptionId}", Index: i));
        }
    }

    /// <summary>
    /// 整包选牌：几包牌里选一包，一包是一个选项、一个候选动作。包里的牌是这个选项的成员：
    /// 公开状态相同的并成一条带张数，按只由公开状态算出的键排序；同一张卡可以分别出现在两包里。
    /// 选项本身没有自己的编号（给 1，未知），哪一包靠它的成员分清。
    /// </summary>
    public void EncodeBundles(DecisionPoint point, RunState run, Player me, IReadOnlyList<IReadOnlyList<CardModel>> bundles)
    {
        Begin(point, Occasion.Bundle, run, me, selection: null);
        point.Globals[GlobalField.SelectionSource] = Wire.UnknownId;
        point.Globals[GlobalField.SelectionPurpose] = (int)SelectionPurpose.Obtain;
        point.Globals[GlobalField.SelectionMin] = 1;
        point.Globals[GlobalField.SelectionMax] = 1;
        for (int i = 0; i < bundles.Count; i++)
        {
            EntityDraft option = new(EntityKind.Option, Wire.UnknownId, Zone.Offered);
            SetNoCard(ref option);
            SetNoOptionNumbers(ref option);
            int optionIndex = point.Entities.Count;
            point.Entities.Add(option);

            _pileScratch.Clear();
            foreach (CardModel card in bundles[i])
            {
                _pileScratch.Add((CardKey.Of(vocabulary, card, selectable: false, playedThisTurn: Wire.Absent), card));
            }
            _pileScratch.Sort(static (a, b) => a.Key.CompareTo(b.Key));
            for (int j = 0; j < _pileScratch.Count;)
            {
                (CardKey key, CardModel first) = _pileScratch[j];
                EntityDraft member = new(EntityKind.OptionMember, key.Card, Zone.Offered, owner: optionIndex, auxiliaryId: key.Enchantment);
                SetCard(ref member, first);
                int count = 0;
                for (; j < _pileScratch.Count && _pileScratch[j].Key == key; j++)
                {
                    count++;
                }
                member.Values[EntityValue.MemberCount] = count;
                point.Entities.Add(member);
            }
            point.Add(
                new CandidateDraft(CandidateCategory.PickOption, optionIndex),
                new Binding(BindingKind.PickBundle, $"bundle {i} [{string.Join(",", bundles[i].Select(static card => $"{card.Id}+{card.CurrentUpgradeLevel}"))}]", Index: i));
        }
    }

    /// <summary>
    /// 一组奖励里还没拿的各项。选牌奖励在点开之前不显示是哪几张牌，这里也只给它的种类。
    /// 战斗之后的终结奖励领完了也不自己关：要点"继续"才去地图，所以领完之后照样出这一帧。
    /// 不许跳过的一组在没领完时没有离开的候选动作。
    /// </summary>
    public void EncodeRewards(DecisionPoint point, RunState run, Player me, RewardsSet set, bool terminal)
    {
        Begin(point, Occasion.Rewards, run, me, selection: null);
        point.Rewards = set;
        point.RewardsTerminal = terminal;
        foreach (Reward reward in set.Rewards)
        {
            if (reward.SuccessfullySelected)
            {
                continue;
            }
            (int id, int amount, bool obtainable, CardModel? card) = reward switch
            {
                RelicReward { Relic: { } relic } => (vocabulary.Model(relic.Id), Wire.Absent, true, null),
                // 药水栏满了的时候拿不成（游戏判定为栏满，这一项留着），只给记录，不给候选动作：先用掉或丢掉一瓶（下面的药水候选动作），才拿得了。
                PotionReward { Potion: { } potion } => (vocabulary.Model(potion.Id), Wire.Absent, me.HasOpenPotionSlots, null),
                GoldReward gold => (vocabulary.Enum(RewardType.Gold), gold.Amount, true, null),
                CardReward => (vocabulary.Enum(RewardType.Card), Wire.Absent, true, null),
                CardRemovalReward => (vocabulary.Enum(RewardType.RemoveCard), Wire.Absent, true, null),
                // 奖励上画着那张牌（例如被偷走后还回来的牌）。
                SpecialCardReward special when SpecialCard(special) is { } shown => (vocabulary.Model(shown.Id), Wire.Absent, true, shown),
                _ => throw new HostFailure(ExitCode.Unexpected, $"这个宿主构建还不会编码这一种奖励：{reward.GetType().Name}。"),
            };
            EntityDraft entity = new(EntityKind.Option, id, Zone.Offered, auxiliaryId: vocabulary.Model(card?.Enchantment));
            if (card == null)
            {
                SetNoCard(ref entity);
            }
            else
            {
                SetCard(ref entity, card);
            }
            SetNoOptionNumbers(ref entity);
            entity.Values[EntityValue.OptionAmount] = amount;
            point.Entities.Add(entity);
            if (obtainable)
            {
                point.Add(
                    new CandidateDraft(CandidateCategory.PickOption, point.Entities.Count - 1),
                    new Binding(BindingKind.TakeReward, $"take_reward {vocabulary.Name(id)}", Reward: reward));
            }
        }
        if (!set.DisallowSkipping || set.AllRewardsSuccessfullySelected)
        {
            point.Add(new CandidateDraft(CandidateCategory.LeaveOrContinue), new Binding(BindingKind.LeaveRewards, terminal ? "proceed" : "leave_rewards"));
        }
        AddPotionCandidates(point, me, CurrentCombat());
    }

    /// <summary>
    /// 休息点：每个选项一条记录，能点的各一个候选动作。点过一项之后要是还剩选项，可以离开。
    /// 点不了的选项（例如没有可升级的牌时的锻造）屏幕上照样显示，记为锁住，不给候选动作。
    /// </summary>
    public void EncodeRestSite(DecisionPoint point, RunState run, Player me, IReadOnlyList<RestSiteOption> options, bool canLeave)
    {
        Begin(point, Occasion.RestSite, run, me, selection: null);
        foreach (RestSiteOption option in options)
        {
            EntityDraft entity = new(EntityKind.Option, vocabulary.Subclass(option), Zone.Offered);
            SetNoCard(ref entity);
            SetNoOptionNumbers(ref entity);
            entity.Values[EntityValue.OptionLocked] = option.IsEnabled ? 0 : 1;
            point.Entities.Add(entity);
            if (option.IsEnabled)
            {
                point.Add(
                    new CandidateDraft(CandidateCategory.PickOption, point.Entities.Count - 1),
                    new Binding(BindingKind.PickRestOption, $"rest_option {option.OptionId}", RestOption: option));
            }
        }
        if (canLeave)
        {
            point.Add(new CandidateDraft(CandidateCategory.LeaveOrContinue), new Binding(BindingKind.LeaveRoom, "leave_rest_site"));
        }
        AddPotionCandidates(point, me, combat: null);
    }

    /// <summary>
    /// 商店：每件还在卖的商品一条记录，价格放在金额里；牌带它的公开实例状态，删牌是它自己的种类。
    /// 金币够的各一个候选动作；随时可以离开。药水栏满了时买药水拿不成，只给记录（和奖励里的药水一样）。
    /// </summary>
    public void EncodeShop(DecisionPoint point, RunState run, Player me, MerchantInventory inventory)
    {
        Begin(point, Occasion.Shop, run, me, selection: null);
        foreach (MerchantEntry entry in inventory.AllEntries)
        {
            if (!entry.IsStocked)
            {
                continue;
            }
            bool buyable = entry.EnoughGold;
            EntityDraft entity;
            string label;
            switch (entry)
            {
                case MerchantCardEntry { CreationResult.Card: { } card }:
                    entity = new(EntityKind.Option, vocabulary.Model(card.Id), Zone.Offered, auxiliaryId: vocabulary.Model(card.Enchantment));
                    SetCard(ref entity, card);
                    label = $"buy_card {card.Id}+{card.CurrentUpgradeLevel}";
                    break;
                case MerchantRelicEntry { Model: { } relic }:
                    entity = new(EntityKind.Option, vocabulary.Model(relic.Id), Zone.Offered);
                    SetNoCard(ref entity);
                    label = $"buy_relic {relic.Id}";
                    break;
                case MerchantPotionEntry { Model: { } potion }:
                    entity = new(EntityKind.Option, vocabulary.Model(potion.Id), Zone.Offered);
                    SetNoCard(ref entity);
                    label = $"buy_potion {potion.Id}";
                    buyable &= me.HasOpenPotionSlots;
                    break;
                case MerchantCardRemovalEntry:
                    entity = new(EntityKind.Option, vocabulary.Subclass(entry), Zone.Offered);
                    SetNoCard(ref entity);
                    label = "remove_card";
                    break;
                default:
                    throw new HostFailure(ExitCode.Unexpected, $"这个宿主构建还不会编码这一种商品：{entry.GetType().Name}。");
            }
            SetNoOptionNumbers(ref entity);
            entity.Values[EntityValue.OptionAmount] = entry.Cost;
            point.Entities.Add(entity);
            if (buyable)
            {
                point.Add(
                    new CandidateDraft(CandidateCategory.PickOption, point.Entities.Count - 1),
                    new Binding(BindingKind.BuyShopEntry, $"{label} {entry.Cost}", ShopEntry: entry));
            }
        }
        point.Add(new CandidateDraft(CandidateCategory.LeaveOrContinue), new Binding(BindingKind.LeaveRoom, "leave_shop"));
        AddPotionCandidates(point, me, combat: null);
    }

    /// <summary>宝箱还关着：原版宝箱房间里"继续"按钮在开箱之前不亮，玩家只能点箱子打开，另外随时可以用药水、丢药水。</summary>
    public void EncodeClosedChest(DecisionPoint point, RunState run, Player me)
    {
        Begin(point, Occasion.Treasure, run, me, selection: null);
        point.Add(new CandidateDraft(CandidateCategory.Confirm), new Binding(BindingKind.OpenChest, "open_chest"));
        AddPotionCandidates(point, me, combat: null);
    }

    /// <summary>宝箱打开之后：箱里的每件遗物一条记录，拿一件或者跳过。</summary>
    public void EncodeTreasure(DecisionPoint point, RunState run, Player me, IReadOnlyList<RelicModel> relics)
    {
        Begin(point, Occasion.Treasure, run, me, selection: null);
        for (int i = 0; i < relics.Count; i++)
        {
            EntityDraft entity = new(EntityKind.Option, vocabulary.Model(relics[i].Id), Zone.Offered);
            SetNoCard(ref entity);
            SetNoOptionNumbers(ref entity);
            point.Entities.Add(entity);
            point.Add(
                new CandidateDraft(CandidateCategory.PickOption, point.Entities.Count - 1),
                new Binding(BindingKind.PickTreasureRelic, $"take_relic {relics[i].Id}", Index: i));
        }
        point.Add(new CandidateDraft(CandidateCategory.Skip), new Binding(BindingKind.SkipTreasureRelic, "skip_relic"));
        AddPotionCandidates(point, me, combat: null);
    }

    /// <summary>当前这一幕的全部地图点，按行、列排序：起点、格子里的点、Boss 点。</summary>
    public static List<MapPoint> MapPoints(ActMap map)
    {
        List<MapPoint> points = [map.StartingMapPoint, .. map.GetAllMapPoints(), map.BossMapPoint];
        if (map.SecondBossMapPoint != null)
        {
            points.Add(map.SecondBossMapPoint);
        }
        List<MapPoint> distinct = points.Distinct().ToList();
        distinct.Sort(static (a, b) => a.coord.row != b.coord.row ? a.coord.row.CompareTo(b.coord.row) : a.coord.col.CompareTo(b.coord.col));
        return distinct;
    }

    private static CombatState? CurrentCombat() => CombatManager.Instance.IsInProgress ? CombatManager.Instance.DebugOnlyGetState() : null;

    // 全局字段，以及各个场合都带的记录。战斗中带战斗里的记录；不在战斗中带牌组和地图。
    private void Begin(DecisionPoint point, Occasion occasion, RunState run, Player me, SelectionState? selection)
    {
        point.Clear();
        _creatures.Clear();
        _cardIndex.Clear();
        _potionIndex.Clear();
        _mapPointIndex.Clear();
        _lastPlayThisTurn.Clear();
        _attackedThisTurn.Clear();

        CombatState? combat = CurrentCombat();
        PlayerCombatState? fight = combat == null ? null : me.PlayerCombatState;

        int[] globals = point.Globals;
        globals[GlobalField.Occasion] = (int)occasion;
        globals[GlobalField.Ascension] = run.AscensionLevel;
        globals[GlobalField.ActIndex] = run.CurrentActIndex;
        globals[GlobalField.TotalFloor] = run.TotalFloor;
        globals[GlobalField.ActFloor] = run.ActFloor;
        globals[GlobalField.ActBoss] = vocabulary.Model(run.Act.BossEncounter.Id);
        globals[GlobalField.InCombat] = fight == null ? 0 : 1;
        if (fight == null)
        {
            for (int field = GlobalField.CardsPlayedThisTurn; field <= GlobalField.DoomAppliedThisTurn; field++)
            {
                globals[field] = Wire.Absent;
            }
        }

        EntityDraft player = new(EntityKind.Player, vocabulary.Model(me.Character.Id));
        player.Values[EntityValue.PlayerHp] = me.Creature.CurrentHp;
        player.Values[EntityValue.PlayerMaxHp] = me.Creature.MaxHp;
        player.Values[EntityValue.PlayerGold] = me.Gold;
        player.Values[EntityValue.PlayerPotionSlots] = me.MaxPotionCount;
        player.Values[EntityValue.PlayerBlock] = fight == null ? Wire.Absent : me.Creature.Block;
        player.Values[EntityValue.PlayerEnergy] = fight?.Energy ?? Wire.Absent;
        player.Values[EntityValue.PlayerMaxEnergy] = fight?.MaxEnergy ?? Wire.Absent;
        _creatures.Add((me.Creature, point.Entities.Count));
        point.Entities.Add(player);

        if (fight != null)
        {
            AddCombat(point, combat!, me, fight, selection);
        }

        foreach (RelicModel relic in me.Relics)
        {
            EntityDraft entity = new(EntityKind.Relic, vocabulary.Model(relic.Id));
            entity.Values[EntityValue.RelicShowsCounter] = relic.ShowCounter ? 1 : 0;
            entity.Values[EntityValue.RelicCounter] = relic.ShowCounter ? relic.DisplayAmount : Wire.Absent;
            point.Entities.Add(entity);
        }
        IReadOnlyList<PotionModel?> slots = me.PotionSlots;
        for (int slot = 0; slot < slots.Count; slot++)
        {
            if (slots[slot] is { } potion)
            {
                EntityDraft entity = new(EntityKind.Potion, vocabulary.Model(potion.Id));
                entity.Values[EntityValue.PotionSlot] = slot;
                _potionIndex[potion] = point.Entities.Count;
                point.Entities.Add(entity);
            }
        }

        if (fight == null)
        {
            AddPile(point, me.Deck.Cards, Zone.Deck, selection, inCombat: false);
            AddMap(point, run);
        }
    }

    private void AddCombat(DecisionPoint point, CombatState combat, Player me, PlayerCombatState fight, SelectionState? selection)
    {
        int[] globals = point.Globals;
        globals[GlobalField.TurnNumber] = fight.TurnNumber;
        ReadHistory(globals, combat, me);

        int firstEnemy = point.Entities.Count;
        foreach (Creature enemy in combat.Enemies)
        {
            if (!enemy.IsAlive)
            {
                continue;
            }
            MonsterModel monster = enemy.Monster!;
            EntityDraft entity = new(EntityKind.Enemy, vocabulary.Model(monster.Id));
            entity.Values[EntityValue.EnemyHp] = enemy.CurrentHp;
            entity.Values[EntityValue.EnemyMaxHp] = enemy.MaxHp;
            entity.Values[EntityValue.EnemyBlock] = enemy.Block;
            (int last, int beforeLast, int twoBeforeLast) = _performedMoves.GetValueOrDefault(monster);
            entity.Values[EntityValue.EnemyLastMove] = last;
            entity.Values[EntityValue.EnemyMoveBeforeLast] = beforeLast;
            entity.Values[EntityValue.EnemyMoveTwoBeforeLast] = twoBeforeLast;
            entity.Values[EntityValue.EnemyAttackedThisTurn] = _attackedThisTurn.GetValueOrDefault(enemy);
            _creatures.Add((enemy, point.Entities.Count));
            point.Entities.Add(entity);
        }

        // 意图：游戏显示的类型、单次伤害和次数，走游戏自己算显示值的那条路径。
        IEnumerable<Creature> intentTargets = combat.Players.Select(static player => player.Creature);
        int totalDamage = 0;
        foreach ((Creature enemy, int enemyEntity) in _creatures)
        {
            if (enemyEntity < firstEnemy)
            {
                continue;
            }
            foreach (AbstractIntent intent in enemy.Monster!.NextMove.Intents)
            {
                EntityDraft entity = new(EntityKind.Intent, vocabulary.Enum(intent.IntentType), owner: enemyEntity);
                if (intent is AttackIntent attack)
                {
                    entity.Values[EntityValue.IntentSingleDamage] = attack.GetSingleDamage(intentTargets, enemy);
                    entity.Values[EntityValue.IntentHits] = attack.Repeats;
                    totalDamage += attack.GetTotalDamage(intentTargets, enemy);
                }
                else
                {
                    entity.Values[EntityValue.IntentSingleDamage] = Wire.Absent;
                    entity.Values[EntityValue.IntentHits] = Wire.Absent;
                }
                point.Entities.Add(entity);
            }
        }
        globals[GlobalField.IntentDamageTotal] = totalDamage;
        globals[GlobalField.IntentDamageMinusBlock] = totalDamage - me.Creature.Block;

        foreach ((Creature creature, int creatureEntity) in _creatures)
        {
            foreach (PowerModel power in creature.Powers)
            {
                if (power.IsVisible)
                {
                    EntityDraft entity = new(EntityKind.Power, vocabulary.Model(power.Id), owner: creatureEntity);
                    entity.Values[EntityValue.PowerAmount] = power.DisplayAmount;
                    point.Entities.Add(entity);
                }
            }
        }

        foreach (CardModel card in fight.Hand.Cards)
        {
            EntityDraft entity = new(EntityKind.HandCard, vocabulary.Model(card.Id), Zone.Hand, auxiliaryId: vocabulary.Model(card.Enchantment));
            SetCard(ref entity, card);
            entity.Values[EntityValue.HandPlayable] = card.CanPlay() ? 1 : 0;
            entity.Values[EntityValue.HandPreviewDamage] = PreviewDamage(card, null);
            entity.Values[EntityValue.HandPreviewBlock] = PreviewOf(card, "Block", "CalculatedBlock");
            entity.Values[EntityValue.HandSelected] = selection != null && selection.Picked.Contains(card) ? 1 : 0;
            entity.Values[EntityValue.HandPlayedThisTurn] = PlayedThisTurn(card, _turn);
            _cardIndex[card] = point.Entities.Count;
            point.Entities.Add(entity);
        }
        AddPile(point, fight.DrawPile.Cards, Zone.DrawPile, selection, inCombat: true);
        AddPile(point, fight.DiscardPile.Cards, Zone.DiscardPile, selection, inCombat: true);
        AddPile(point, fight.ExhaustPile.Cards, Zone.ExhaustPile, selection, inCombat: true);
        AddPile(point, fight.PlayPile.Cards, Zone.PlayPile, selection, inCombat: true);
    }

    /// <summary>
    /// 按条目的先后读一遍游戏自己的战斗历史。计数只数自己的条目；"本回合"用游戏自己的判定。
    /// 都是玩家看着发生、记得住的事（ADR 0002）。
    /// </summary>
    private void ReadHistory(int[] globals, CombatState combat, Player me)
    {
        Creature self = me.Creature;
        CardModel? lastAttack = null;
        _turn = me.PlayerCombatState!.TurnNumber;
        _performedMoves.Clear();
        int index = -1;
        foreach (CombatHistoryEntry entry in CombatManager.Instance.History.Entries)
        {
            index++;
            switch (entry)
            {
                case CardPlayFinishedEntry play when play.CardPlay.Player == me:
                    globals[GlobalField.CardsPlayedThisCombat]++;
                    if (play.WasEthereal)
                    {
                        globals[GlobalField.EtherealPlaysThisCombat]++;
                    }
                    if (play.HappenedThisTurn(combat))
                    {
                        CardModel card = play.CardPlay.Card;
                        globals[GlobalField.CardsPlayedThisTurn]++;
                        _lastPlayThisTurn[card] = index;
                        switch (card.Type)
                        {
                            case CardType.Attack:
                                globals[GlobalField.AttacksPlayedThisTurn]++;
                                if (!card.IsDupe)
                                {
                                    lastAttack = card;
                                }
                                break;
                            case CardType.Skill:
                                globals[GlobalField.SkillsPlayedThisTurn]++;
                                break;
                            case CardType.Power:
                                globals[GlobalField.PowersPlayedThisTurn]++;
                                break;
                        }
                    }
                    break;
                case CardExhaustedEntry exhausted when exhausted.Actor == self && exhausted.HappenedThisTurn(combat):
                    globals[GlobalField.CardsExhaustedThisTurn]++;
                    break;
                case EnergySpentEntry spent when spent.Actor == self && spent.HappenedThisTurn(combat):
                    globals[GlobalField.EnergySpentThisTurn] += spent.Amount;
                    break;
                case CardDrawnEntry drawn when drawn.Actor == self && drawn.Card.Type == CardType.Status && drawn.HappenedThisTurn(combat):
                    globals[GlobalField.StatusCardsDrawnThisTurn]++;
                    break;
                case DamageReceivedEntry damage:
                    if (damage.Receiver == self && damage.Result.UnblockedDamage > 0)
                    {
                        globals[GlobalField.HpLossesThisCombat]++;
                        if (damage.HappenedThisTurn(combat))
                        {
                            globals[GlobalField.HpLossesThisTurn]++;
                        }
                    }
                    if (damage.Dealer == self && damage.Receiver != self && damage.Result.Props.IsPoweredAttack() && damage.HappenedThisTurn(combat))
                    {
                        _attackedThisTurn[damage.Receiver] = _attackedThisTurn.GetValueOrDefault(damage.Receiver) + 1;
                    }
                    break;
                case PowerReceivedEntry power when power.Applier == self && power.Power is DoomPower && power.HappenedThisTurn(combat):
                    globals[GlobalField.DoomAppliedThisTurn]++;
                    break;
                case MonsterPerformedMoveEntry performed:
                    // 每个敌人最近出过的三招。只取已经出过的；下一招的内部编号不给。
                    (int last, int beforeLast, _) = _performedMoves.GetValueOrDefault(performed.Monster);
                    _performedMoves[performed.Monster] = (vocabulary.MonsterMove(performed.Monster.Id, performed.Move.StateId), last, beforeLast);
                    break;
            }
        }
        globals[GlobalField.LastAttackPlayedThisTurn] = lastAttack == null ? Wire.PaddingId : vocabulary.Model(lastAttack.Id);
    }

    /// <summary>
    /// 一个牌堆按无序多重集给：公开状态相同、在当前选牌里可互换（同为可选或同为不可选）的牌并成一条记录带张数。
    /// 战斗中"本回合打出过没有"也算公开状态。记录按键排序，所以堆里的顺序不影响帧。
    /// </summary>
    private void AddPile(DecisionPoint point, IReadOnlyList<CardModel> cards, Zone zone, SelectionState? selection, bool inCombat)
    {
        // 抽牌堆里的牌这一项不给，也不按它分组：堆里看不到哪一张是哪一张。
        bool playedKnown = inCombat && zone != Zone.DrawPile;
        _pileScratch.Clear();
        foreach (CardModel card in cards)
        {
            int played = playedKnown ? PlayedThisTurn(card, _turn) : Wire.Absent;
            _pileScratch.Add((CardKey.Of(vocabulary, card, selection != null && selection.Options.Contains(card), played), card));
        }
        _pileScratch.Sort(static (a, b) => a.Key.CompareTo(b.Key));

        for (int i = 0; i < _pileScratch.Count;)
        {
            (CardKey key, CardModel first) = _pileScratch[i];
            EntityDraft entity = new(EntityKind.PileRecord, key.Card, zone, auxiliaryId: key.Enchantment);
            SetCard(ref entity, first);
            int count = 0;
            int picked = 0;
            for (; i < _pileScratch.Count && _pileScratch[i].Key == key; i++)
            {
                count++;
                if (selection != null && selection.Picked.Contains(_pileScratch[i].Card))
                {
                    picked++;
                }
                _cardIndex[_pileScratch[i].Card] = point.Entities.Count;
            }
            entity.Values[EntityValue.PileCount] = count;
            entity.Values[EntityValue.PilePlayedThisTurn] = key.PlayedThisTurn;
            entity.Values[EntityValue.PileSelectedCount] = picked;
            point.Entities.Add(entity);
        }
    }

    private void AddMap(DecisionPoint point, RunState run)
    {
        ActMap? map = run.Map;
        if (map == null)
        {
            return;
        }
        MapCoord? current = run.CurrentMapCoord;
        foreach (MapPoint mapPoint in MapPoints(map))
        {
            // 点的类型取地图上标的那一种："?" 房间始终是未知，走过之后也一样。
            EntityDraft entity = new(EntityKind.MapPoint, vocabulary.Enum(mapPoint.PointType));
            entity.Values[EntityValue.MapRow] = mapPoint.coord.row;
            entity.Values[EntityValue.MapColumn] = mapPoint.coord.col;
            entity.Values[EntityValue.MapVisited] = Visited(run, mapPoint.coord) ? 1 : 0;
            entity.Values[EntityValue.MapCurrent] = current is { } here && here.col == mapPoint.coord.col && here.row == mapPoint.coord.row ? 1 : 0;
            int children = 0;
            foreach (MapPoint child in mapPoint.Children)
            {
                children |= 1 << child.coord.col;
            }
            entity.Values[EntityValue.MapChildColumns] = children;
            _mapPointIndex.Add(mapPoint, point.Entities.Count);
            point.Entities.Add(entity);
        }
    }

    private static bool Visited(RunState run, MapCoord coord)
    {
        foreach (MapCoord visited in run.VisitedMapCoords)
        {
            if (visited.col == coord.col && visited.row == coord.row)
            {
                return true;
            }
        }
        return false;
    }

    // 药水的使用和丢弃。游戏只在界面上判断能不能点，这里读同样的几个成员：
    // 随时可用的药水什么场合都能用，只在战斗里用的要正在战斗里轮到玩家行动，自动触发的不能手动用；
    // 药水栏被锁住时不能用也不能丢。
    private void AddPotionCandidates(DecisionPoint point, Player me, CombatState? combat)
    {
        if (!me.CanUseOrRemovePotions)
        {
            return;
        }
        IReadOnlyList<PotionModel?> slots = me.PotionSlots;
        for (int slot = 0; slot < slots.Count; slot++)
        {
            if (slots[slot] is not { } potion || potion.IsQueued)
            {
                continue;
            }
            int entity = _potionIndex[potion];
            bool usable = PassesCustomUsabilityCheck(potion, me) && potion.Usage switch
            {
                PotionUsage.AnyTime => true,
                PotionUsage.CombatOnly => combat != null,
                _ => false,
            };
            if (usable)
            {
                bool targeted = false;
                foreach ((Creature creature, int creatureEntity) in _creatures)
                {
                    if (potion.IsValidTarget(creature))
                    {
                        targeted = true;
                        point.Add(
                            new CandidateDraft(CandidateCategory.UsePotion, entity, creatureEntity),
                            new Binding(BindingKind.UsePotion, $"use_potion {potion.Id}[{slot}] > {Describe(combat, creature)}", Potion: potion, Target: creature));
                    }
                }
                if (!targeted && potion.IsValidTarget(null))
                {
                    point.Add(
                        new CandidateDraft(CandidateCategory.UsePotion, entity),
                        new Binding(BindingKind.UsePotion, $"use_potion {potion.Id}[{slot}]", Potion: potion));
                }
            }
            point.Add(
                new CandidateDraft(CandidateCategory.DiscardPotion, entity),
                new Binding(BindingKind.DiscardPotion, $"discard_potion {potion.Id}[{slot}]", Potion: potion, Index: slot));
        }
    }

    /// <summary>
    /// 药水自己的可用性检查。Foul Potion 在普通商店里问的是商店界面：货架界面没打开时，玩家能把它扔向商人（换金币）。
    /// 宿主没有商店界面，替它作答：货架界面没打开，可以扔。别处照游戏自己的判断，FakeMerchant 事件里没有界面时它照样不能用。
    /// </summary>
    private static bool PassesCustomUsabilityCheck(PotionModel potion, Player me)
    {
        return potion.PassesCustomUsabilityCheck || (potion is FoulPotion && me.RunState.CurrentRoom is MerchantRoom { RoomType: RoomType.Shop });
    }

    // 这次选择由谁触发：入口给了来源模型就用它；否则看提示语是不是某个模型自己的（表名和键的第一段指明模型）。
    private int SourceOf(SelectionRequest request)
    {
        if (request.Source != null)
        {
            return vocabulary.Model(request.Source.Id);
        }
        string? category = request.PromptTable switch
        {
            "cards" => "CARD",
            "relics" => "RELIC",
            "potions" => "POTION",
            "powers" => "POWER",
            "events" or "ancients" => "EVENT",
            "enchantments" => "ENCHANTMENT",
            _ => null,
        };
        int dot = request.PromptKey?.IndexOf('.') ?? -1;
        if (category == null || dot <= 0)
        {
            return Wire.UnknownId;
        }
        return vocabulary.Find($"{Vocabulary.ModelNamespace}:{category}.{request.PromptKey![..dot]}") ?? Wire.UnknownId;
    }

    // 牌的公开实例状态：当前费用（含修正；X 费另有标志）、升级级数、附魔和苦恼，以及牌面数值相对同一级内容表的差。
    private void SetCard(ref EntityDraft entity, CardModel card)
    {
        entity.Values[EntityValue.CardCost] = card.EnergyCost.GetWithModifiers(CostModifiers.All);
        entity.Values[EntityValue.CardCostsX] = card.EnergyCost.CostsX ? 1 : 0;
        entity.Values[EntityValue.CardUpgradeLevel] = card.CurrentUpgradeLevel;
        entity.Values[EntityValue.CardEnchantmentAmount] = card.Enchantment?.Amount ?? 0;
        entity.Values[EntityValue.CardAffliction] = vocabulary.Model(card.Affliction);
        entity.Values[EntityValue.CardAfflictionAmount] = card.Affliction?.Amount ?? 0;
        cardLevels.WriteChanges(card, entity.Values);
    }

    private static void SetNoCard(ref EntityDraft entity)
    {
        for (int i = EntityValue.CardCost; i <= EntityValue.CardAfflictionAmount; i++)
        {
            entity.Values[i] = Wire.Absent;
        }
    }

    private static void SetNoOptionNumbers(ref EntityDraft entity)
    {
        entity.Values[EntityValue.OptionAmount] = Wire.Absent;
        entity.Values[EntityValue.OptionLocked] = 0;
        entity.Values[EntityValue.OptionDeclaredDamage] = Wire.Absent;
        entity.Values[EntityValue.OptionDeclaredMaxHpLoss] = Wire.Absent;
        entity.Values[EntityValue.OptionNamedRelic] = Wire.PaddingId;
    }

    // 计入修正后的伤害：让牌按游戏画牌面时的做法重算预览值，再读出来。Osty 打的伤害是牌自己的一种伤害变量。
    private static int PreviewDamage(CardModel card, Creature? target)
    {
        card.DynamicVars.ClearPreview();
        card.UpdateDynamicVarPreview(CardPreviewMode.Normal, target, card.DynamicVars);
        return PreviewOf(card, "Damage", "CalculatedDamage", "OstyDamage");
    }

    private static int PreviewOf(CardModel card, params ReadOnlySpan<string> names)
    {
        foreach (string name in names)
        {
            if (card.DynamicVars.TryGetValue(name, out DynamicVar? value))
            {
                return (int)value.PreviewValue;
            }
        }
        return Wire.Absent;
    }

    private bool TryGetCreatureEntity(Creature creature, out int entity)
    {
        foreach ((Creature recorded, int index) in _creatures)
        {
            if (recorded == creature)
            {
                entity = index;
                return true;
            }
        }
        entity = -1;
        return false;
    }

    private static Zone ZoneOf(PileType? pile)
    {
        return pile switch
        {
            PileType.Hand => Zone.Hand,
            PileType.Draw => Zone.DrawPile,
            PileType.Discard => Zone.DiscardPile,
            PileType.Exhaust => Zone.ExhaustPile,
            PileType.Deck => Zone.Deck,
            PileType.Play => Zone.PlayPile,
            _ => Zone.Offered,
        };
    }

    private static string Describe(CombatState? combat, Creature creature)
    {
        if (creature.Monster == null)
        {
            return "player";
        }
        int position = 0;
        if (combat != null)
        {
            foreach (Creature enemy in combat.Enemies)
            {
                if (enemy == creature)
                {
                    break;
                }
                position++;
            }
        }
        return $"{creature.Monster.Id}[{position}]";
    }

    private static int IndexOf(IReadOnlyList<CardModel> cards, CardModel card)
    {
        for (int i = 0; i < cards.Count; i++)
        {
            if (ReferenceEquals(cards[i], card))
            {
                return i;
            }
        }
        return -1;
    }

    /// <summary>牌堆记录的分组键，也是排序键。</summary>
    private readonly record struct CardKey(
        int Card,
        int UpgradeLevel,
        int Cost,
        bool CostsX,
        int Enchantment,
        int EnchantmentAmount,
        int Affliction,
        int AfflictionAmount,
        ulong OtherPublicState,
        int PlayedThisTurn,
        bool Selectable) : IComparable<CardKey>
    {
        public static CardKey Of(Vocabulary vocabulary, CardModel card, bool selectable, int playedThisTurn)
        {
            // 牌面上还显示关键词和各个数值变量的基础值；它们不单列成字段，但不同就不并成一条。
            // 这里的合并与遍历顺序无关：关键词集合的遍历顺序不固定。
            ulong other = 0;
            foreach (CardKeyword keyword in card.Keywords)
            {
                other += Mix((ulong)keyword + 0x9E3779B97F4A7C15UL);
            }
            foreach (DynamicVar variable in card.DynamicVars.Values)
            {
                ulong name = 14695981039346656037UL;
                foreach (char c in variable.Name)
                {
                    name = (name ^ c) * 1099511628211UL;
                }
                other += Mix(name ^ (ulong)(long)(variable.BaseValue * 1000m));
            }
            return new CardKey(
                vocabulary.Model(card.Id),
                card.CurrentUpgradeLevel,
                card.EnergyCost.GetWithModifiers(CostModifiers.All),
                card.EnergyCost.CostsX,
                vocabulary.Model(card.Enchantment),
                card.Enchantment?.Amount ?? 0,
                vocabulary.Model(card.Affliction),
                card.Affliction?.Amount ?? 0,
                other,
                playedThisTurn,
                selectable);
        }

        public int CompareTo(CardKey other)
        {
            int result = Card.CompareTo(other.Card);
            if (result == 0) result = UpgradeLevel.CompareTo(other.UpgradeLevel);
            if (result == 0) result = Cost.CompareTo(other.Cost);
            if (result == 0) result = CostsX.CompareTo(other.CostsX);
            if (result == 0) result = Enchantment.CompareTo(other.Enchantment);
            if (result == 0) result = EnchantmentAmount.CompareTo(other.EnchantmentAmount);
            if (result == 0) result = Affliction.CompareTo(other.Affliction);
            if (result == 0) result = AfflictionAmount.CompareTo(other.AfflictionAmount);
            if (result == 0) result = OtherPublicState.CompareTo(other.OtherPublicState);
            if (result == 0) result = PlayedThisTurn.CompareTo(other.PlayedThisTurn);
            if (result == 0) result = Selectable.CompareTo(other.Selectable);
            return result;
        }

        private static ulong Mix(ulong value)
        {
            value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9UL;
            value = (value ^ (value >> 27)) * 0x94D049BB133111EBUL;
            return value ^ (value >> 31);
        }
    }
}
