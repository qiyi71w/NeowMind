using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Extensions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using NeowMind.Host.Observation;
using NeowMind.Host.Session;
using NeowMind.Protocol;
using NeowMind.Recorder.Capture;
using ToolType = MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereMinigame.CrystalSphereToolType;

namespace NeowMind.Host.Lockstep;

/// <summary>
/// 对拍重走的动作来源：照对拍记录里玩家的每一个输入走。
/// </summary>
/// <remarks>
/// <para>
/// 游戏空闲时做的输入在宿主的决策点上走：把记录里的输入解析成游戏里的对象（哪张牌、哪个目标、哪个地图点……），
/// 在这一步截断前的候选动作里找绑定到同样对象的那一个。找不到就是两边的可选项或绑定不同，这一局停下报错。
/// 一次选牌在记录里是一个结果，宿主拆成一步一张，再加一步确认（要求手动确认、或没选满时）。
/// </para>
/// <para>
/// 记录方在游戏还忙着时排进队列的动作（上一张牌还在结算时点了下一张），宿主在同一个时点直接排进去，
/// 不经决策点：时点是记录里它前面最后一个两边都会产生的事件（<see cref="RecordedInput.Anchor" />）。
/// </para>
/// <para>
/// 实机上只在界面上点、游戏规则里没有同步入口的几步，记录里没有：打开宝箱，终结奖励、休息点和商店上的"继续"。
/// 记录的下一个输入在当前决策点上答不了、要先走这一步才答得了时，宿主照实机走这一步，不用掉记录里的输入（见 <see cref="ImpliedStep" />）。
/// </para>
/// <para>宿主的候选动作个数、下标和帧照常产生，每一步的帧哈希另记一份，用来核对开着和关着采集时的帧相同。</para>
/// </remarks>
internal sealed class LockstepInputs(LockstepRecord record) : IDecisionSource
{
    private readonly IReadOnlyList<RecordedInput> _inputs = record.Inputs;
    private readonly Queue<Func<Binding, bool>> _plan = new();
    private readonly StringBuilder _frames = new();
    private int _next;
    private string? _planLabel;
    private bool _stopped;

    // 正在玩的 Crystal Sphere 小游戏：发奖励之前照记录换最后一下之后的工具要用它。
    private CrystalSphereMinigame? _minigame;

    /// <summary>把一个动作直接排进游戏的队列（<see cref="RunSession.ApplyQueued" />）。</summary>
    public Action<Binding>? ApplyQueued { get; set; }

    /// <summary>领一项宿主列为拿不成的奖励（<see cref="RunSession.SelectRefusedReward" />）。</summary>
    public Action<Reward>? SelectRefusedReward { get; set; }

    /// <summary>点一件金币不够的商品（<see cref="RunSession.PurchaseRefused" />）。</summary>
    public Action<MerchantEntry>? PurchaseRefused { get; set; }

    /// <summary>采集和时点的挂钩；停下时一起停。</summary>
    public LockstepHooks? Hooks { get; set; }

    /// <summary>记录在有效范围里的输入都走完了，宿主停在了下一个决策点上。</summary>
    public bool Exhausted { get; private set; }

    /// <summary>还没走的第一个输入；全走完时是 null。</summary>
    public RecordedInput? Next => _next < _inputs.Count ? _inputs[_next] : null;

    /// <summary>每一步一行：步序、是不是宿主自己走的、截断前的候选动作个数、所选下标、帧的 SHA-256。</summary>
    public string Frames => _frames.ToString();

    public int Choose(int step, ReadOnlySpan<byte> frame, IReadOnlyList<int> keptCandidates, DecisionPoint point)
    {
        int chosen = Resolve(step, point);
        NoteFrame(step, auto: false, point, chosen, frame);
        return chosen;
    }

    public void Auto(int step, ReadOnlySpan<byte> frame, DecisionPoint point)
    {
        int chosen = Resolve(step, point);
        NoteFrame(step, auto: true, point, chosen, frame);
    }

    /// <summary>
    /// Crystal Sphere 小游戏：记录里这一下之前玩家换了几次工具就照样换几次，再照玩家点的那一格和当时的工具点。
    /// 点之前两边看得到的盘面（还剩几次、当前的工具、哪些格子遮着）要相同。
    /// </summary>
    public CrystalSphereMove CrystalSphere(int step, CrystalSphereMinigame game)
    {
        _minigame = game;
        SwitchTools(game, step);
        RecordedInput input = Next ?? throw Exhaust("Crystal Sphere 小游戏里等点击");
        if (input.Kind != InputKind.MinigameClick)
        {
            throw Mismatch($"记录的下一个输入是{input.Describe()}，宿主此刻在 Crystal Sphere 小游戏里等点击。");
        }
        JsonObject click = input.Event;
        int remaining = click["divination_count"]!.GetValue<int>();
        ToolType tool = Enum.Parse<ToolType>(click["tool"]!.GetValue<string>());
        HashSet<(int, int)> hidden = click["hidden_cells"]!.AsArray().Select(static cell => (cell![0]!.GetValue<int>(), cell[1]!.GetValue<int>())).ToHashSet();
        bool sameBoard = remaining == game.DivinationCount && tool == game.CrystalSphereTool;
        CrystalSphereCell[,] cells = game.cells;
        for (int x = 0; x < cells.GetLength(0) && sameBoard; x++)
        {
            for (int y = 0; y < cells.GetLength(1) && sameBoard; y++)
            {
                sameBoard = cells[x, y].IsHidden == hidden.Contains((x, y));
            }
        }
        if (!sameBoard)
        {
            throw Mismatch($"{input.Describe()}点之前记录方的盘面（还剩 {remaining} 次、工具 {tool}、{hidden.Count} 格遮着）与宿主的（还剩 {game.DivinationCount} 次、工具 {game.CrystalSphereTool}）不同。");
        }
        CrystalSphereMove move = new(tool, click["x"]!.GetValue<int>(), click["y"]!.GetValue<int>());
        _next++;
        NoteInput(input, "minigame", step, move.Label);
        return move;
    }

    private void SwitchTools(CrystalSphereMinigame game, int? step)
    {
        while (!_stopped && Next is { Kind: InputKind.MinigameTool } input)
        {
            ToolType tool = Enum.Parse<ToolType>(input.Event["tool"]!.GetValue<string>());
            _next++;
            NoteInput(input, "minigame", step, $"crystal_sphere_tool {tool}");
            game.SetTool(tool);
        }
    }

    public void Stopped()
    {
        _stopped = true;
        Hooks?.Stop();
    }

    /// <summary>
    /// 宿主走到了一个能与记录对上的时点：记录在这个时点之后、游戏还忙着时排进去的动作，现在排进去。
    /// Crystal Sphere 小游戏发奖励之前：最后一下点完、发奖励之前界面上还能换工具，记录里这时换的现在照样换；
    /// 两次点击之间换的在下一次点之前换（<see cref="CrystalSphere" />），中间两边都没有比对点，先后一样。
    /// </summary>
    public void OnAnchor(string key)
    {
        if (key == LockstepRecord.BeforeMinigameRewards && _minigame is { } game)
        {
            _minigame = null;
            SwitchTools(game, step: null);
            return;
        }
        while (!_stopped && Next is { Kind: InputKind.QueuedAction, Anchor: { } anchor } input && anchor == key)
        {
            RunState run = Run();
            Binding binding = QueuedBinding(input, run, run.Players[0]);
            _next++;
            NoteInput(input, "queued", step: null, binding.Label);
            ApplyQueued!(binding);
        }
    }

    private int Resolve(int step, DecisionPoint point)
    {
        if (_plan.Count > 0)
        {
            Func<Binding, bool> expected = _plan.Dequeue();
            return Find(point, expected, $"记录里选牌的下一步（{_planLabel}）");
        }

        // 实机上点了拿不成的奖励（药水栏满时点药水）：游戏照样走领奖励的入口，拿不成，什么都不变。
        // 宿主不给这种奖励候选动作，这里照样点一下，不算一步，接着看记录的下一个输入。
        while (point.Occasion == Occasion.Rewards && Next is { Kind: InputKind.RewardSelect } click && RewardAt(point, click) is var refused
            && !point.Bindings.Any(b => b.Kind == BindingKind.TakeReward && ReferenceEquals(b.Reward, refused)))
        {
            _next++;
            NoteInput(click, "refused", step, $"take_reward {refused.GetType().Name}");
            SelectRefusedReward!(refused);
        }

        // 实机上点了一件金币不够的商品：商品格子不看金币就调购买入口，游戏判为金币不够，什么都不变。
        // 宿主不给这种商品候选动作，这里照样点一下，不算一步，接着看记录的下一个输入。
        // 别的原因买不成的（药水栏满时的药水）不在这里：照旧在候选动作里找，找不到就是不一致。
        while (point.Occasion == Occasion.Shop && Next is { Kind: InputKind.MerchantPurchase } purchase && ShopEntryAt(purchase, Run()) is var entry
            && entry.IsStocked && !entry.EnoughGold
            && !point.Bindings.Any(b => b.Kind == BindingKind.BuyShopEntry && ReferenceEquals(b.ShopEntry, entry)))
        {
            _next++;
            NoteInput(purchase, "refused", step, $"buy {entry.GetType().Name} {entry.Cost}");
            PurchaseRefused!(entry);
        }

        RecordedInput input = Next ?? throw Exhaust($"场合 {point.Occasion} 的决策点上");
        if (input.Kind == InputKind.QueuedAction && input.Anchor != null)
        {
            throw Mismatch($"记录在宿主对应的时点 {input.Anchor} 之后、游戏还没空下来时排进了 {input.ActionType}（{input.Describe()}），宿主没有走到那个时点就停在了决策点（场合 {point.Occasion}）上。");
        }

        if (ImpliedStep(point, input) is int implied)
        {
            NoteImplied(step, point.Bindings[implied].Label);
            return implied;
        }

        RunState run = Run();
        Player me = run.Players[0];
        int chosen = input.Kind switch
        {
            InputKind.QueuedAction => FindQueued(point, input, run, me),
            InputKind.EventOption when point.Occasion == Occasion.EventOption => FindEventOption(point, input),
            InputKind.Choice when point.Occasion == Occasion.CardSelection => StartSelection(point, input, me),
            InputKind.Choice when point.Occasion == Occasion.CardReward => FindCardReward(point, input),
            InputKind.Choice when point.Occasion == Occasion.Bundle => FindBundle(point, input),
            InputKind.RewardSelect when point.Occasion == Occasion.Rewards => FindReward(point, input),
            InputKind.RewardSkip when point.Occasion == Occasion.Rewards => Find(point, static b => b.Kind == BindingKind.LeaveRewards, "跳过这组奖励"),
            InputKind.ActReady when point.Occasion == Occasion.Rewards && point.RewardsTerminal => Find(point, static b => b.Kind == BindingKind.LeaveRewards, "准备进下一幕"),
            InputKind.RestOption when point.Occasion == Occasion.RestSite => FindRestOption(point, input, run),
            InputKind.TreasurePick when point.Occasion == Occasion.Treasure => FindTreasurePick(point, input),
            InputKind.MerchantPurchase when point.Occasion == Occasion.Shop => FindShopEntry(point, input, run),
            _ => throw Mismatch($"记录的下一个输入是{input.Describe()}，宿主此刻在场合 {point.Occasion} 的决策点上。"),
        };
        _next++;
        NoteInput(input, "decision", step, point.Bindings[chosen].Label);
        return chosen;
    }

    /// <summary>
    /// 实机上只在界面上点、记录 mod 不记的一步，记录的下一个输入要先走它才答得了时，返回它的下标：
    /// 宝箱关着时打开它（开箱之前"继续"不亮，房间里别的事都在开箱之后）；终结的一组奖励、休息点、商店上点"继续"去地图。
    /// 打完这一幕 Boss 之后的"继续"经换幕同步器，记录里是"准备进下一幕"，不在这里。用药水、丢药水在这些地方都答得了，不需要先走一步。
    /// </summary>
    private static int? ImpliedStep(DecisionPoint point, RecordedInput next)
    {
        if (next is { Kind: InputKind.QueuedAction, ActionType: "UsePotionAction" or "DiscardPotionGameAction" })
        {
            return null;
        }
        BindingKind? kind = point.Occasion switch
        {
            Occasion.Treasure when point.Bindings.Any(static b => b.Kind == BindingKind.OpenChest) => BindingKind.OpenChest,
            Occasion.Rewards when point.RewardsTerminal && next.Kind is not (InputKind.RewardSelect or InputKind.ActReady) => BindingKind.LeaveRewards,
            Occasion.RestSite when next.Kind != InputKind.RestOption => BindingKind.LeaveRoom,
            Occasion.Shop when next.Kind != InputKind.MerchantPurchase => BindingKind.LeaveRoom,
            _ => null,
        };
        return kind is BindingKind wanted
            ? Find(point, b => b.Kind == wanted, $"界面上的一步 {wanted}，之后才答得了{next.Describe()}")
            : null;
    }

    // ---------- 排进队列的动作 ----------

    private int FindQueued(DecisionPoint point, RecordedInput input, RunState run, Player me)
    {
        Binding expected = QueuedBinding(input, run, me);
        return Find(point, candidate => SameBinding(candidate, expected), expected.Label);
    }

    private static bool SameBinding(Binding candidate, Binding expected)
    {
        return candidate.Kind == expected.Kind
            && ReferenceEquals(candidate.Card, expected.Card)
            && ReferenceEquals(candidate.Potion, expected.Potion)
            && (ReferenceEquals(candidate.Target, expected.Target) || IsImplicitSelfTarget(candidate, expected))
            && candidate.MapPoint?.coord == expected.MapPoint?.coord
            && (expected.Kind != BindingKind.DiscardPotion || candidate.Index == expected.Index);
    }

    // 不用指定目标的药水，游戏在排进队列时把目标定成使用者自己；宿主的候选动作里这种药水没有目标。
    private static bool IsImplicitSelfTarget(Binding candidate, Binding expected)
    {
        return expected.Kind == BindingKind.UsePotion && candidate.Target == null && ReferenceEquals(expected.Target, expected.Potion!.Owner.Creature);
    }

    // 记录里动作的联机形式 → 游戏里的对象。只认宿主会排的几种动作。
    private static Binding QueuedBinding(RecordedInput input, RunState run, Player me)
    {
        JsonObject net = input.NetAction ?? throw Mismatch($"{input.Describe()}没有联机形式，宿主不知道它指的是什么。");
        switch (input.ActionType)
        {
            case "PlayCardAction":
            {
                uint cardId = net["card"]!["CombatCardIndex"]!.GetValue<uint>();
                if (!NetCombatCardDb.Instance.TryGetCard(cardId, out CardModel? card) || card == null)
                {
                    throw Mismatch($"{input.Describe()}打出的是本场战斗编号 {cardId} 的牌，宿主这边没有这张牌。");
                }
                Creature? target = CombatTarget(net["targetId"], input);
                return new Binding(BindingKind.PlayCard, $"play {card.Id} > {target?.CombatId.ToString() ?? "-"}", Card: card, Target: target);
            }
            case "EndPlayerTurnAction":
                return new Binding(BindingKind.EndTurn, "end_turn");
            case "UsePotionAction":
            {
                int slot = net["potionIndex"]!.GetValue<int>();
                PotionModel potion = Potion(me, slot, input);
                // 指向玩家的写的是平台账号 ID；单人局里只有一个玩家。
                Creature? target = net["targetPlayerId"] is JsonValue ? me.Creature : CombatTarget(net["targetId"], input);
                return new Binding(BindingKind.UsePotion, $"use_potion {potion.Id}[{slot}]", Potion: potion, Target: target);
            }
            case "DiscardPotionGameAction":
            {
                int slot = net["potionSlotIndex"]!.GetValue<int>();
                PotionModel potion = Potion(me, slot, input);
                return new Binding(BindingKind.DiscardPotion, $"discard_potion {potion.Id}[{slot}]", Potion: potion, Index: slot);
            }
            case "VoteForMapCoordAction":
            {
                JsonNode coord = net["destination"]!["coord"]!;
                MapCoord destination = new() { col = coord["col"]!.GetValue<int>(), row = coord["row"]!.GetValue<int>() };
                MapPoint point = run.Map.GetPoint(destination) ?? throw Mismatch($"{input.Describe()}投票的地图点 {destination.col},{destination.row} 宿主的地图上没有。");
                return new Binding(BindingKind.Travel, $"travel {destination.col},{destination.row}", MapPoint: point);
            }
            default:
                throw Mismatch($"记录的下一个输入是{input.Describe()}，这个宿主构建还不会重走这种动作。");
        }
    }

    private static Creature? CombatTarget(JsonNode? targetId, RecordedInput input)
    {
        if (targetId is not JsonValue value)
        {
            return null;
        }
        uint id = value.GetValue<uint>();
        CombatState combat = CombatManager.Instance.DebugOnlyGetState() ?? throw Mismatch($"{input.Describe()}指向战斗编号 {id} 的生物，宿主这边不在战斗中。");
        return combat.GetCreature(id) ?? throw Mismatch($"{input.Describe()}指向战斗编号 {id} 的生物，宿主这边没有。");
    }

    private static PotionModel Potion(Player me, int slot, RecordedInput input)
    {
        return me.GetPotionAtSlotIndex(slot) ?? throw Mismatch($"{input.Describe()}用的是药水栏第 {slot} 格，宿主这边那一格是空的。");
    }

    // ---------- 不经队列的输入 ----------

    private static int FindEventOption(DecisionPoint point, RecordedInput input)
    {
        int index = input.Event["index"]!.GetValue<int>();
        return Find(point, b => b.Kind == BindingKind.PickEventOption && b.Index == index, $"事件选项 {index}");
    }

    // 选牌的结果拆成一步一张，再加确认；结果是空的就是跳过（没有跳过时是取消）。
    private int StartSelection(DecisionPoint point, RecordedInput input, Player me)
    {
        SelectionState selection = point.Selection!;
        // 游戏交给选择器的选项，就是实机上选牌界面摆出来的牌。记下来与记录里界面摆出的比。
        Hooks?.Note("choice_offer", w =>
        {
            w.WritePropertyName("cards");
            WriteOfferedCards(w, selection);
        });
        List<CardModel> cards = ChosenCards(input, selection, me);
        _planLabel = cards.Count == 0 ? "不选" : string.Join(", ", cards.Select(static c => c.Id.ToString()));
        if (cards.Count == 0)
        {
            bool canSkip = point.Bindings.Any(static b => b.Kind == BindingKind.Skip);
            return Find(point, b => b.Kind == (canSkip ? BindingKind.Skip : BindingKind.Cancel), "不选");
        }
        foreach (CardModel card in cards.Skip(1))
        {
            _plan.Enqueue(b => b.Kind == BindingKind.PickCard && ReferenceEquals(b.Card, card));
        }
        // 选满了而不要求手动确认的选择自己结束；否则最后一步是确认。
        if (selection.Request.RequiresManualConfirmation || (cards.Count < selection.MaxSelect && cards.Count < selection.Options.Count))
        {
            _plan.Enqueue(static b => b.Kind == BindingKind.Confirm);
        }
        CardModel first = cards[0];
        return Find(point, b => b.Kind == BindingKind.PickCard && ReferenceEquals(b.Card, first), $"选 {first.Id}");
    }

    /// <summary>
    /// 一次选牌摆出的牌：游戏交给选择器的选项，入口拿到的是生成结果时是生成结果（实机上选牌界面摆的就是它们）。
    /// 宿主一侧的 <c>choice_offer</c> 用它；对拍的核对场景照它写记录一侧选牌界面摆出的牌。
    /// </summary>
    internal static void WriteOfferedCards(System.Text.Json.Utf8JsonWriter w, SelectionState selection)
    {
        if (selection.Request.CreationResults is { } results)
        {
            StateDump.Write(w, results, expandModels: true);
            return;
        }
        w.WriteStartArray();
        foreach (CardModel option in selection.Options)
        {
            StateDump.Write(w, option, expandModels: true);
        }
        w.WriteEndArray();
    }

    private static List<CardModel> ChosenCards(RecordedInput input, SelectionState selection, Player me)
    {
        JsonObject result = input.Event["result"]!.AsObject();
        string type = result["type"]!.GetValue<string>();
        var cards = new List<CardModel>();
        switch (type)
        {
            case "Index":
                foreach (JsonNode? index in result["indexes"]?.AsArray() ?? [])
                {
                    int i = index!.GetValue<int>();
                    if (i < 0)
                    {
                        continue;
                    }
                    if (i >= selection.Options.Count)
                    {
                        throw Mismatch($"{input.Describe()}选的是第 {i} 个选项，宿主这次选牌只有 {selection.Options.Count} 个。");
                    }
                    cards.Add(selection.Options[i]);
                }
                break;
            case "DeckCard":
                foreach (JsonNode? deckCard in result["deckCards"]?.AsArray() ?? [])
                {
                    int i = deckCard!["DeckIndex"]!.GetValue<int>();
                    IReadOnlyList<CardModel> deck = me.Deck.Cards;
                    if (i >= deck.Count)
                    {
                        throw Mismatch($"{input.Describe()}选的是牌组里第 {i} 张，宿主的牌组只有 {deck.Count} 张。");
                    }
                    cards.Add(deck[i]);
                }
                break;
            case "CombatCard":
                foreach (JsonNode? combatCard in result["combatCards"]?.AsArray() ?? [])
                {
                    uint id = combatCard!["CombatCardIndex"]!.GetValue<uint>();
                    if (!NetCombatCardDb.Instance.TryGetCard(id, out CardModel? card) || card == null)
                    {
                        throw Mismatch($"{input.Describe()}选的是本场战斗编号 {id} 的牌，宿主这边没有这张牌。");
                    }
                    cards.Add(card);
                }
                break;
            default:
                throw Mismatch($"{input.Describe()}的结果形式是 {type}，这个宿主构建还不会重走。");
        }
        return cards;
    }

    // 选牌奖励的结果是一个下标：小于牌数是那张牌，其余依次是各个替代选项。
    private int FindCardReward(DecisionPoint point, RecordedInput input)
    {
        // 游戏摆出的牌和替代选项，就是实机上选牌奖励界面摆出来的；记下来与记录里界面摆出的比。
        IReadOnlyList<CardCreationResult> options = point.CardRewardOptions!;
        Hooks?.Note("choice_offer", w =>
        {
            w.WritePropertyName("cards");
            StateDump.Write(w, options, expandModels: true);
            w.WritePropertyName("extra_options");
            StateDump.Write(w, point.CardRewardAlternatives!, expandModels: true);
        });
        JsonObject result = input.Event["result"]!.AsObject();
        if (result["indexes"] is not JsonArray { Count: 1 } indexes)
        {
            throw Mismatch($"{input.Describe()}不是选牌奖励里的单选结果。");
        }
        int n = indexes[0]!.GetValue<int>();
        int cards = point.Bindings.Count(static b => b.Kind == BindingKind.PickRewardCard);
        return n < cards
            ? Find(point, b => b.Kind == BindingKind.PickRewardCard && b.Index == n, $"奖励里的第 {n} 张牌")
            : Find(point, b => b.Kind == BindingKind.PickRewardAlternative && b.Index == n - cards, $"奖励里的第 {n - cards} 个替代选项");
    }

    // 整包选牌的结果是所选那一包的下标。
    private static int FindBundle(DecisionPoint point, RecordedInput input)
    {
        JsonObject result = input.Event["result"]!.AsObject();
        if (result["indexes"] is not JsonArray { Count: 1 } indexes)
        {
            throw Mismatch($"{input.Describe()}不是整包选牌的单选结果。");
        }
        int n = indexes[0]!.GetValue<int>();
        return Find(point, b => b.Kind == BindingKind.PickBundle && b.Index == n, $"第 {n} 包");
    }

    private static int FindReward(DecisionPoint point, RecordedInput input)
    {
        Reward reward = RewardAt(point, input);
        return Find(point, b => b.Kind == BindingKind.TakeReward && ReferenceEquals(b.Reward, reward), $"奖励里的 {reward.GetType().Name}");
    }

    // 领的那一项是这一组里的第几项：在记录同一时刻写下的各组奖励（reward_states）里找与它字段逐个相同的那一项，取宿主这一组里同一项。
    // 用同一时刻的状态找：界面在摆出之后才算出来的缓存（例如画药水说明时建的数值变量）在两份里一样。
    private static Reward RewardAt(DecisionPoint point, RecordedInput input)
    {
        JsonNode chosen = input.Event["reward"]!;
        int index = -1;
        foreach (JsonNode? state in input.Event["reward_states"]?.AsArray() ?? [])
        {
            foreach (JsonNode? shown in state?["rewardsStack"]?.AsArray() ?? [])
            {
                JsonArray shownRewards = shown?["set"]?["Rewards"]?.AsArray() ?? [];
                for (int i = 0; i < shownRewards.Count; i++)
                {
                    if (!JsonNode.DeepEquals(shownRewards[i], chosen))
                    {
                        continue;
                    }
                    if (index >= 0)
                    {
                        throw Mismatch($"{input.Describe()}领的那一项在摆着的奖励里对上了不止一项。");
                    }
                    index = i;
                }
            }
        }
        IReadOnlyList<Reward> rewards = point.Rewards!.Rewards;
        if (index < 0 || index >= rewards.Count)
        {
            throw Mismatch($"{input.Describe()}领的那一项在摆着的奖励里找不到（宿主这一组有 {rewards.Count} 项）。");
        }
        return rewards[index];
    }

    // 休息点的一项：记录里的序号是它在房间选项里的位置，宿主执行时也按这个位置交给同步器。
    private static int FindRestOption(DecisionPoint point, RecordedInput input, RunState run)
    {
        int index = input.Event["index"]!.GetValue<int>();
        RestSiteRoom rest = (RestSiteRoom)run.CurrentRoom!;
        return Find(point, b => b.Kind == BindingKind.PickRestOption && rest.Options.IndexOf(b.RestOption!) == index, $"休息点的第 {index} 项");
    }

    // 宝箱：拿第几件遗物，序号是 null 时是跳过。
    private static int FindTreasurePick(DecisionPoint point, RecordedInput input)
    {
        if (input.Event["index"] is not JsonValue index)
        {
            return Find(point, static b => b.Kind == BindingKind.SkipTreasureRelic, "跳过箱里的遗物");
        }
        int i = index.GetValue<int>();
        return Find(point, b => b.Kind == BindingKind.PickTreasureRelic && b.Index == i, $"箱里的第 {i} 件遗物");
    }

    private static int FindShopEntry(DecisionPoint point, RecordedInput input, RunState run)
    {
        MerchantEntry entry = ShopEntryAt(input, run);
        return Find(point, b => b.Kind == BindingKind.BuyShopEntry && ReferenceEquals(b.ShopEntry, entry), $"商店里的 {entry.GetType().Name}");
    }

    // 买的那一件：在记录里摆着的货架上找到与它字段逐个相同（货架的反向引用除外）的那一格，取宿主货架上同一格的商品。
    // 货架上有两格一模一样时分不清买的是哪一格，报不一致，不猜。
    private static MerchantEntry ShopEntryAt(RecordedInput input, RunState run)
    {
        JsonObject bought = Without(input.Event["entry"]!, "_inventory");
        JsonObject shelf = input.Event["inventory"] as JsonObject ?? throw Mismatch($"{input.Describe()}没有记下摆着的货架。");
        MerchantInventory inventory = ((MerchantRoom)run.CurrentRoom!).GetLocalInventory();
        (string Field, IReadOnlyList<MerchantEntry> Entries)[] slots =
        [
            ("_characterCardEntries", inventory.CharacterCardEntries),
            ("_colorlessCardEntries", inventory.ColorlessCardEntries),
            ("_relicEntries", inventory.RelicEntries),
            ("_potionEntries", inventory.PotionEntries),
            ("CardRemovalEntry", inventory.CardRemovalEntry is { } removal ? [removal] : []),
        ];
        var matches = new List<MerchantEntry>();
        foreach ((string field, IReadOnlyList<MerchantEntry> entries) in slots)
        {
            IList<JsonNode?> cells = shelf[field] switch
            {
                JsonArray array => array,
                JsonObject single => new List<JsonNode?> { single },
                _ => [],
            };
            for (int i = 0; i < cells.Count; i++)
            {
                if (!JsonNode.DeepEquals(Without(cells[i]!, "_inventory"), bought))
                {
                    continue;
                }
                if (i >= entries.Count)
                {
                    throw Mismatch($"{input.Describe()}买的是货架 {field} 的第 {i} 格，宿主那一栏只有 {entries.Count} 格。");
                }
                matches.Add(entries[i]);
            }
        }
        if (matches.Count != 1)
        {
            throw Mismatch($"{input.Describe()}买的那一件在记录摆着的货架上{(matches.Count == 0 ? "找不到" : $"对上了 {matches.Count} 格")}。");
        }
        return matches[0];
    }

    private static JsonObject Without(JsonNode node, string key)
    {
        JsonObject copy = node.DeepClone().AsObject();
        copy.Remove(key);
        return copy;
    }

    // ---------- 小工具 ----------

    private static int Find(DecisionPoint point, Func<Binding, bool> match, string wanted)
    {
        int found = -1;
        for (int i = 0; i < point.Bindings.Count; i++)
        {
            if (!match(point.Bindings[i]))
            {
                continue;
            }
            if (found >= 0)
            {
                throw Mismatch($"记录里的输入（{wanted}）在宿主的候选动作里对上了不止一个：第 {found} 个和第 {i} 个。");
            }
            found = i;
        }
        if (found < 0)
        {
            string offered = string.Join("；", point.Bindings.Select(static b => b.Label));
            throw Mismatch($"记录里的输入（{wanted}）在宿主这一步（场合 {point.Occasion}）的候选动作里没有。宿主的候选动作：{offered}");
        }
        return found;
    }

    private void NoteFrame(int step, bool auto, DecisionPoint point, int chosen, ReadOnlySpan<byte> frame)
    {
        Span<byte> hash = stackalloc byte[SHA256.HashSizeInBytes];
        SHA256.HashData(frame, hash);
        _frames.Append(CultureInfo.InvariantCulture, $"step {step} {(auto ? "auto" : "chosen")} {point.Candidates.Count} {chosen} {Convert.ToHexStringLower(hash)}\n");
    }

    private void NoteInput(RecordedInput input, string how, int? step, string label)
    {
        Hooks?.Note("input", w =>
        {
            w.WriteNumber("record_seq", input.Seq);
            w.WriteString("record_kind", input.EventKind);
            w.WriteString("how", how);
            if (step is int s)
            {
                w.WriteNumber("step", s);
            }
            else
            {
                w.WriteNull("step");
            }
            w.WriteString("label", label);
        });
    }

    // 宿主照实机走的界面上的一步（ImpliedStep），没有用掉记录里的输入。
    private void NoteImplied(int step, string label)
    {
        Hooks?.Note("implied", w =>
        {
            w.WriteNumber("step", step);
            w.WriteString("label", label);
        });
    }

    private HostFailure Exhaust(string where)
    {
        Exhausted = true;
        return new HostFailure(ExitCode.Ok, $"对拍记录在有效范围里没有下一个输入了；宿主停在{where}。");
    }

    private static RunState Run() => RunManager.Instance.DebugOnlyGetState() ?? throw new HostFailure(ExitCode.Unexpected, "没有进行中的一局。");

    private static HostFailure Mismatch(string message) => new(ExitCode.ReplayMismatch, message);
}
