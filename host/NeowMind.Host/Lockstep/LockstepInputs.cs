using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using NeowMind.Host.Observation;
using NeowMind.Host.Session;
using NeowMind.Protocol;
using NeowMind.Recorder.Capture;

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

    /// <summary>把一个动作直接排进游戏的队列（<see cref="RunSession.ApplyQueued" />）。</summary>
    public Action<Binding>? ApplyQueued { get; set; }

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
    /// Crystal Sphere 小游戏：照记录里玩家点的那一格和当时的工具点。点之前两边看得到的盘面（还剩几次、哪些格子遮着）要相同。
    /// </summary>
    public CrystalSphereMove CrystalSphere(int step, CrystalSphereMinigame game)
    {
        RecordedInput input = Next ?? throw Exhaust("Crystal Sphere 小游戏里等点击");
        if (input.Kind != InputKind.MinigameClick)
        {
            throw Mismatch($"记录的下一个输入是{input.Describe()}，宿主此刻在 Crystal Sphere 小游戏里等点击。");
        }
        JsonObject click = input.Event;
        int remaining = click["divination_count"]!.GetValue<int>();
        HashSet<(int, int)> hidden = click["hidden_cells"]!.AsArray().Select(static cell => (cell![0]!.GetValue<int>(), cell[1]!.GetValue<int>())).ToHashSet();
        bool sameBoard = remaining == game.DivinationCount;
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
            throw Mismatch($"{input.Describe()}点之前记录方的盘面（还剩 {remaining} 次、{hidden.Count} 格遮着）与宿主的（还剩 {game.DivinationCount} 次）不同。");
        }
        CrystalSphereMove move = new(
            Enum.Parse<CrystalSphereMinigame.CrystalSphereToolType>(click["tool"]!.GetValue<string>()),
            click["x"]!.GetValue<int>(),
            click["y"]!.GetValue<int>());
        _next++;
        NoteInput(input, "minigame", step, move.Label);
        return move;
    }

    public void Stopped()
    {
        _stopped = true;
        Hooks?.Stop();
    }

    /// <summary>宿主走到了一个能与记录对上的时点：记录在这个时点之后、游戏还忙着时排进去的动作，现在排进去。</summary>
    public void OnAnchor(string key)
    {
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

        RecordedInput input = Next ?? throw Exhaust($"场合 {point.Occasion} 的决策点上");
        if (input.Kind == InputKind.QueuedAction && input.Anchor != null)
        {
            throw Mismatch($"记录在宿主对应的时点 {input.Anchor} 之后、游戏还没空下来时排进了 {input.ActionType}（{input.Describe()}），宿主没有走到那个时点就停在了决策点（场合 {point.Occasion}）上。");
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
            InputKind.Unsupported => throw Mismatch($"记录的下一个输入是{input.Describe()}，这个宿主构建还不会重走它；宿主此刻在场合 {point.Occasion} 的决策点上。"),
            _ => throw Mismatch($"记录的下一个输入是{input.Describe()}，宿主此刻在场合 {point.Occasion} 的决策点上。"),
        };
        _next++;
        NoteInput(input, "decision", step, point.Bindings[chosen].Label);
        return chosen;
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
        // 游戏交给选择器的选项，就是实机上选牌界面摆出来的牌；记下来与记录里界面摆出的比。
        Hooks?.Note("choice_offer", w =>
        {
            w.WritePropertyName("cards");
            w.WriteStartArray();
            foreach (CardModel option in selection.Options)
            {
                StateDump.Write(w, option, expandModels: true);
            }
            w.WriteEndArray();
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
    private static int FindCardReward(DecisionPoint point, RecordedInput input)
    {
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

    // 领的那一项在最近摆出的那组奖励里的位置：与摆出时的字段逐个相同（"已领走"除外）的那一项。
    private static int FindReward(DecisionPoint point, RecordedInput input)
    {
        JsonObject chosen = WithoutSelectedFlag(input.Event["reward"]!);
        JsonArray offered = input.OfferedRewards ?? throw Mismatch($"{input.Describe()}之前记录里没有摆出过奖励。");
        int index = -1;
        for (int i = 0; i < offered.Count; i++)
        {
            if (JsonNode.DeepEquals(WithoutSelectedFlag(offered[i]!), chosen))
            {
                index = i;
                break;
            }
        }
        if (index < 0)
        {
            throw Mismatch($"{input.Describe()}领的那一项在摆出的那组奖励里找不到。");
        }
        IReadOnlyList<Reward> rewards = point.Rewards!.Rewards;
        return Find(point, b => b.Kind == BindingKind.TakeReward && index < rewards.Count && ReferenceEquals(b.Reward, rewards[index]), $"奖励里的第 {index} 项");
    }

    private static JsonObject WithoutSelectedFlag(JsonNode reward)
    {
        JsonObject copy = reward.DeepClone().AsObject();
        copy.Remove("SuccessfullySelected");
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

    private HostFailure Exhaust(string where)
    {
        Exhausted = true;
        return new HostFailure(ExitCode.Ok, $"对拍记录在有效范围里没有下一个输入了；宿主停在{where}。");
    }

    private static RunState Run() => RunManager.Instance.DebugOnlyGetState() ?? throw new HostFailure(ExitCode.Unexpected, "没有进行中的一局。");

    private static HostFailure Mismatch(string message) => new(ExitCode.ReplayMismatch, message);
}
