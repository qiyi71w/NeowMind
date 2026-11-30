using System.Text.Json;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;

namespace NeowMind.Recorder.Capture;

/// <summary>
/// 一个比对时点上要采的规则状态，以及战斗内决策点的可选项。
/// </summary>
/// <remarks>
/// 状态分三块：游戏联机校验用的完整战斗状态（<see cref="NetFullCombatState" />）、游戏存档用的整局状态（<c>SerializableRun</c>，
/// 用游戏自己的序列化器写成存档原文），以及这两样都不含、而规则会读的状态（<see cref="WriteExtra" />）。
/// </remarks>
public static class RuleState
{
    /// <summary>游戏的完整战斗状态快照，按字段原样写出。</summary>
    public static void WriteNetState(Utf8JsonWriter writer, NetFullCombatState state)
    {
        StateDump.Write(writer, state);
    }

    /// <summary>
    /// 整局状态，即游戏在这一刻存档会写下的内容：用游戏自己的序列化器生成，键和值原样保留，
    /// 只去掉排版用的空白（事件流一个事件占一行）。
    /// </summary>
    public static void WriteRunSave(Utf8JsonWriter writer, SerializableRun save)
    {
        using JsonDocument document = JsonDocument.Parse(JsonSerializationUtility.ToJson(save));
        document.WriteTo(writer);
    }

    /// <summary>
    /// 联机快照和存档都不含、而规则会读的状态。
    /// 每个玩家：回合内状态、完整的玩家随机流（含快照去掉的奖励和商店两条）、遗物和药水的全部字段；战斗进行中再加各牌堆每张卡的全部字段。
    /// 战斗进行中另有：整场战斗、每个生物、每个怪物（下一招、招式状态机、私有随机流）、每个能力的全部字段，战斗历史，待执行的动作及顺序。
    /// </summary>
    public static void WriteExtra(Utf8JsonWriter writer, IRunState run)
    {
        ICombatState? combat = run.Players[0].Creature.CombatState;
        bool inCombat = combat != null && CombatManager.Instance.IsInProgress;
        writer.WriteStartObject();

        writer.WritePropertyName("players");
        writer.WriteStartArray();
        foreach (Player player in run.Players)
        {
            writer.WriteStartObject();
            writer.WriteNumber("net_id", player.NetId);
            writer.WritePropertyName("rng");
            StateDump.Write(writer, player.PlayerRng);
            writer.WritePropertyName("relics");
            WriteEach(writer, player.Relics);
            writer.WritePropertyName("potion_slots");
            WriteEach(writer, player.PotionSlots);
            if (inCombat && player.PlayerCombatState is { } playerCombat)
            {
                writer.WritePropertyName("combat_state");
                StateDump.Write(writer, playerCombat);
                writer.WritePropertyName("piles");
                writer.WriteStartArray();
                foreach (CardPile pile in playerCombat.AllPiles)
                {
                    writer.WriteStartObject();
                    writer.WriteString("pile", pile.Type.ToString());
                    writer.WritePropertyName("cards");
                    WriteEach(writer, pile.Cards);
                    writer.WriteEndObject();
                }
                writer.WriteEndArray();
            }
            writer.WriteEndObject();
        }
        writer.WriteEndArray();

        if (inCombat)
        {
            IReadOnlyList<Creature> creatures = combat!.Creatures;
            writer.WritePropertyName("combat");
            StateDump.Write(writer, combat);
            writer.WritePropertyName("creatures");
            WriteEach(writer, creatures);
            writer.WritePropertyName("monsters");
            writer.WriteStartArray();
            foreach (Creature creature in creatures)
            {
                if (creature.Monster is { } monster)
                {
                    StateDump.Write(writer, monster);
                }
            }
            writer.WriteEndArray();
            writer.WritePropertyName("powers");
            writer.WriteStartArray();
            foreach (Creature creature in creatures)
            {
                foreach (PowerModel power in creature.Powers)
                {
                    StateDump.Write(writer, power);
                }
            }
            writer.WriteEndArray();
            writer.WritePropertyName("history");
            StateDump.Write(writer, CombatManager.Instance.History);
            writer.WritePropertyName("action_queues");
            StateDump.Write(writer, RunManager.Instance.ActionQueueSet);
        }
        writer.WriteEndObject();
    }

    /// <summary>
    /// 一个玩家此刻可以做的动作：战斗中手里每张牌能不能打、可以指向哪些生物，结束回合的相关状态；每个药水栏位能不能用、可以指向哪些生物。
    /// 用游戏自己判断能否打出、目标是否合法的方法，这些方法只做查询。
    /// </summary>
    public static void WritePlayerOptions(Utf8JsonWriter writer, Player player)
    {
        ICombatState? combat = player.Creature.CombatState;
        bool inCombat = combat != null && CombatManager.Instance.IsInProgress && player.PlayerCombatState != null;
        // 战斗外没有战斗里的生物，药水能指向的只有各玩家自己（单人时游戏把这类药水绑到使用者身上）。
        IReadOnlyList<Creature> creatures = inCombat ? combat!.Creatures : player.RunState.Players.Select(p => p.Creature).ToList();
        writer.WriteStartObject();
        writer.WriteBoolean("in_combat", inCombat);
        if (inCombat)
        {
            writer.WritePropertyName("hand");
            writer.WriteStartArray();
            foreach (CardModel card in player.PlayerCombatState!.Hand.Cards)
            {
                writer.WriteStartObject();
                writer.WritePropertyName("card");
                StateDump.TryWriteReference(writer, card);
                bool canPlay = card.CanPlay(out UnplayableReason reason, out AbstractModel? preventer);
                writer.WriteBoolean("can_play", canPlay);
                writer.WriteString("unplayable_reason", reason.ToString());
                writer.WritePropertyName("preventer");
                WriteReferenceOrNull(writer, preventer);
                writer.WriteString("target_type", card.TargetType.ToString());
                writer.WriteBoolean("can_play_untargeted", card.CanPlayTargeting(null));
                writer.WritePropertyName("targets");
                writer.WriteStartArray();
                foreach (Creature target in creatures)
                {
                    if (card.CanPlayTargeting(target))
                    {
                        StateDump.TryWriteReference(writer, target);
                    }
                }
                writer.WriteEndArray();
                writer.WriteEndObject();
            }
            writer.WriteEndArray();
            // 结束回合按钮可用与否还取决于手牌界面的状态；这里记规则一侧的事实：所处阶段、是否已经按过结束回合、动作是否被暂停。
            writer.WritePropertyName("end_turn");
            writer.WriteStartObject();
            writer.WriteString("phase", player.PlayerCombatState.Phase.ToString());
            writer.WriteBoolean("player_ready_to_end_turn", CombatManager.Instance.IsPlayerReadyToEndTurn(player));
            writer.WriteBoolean("player_actions_disabled", CombatManager.Instance.PlayerActionsDisabled);
            writer.WriteString("action_synchronizer_state", RunManager.Instance.ActionQueueSynchronizer.CombatState.ToString());
            writer.WriteEndObject();
        }
        writer.WriteBoolean("can_use_or_remove_potions", player.CanUseOrRemovePotions);
        writer.WritePropertyName("potion_slots");
        writer.WriteStartArray();
        IReadOnlyList<PotionModel?> slots = player.PotionSlots;
        for (int i = 0; i < slots.Count; i++)
        {
            PotionModel? potion = slots[i];
            writer.WriteStartObject();
            writer.WriteNumber("slot", i);
            writer.WritePropertyName("potion");
            WriteReferenceOrNull(writer, potion);
            if (potion != null)
            {
                writer.WriteString("usage", potion.Usage.ToString());
                writer.WriteString("target_type", potion.TargetType.ToString());
                writer.WriteBoolean("passes_custom_usability_check", potion.PassesCustomUsabilityCheck);
                writer.WriteBoolean("is_queued", potion.IsQueued);
                writer.WriteBoolean("valid_untargeted", potion.IsValidTarget(null));
                writer.WritePropertyName("targets");
                writer.WriteStartArray();
                foreach (Creature target in creatures)
                {
                    if (potion.IsValidTarget(target))
                    {
                        StateDump.TryWriteReference(writer, target);
                    }
                }
                writer.WriteEndArray();
            }
            writer.WriteEndObject();
        }
        writer.WriteEndArray();
        writer.WriteEndObject();
    }

    private static void WriteEach<T>(Utf8JsonWriter writer, IEnumerable<T> items)
    {
        writer.WriteStartArray();
        foreach (T item in items)
        {
            StateDump.Write(writer, item);
        }
        writer.WriteEndArray();
    }

    private static void WriteReferenceOrNull(Utf8JsonWriter writer, object? value)
    {
        if (value == null || !StateDump.TryWriteReference(writer, value))
        {
            writer.WriteNullValue();
        }
    }
}
