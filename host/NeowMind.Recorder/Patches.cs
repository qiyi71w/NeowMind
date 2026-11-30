using System.Reflection;
using System.Text.Json;
using HarmonyLib;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Multiplayer.Replay;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using NeowMind.Recorder.Capture;
using ConsoleProcessor = MegaCrit.Sts2.Core.DevConsole.DevConsole;

namespace NeowMind.Recorder;

/// <summary>
/// 记录 mod 装在游戏方法上的挂钩。全部是前缀或后缀：只读参数和游戏状态、写一个事件，不改参数、不改返回值、不跳过原方法。
/// </summary>
internal static class Patches
{
    public readonly record struct Result(string Target, string? Error);

    private const string CardSelectionScreens = "MegaCrit.Sts2.Core.Nodes.Screens.CardSelection.";

    // 选牌界面：它们的静态入口拿到的就是摆给玩家的那组牌。
    private static readonly string[] SelectionScreenTypes =
    [
        "NCardRewardSelectionScreen",
        "NChooseABundleSelectionScreen",
        "NChooseACardSelectionScreen",
        "NCombatPileCardSelectScreen",
        "NDeckCardSelectScreen",
        "NDeckEnchantSelectScreen",
        "NDeckTransformSelectScreen",
        "NDeckUpgradeSelectScreen",
        "NSimpleCardSelectScreen",
    ];

    public static List<Result> Apply(Harmony harmony)
    {
        var results = new List<Result>();

        // 决策入口（不经动作队列的那些）
        Prefix(harmony, results, typeof(EventSynchronizer), nameof(EventSynchronizer.ChooseLocalOption), [typeof(int)], nameof(EventOption));
        Prefix(harmony, results, typeof(RestSiteSynchronizer), nameof(RestSiteSynchronizer.ChooseLocalOption), [typeof(int)], nameof(RestSiteOption));
        Prefix(harmony, results, typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.BeginRewardsSet), [typeof(RewardsSet)], nameof(RewardsOffered));
        Prefix(harmony, results, typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.SelectLocalReward), [typeof(Reward)], nameof(RewardSelect));
        Prefix(harmony, results, typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.SkipLocalRewardsSet), [], nameof(RewardSkip));
        Prefix(harmony, results, typeof(TreasureRoomRelicSynchronizer), nameof(TreasureRoomRelicSynchronizer.PickRelicLocally), [typeof(int?)], nameof(TreasurePick));
        Prefix(harmony, results, typeof(ActChangeSynchronizer), nameof(ActChangeSynchronizer.SetLocalPlayerReady), [], nameof(ActReady));
        Prefix(harmony, results, typeof(MerchantEntry), nameof(MerchantEntry.OnTryPurchaseWrapper), [typeof(MerchantInventory), typeof(bool)], nameof(MerchantPurchase));
        Prefix(harmony, results, typeof(MerchantCardRemovalEntry), nameof(MerchantCardRemovalEntry.OnTryPurchaseWrapper), [typeof(MerchantInventory), typeof(bool), typeof(bool)], nameof(MerchantCardRemovalPurchase));
        Prefix(harmony, results, typeof(OneOffSynchronizer), nameof(OneOffSynchronizer.DoLocalMerchantCardRemoval), [typeof(int), typeof(bool)], nameof(MerchantCardRemoval));

        // 选牌：发起（参数）、摆出的选项（界面入口）、结果另由 PlayerChoiceReceived 事件记
        foreach (MethodInfo method in typeof(CardSelectCmd).GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly))
        {
            if (method.Name.StartsWith("From", StringComparison.Ordinal))
            {
                Prefix(harmony, results, method, nameof(ChoiceRequest));
            }
        }
        foreach (string typeName in SelectionScreenTypes)
        {
            Type? type = AccessTools.TypeByName(CardSelectionScreens + typeName);
            if (type == null)
            {
                results.Add(new Result(CardSelectionScreens + typeName, "找不到类型"));
                continue;
            }
            foreach (MethodInfo method in type.GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly))
            {
                if (method.Name is "ShowScreen" or "Create")
                {
                    Prefix(harmony, results, method, nameof(ChoiceOptions));
                }
            }
        }
        Prefix(harmony, results, typeof(NPlayerHand), nameof(NPlayerHand.SelectCards), null, nameof(HandSelection));
        // 选牌奖励里重抽之后，游戏在同一个界面上换一组牌，不再走上面的静态入口。
        Prefix(harmony, results, typeof(MegaCrit.Sts2.Core.Nodes.Screens.CardSelection.NCardRewardSelectionScreen), "RefreshOptions", null, nameof(ChoiceOptions));

        // Crystal Sphere 小游戏里玩家的输入
        Prefix(harmony, results, typeof(CrystalSphereMinigame), nameof(CrystalSphereMinigame.PlayMinigame), [], nameof(MinigameStarted));
        Prefix(harmony, results, typeof(CrystalSphereMinigame), nameof(CrystalSphereMinigame.SetTool), null, nameof(MinigameTool));
        Prefix(harmony, results, typeof(CrystalSphereMinigame), nameof(CrystalSphereMinigame.CellClicked), [typeof(CrystalSphereCell)], nameof(MinigameClick));
        Prefix(harmony, results, typeof(OneOffSynchronizer), nameof(OneOffSynchronizer.DoLocalCrystalSphereRewards), [typeof(Player), typeof(Rng), typeof(List<CrystalSphereItem>)], nameof(MinigameRewards));

        // 划定一局有效范围的事件：调试命令、退到主菜单、放弃、清理、结束、从存档继续
        Prefix(harmony, results, typeof(ConsoleProcessor), nameof(ConsoleProcessor.ProcessCommand), [typeof(string)], nameof(DebugCommand));
        Prefix(harmony, results, typeof(NGame), nameof(NGame.ReturnToMainMenu), [], nameof(MainMenu));
        Prefix(harmony, results, typeof(RunManager), nameof(RunManager.Abandon), [], nameof(Abandon));
        Prefix(harmony, results, typeof(RunManager), nameof(RunManager.CleanUp), [typeof(bool)], nameof(CleanUp));
        Prefix(harmony, results, typeof(RunManager), nameof(RunManager.OnEnded), [typeof(bool)], nameof(RunEnded));
        Prefix(harmony, results, typeof(RunManager), nameof(RunManager.SetUpNewSingleplayer), null, nameof(NewRun));
        Prefix(harmony, results, typeof(RunManager), nameof(RunManager.SetUpSavedSingleplayer), null, nameof(SavedRun));

        // 房间边界的存档，和每场战斗结束时游戏写下的回放
        Prefix(harmony, results, typeof(SaveManager), nameof(SaveManager.SaveRun), [typeof(AbstractRoom), typeof(bool)], nameof(SaveRun));
        Postfix(harmony, results, typeof(CombatReplayWriter), nameof(CombatReplayWriter.WriteReplay), [typeof(string), typeof(bool)], nameof(ReplayWritten));

        return results;
    }

    // ---------- 安装 ----------

    private static void Prefix(Harmony harmony, List<Result> results, Type type, string name, Type[]? parameters, string handler)
    {
        MethodInfo? method = AccessTools.Method(type, name, parameters);
        if (method == null)
        {
            results.Add(new Result($"{type.FullName}.{name}", "找不到方法"));
            return;
        }
        Prefix(harmony, results, method, handler);
    }

    private static void Prefix(Harmony harmony, List<Result> results, MethodInfo method, string handler)
    {
        Install(results, method, () => harmony.Patch(method, prefix: new HarmonyMethod(typeof(Patches), handler)));
    }

    private static void Postfix(Harmony harmony, List<Result> results, Type type, string name, Type[] parameters, string handler)
    {
        MethodInfo? method = AccessTools.Method(type, name, parameters);
        if (method == null)
        {
            results.Add(new Result($"{type.FullName}.{name}", "找不到方法"));
            return;
        }
        Install(results, method, () => harmony.Patch(method, postfix: new HarmonyMethod(typeof(Patches), handler)));
    }

    private static void Install(List<Result> results, MethodInfo method, Action patch)
    {
        string target = $"{method.DeclaringType?.FullName}.{method.Name}({string.Join(", ", method.GetParameters().Select(p => p.ParameterType.Name))})";
        try
        {
            patch();
            results.Add(new Result(target, null));
        }
        catch (Exception e)
        {
            results.Add(new Result(target, e.Message));
        }
    }

    // ---------- 决策入口 ----------

    private static void EventOption(EventSynchronizer __instance, int index)
    {
        Recorder.Hook("event_option", r => r.Write("event_option", w =>
        {
            w.WriteNumber("index", index);
            w.WritePropertyName("event");
            StateDump.Write(w, __instance.GetLocalEvent(), expandModels: true);
            r.WriteLocalPlayerOptions(w);
        }));
    }

    private static void RestSiteOption(RestSiteSynchronizer __instance, int index)
    {
        Recorder.Hook("rest_option", r => r.Write("rest_option", w =>
        {
            w.WriteNumber("index", index);
            w.WritePropertyName("options");
            StateDump.Write(w, __instance.GetLocalOptions(), expandModels: true);
            r.WriteLocalPlayerOptions(w);
        }));
    }

    private static void RewardsOffered(RewardsSet set)
    {
        Recorder.Hook("rewards_offered", r => r.Write("rewards_offered", w =>
        {
            w.WritePropertyName("set");
            StateDump.Write(w, set, expandModels: true);
        }));
    }

    private static void RewardSelect(RewardsSetSynchronizer __instance, Reward reward)
    {
        Recorder.Hook("reward_select", r => r.Write("reward_select", w =>
        {
            w.WritePropertyName("reward");
            StateDump.Write(w, reward, expandModels: true);
            WriteRewardStates(w, __instance);
            r.WriteLocalPlayerOptions(w);
        }));
    }

    private static void RewardSkip(RewardsSetSynchronizer __instance)
    {
        Recorder.Hook("reward_skip", r => r.Write("reward_skip", w =>
        {
            WriteRewardStates(w, __instance);
            r.WriteLocalPlayerOptions(w);
        }));
    }

    // 此刻还摆在玩家面前的各组奖励（同步器自己的栈）。
    private static void WriteRewardStates(Utf8JsonWriter w, RewardsSetSynchronizer synchronizer)
    {
        w.WritePropertyName("reward_states");
        StateDump.Write(w, RewardStates.GetValue(synchronizer), expandModels: true);
    }

    private static readonly FieldInfo RewardStates = AccessTools.Field(typeof(RewardsSetSynchronizer), "_rewardStates");

    private static void TreasurePick(TreasureRoomRelicSynchronizer __instance, int? index)
    {
        Recorder.Hook("treasure_pick", r => r.Write("treasure_pick", w =>
        {
            if (index is int i)
            {
                w.WriteNumber("index", i);
            }
            else
            {
                w.WriteNull("index");
            }
            w.WritePropertyName("relics");
            StateDump.Write(w, __instance.CurrentRelics, expandModels: true);
            r.WriteLocalPlayerOptions(w);
        }));
    }

    private static void ActReady()
    {
        Recorder.Hook("act_ready", r => r.Write("act_ready", _ => { }));
    }

    private static void MerchantPurchase(MerchantEntry __instance, MerchantInventory? inventory, bool ignoreCost)
    {
        Recorder.Hook("merchant_purchase", r => WriteMerchantPurchase(r, __instance, inventory, ignoreCost, cancelable: null));
    }

    private static void MerchantCardRemovalPurchase(MerchantCardRemovalEntry __instance, MerchantInventory? inventory, bool ignoreCost, bool cancelable)
    {
        Recorder.Hook("merchant_purchase", r => WriteMerchantPurchase(r, __instance, inventory, ignoreCost, cancelable));
    }

    private static void WriteMerchantPurchase(Recorder recorder, MerchantEntry entry, MerchantInventory? inventory, bool ignoreCost, bool? cancelable)
    {
        MerchantInventory? shown = inventory ?? (recorder.Run?.CurrentRoom as MerchantRoom)?.GetLocalInventory();
        recorder.Write("merchant_purchase", w =>
        {
            w.WriteBoolean("ignore_cost", ignoreCost);
            if (cancelable is bool c)
            {
                w.WriteBoolean("cancelable", c);
            }
            w.WritePropertyName("entry");
            StateDump.Write(w, entry, expandModels: true);
            w.WritePropertyName("inventory");
            StateDump.Write(w, shown, expandModels: true);
            recorder.WriteLocalPlayerOptions(w);
        });
    }

    private static void MerchantCardRemoval(int goldCost, bool cancelable)
    {
        Recorder.Hook("merchant_card_removal", r => r.Write("merchant_card_removal", w =>
        {
            w.WriteNumber("gold_cost", goldCost);
            w.WriteBoolean("cancelable", cancelable);
        }));
    }

    // ---------- 选牌 ----------

    private static void ChoiceRequest(MethodBase __originalMethod, object[] __args)
    {
        Recorder.Hook("choice_request", r => r.Write("choice_request", w =>
        {
            w.WriteString("method", __originalMethod.Name);
            WriteArguments(w, __originalMethod, __args);
        }));
    }

    private static void ChoiceOptions(MethodBase __originalMethod, object[] __args)
    {
        Recorder.Hook("choice_options", r => r.Write("choice_options", w =>
        {
            w.WriteString("screen", __originalMethod.DeclaringType?.Name);
            w.WriteString("method", __originalMethod.Name);
            WriteArguments(w, __originalMethod, __args);
            // 只给了牌堆和过滤条件的界面，另把过滤后可选的牌列出来。
            CardPile? pile = __args.OfType<CardPile>().FirstOrDefault();
            if (pile != null)
            {
                Func<CardModel, bool>? filter = __args.OfType<Func<CardModel, bool>>().FirstOrDefault();
                WriteEligible(w, pile.Cards, filter);
            }
        }));
    }

    private static void HandSelection(MethodBase __originalMethod, object[] __args)
    {
        Recorder.Hook("choice_options", r => r.Write("choice_options", w =>
        {
            w.WriteString("screen", nameof(NPlayerHand));
            w.WriteString("method", __originalMethod.Name);
            WriteArguments(w, __originalMethod, __args);
            Player? me = r.Run == null ? null : MegaCrit.Sts2.Core.Context.LocalContext.GetMe(r.Run);
            if (me?.PlayerCombatState is { } combatState)
            {
                Func<CardModel, bool>? filter = __args.OfType<Func<CardModel, bool>>().FirstOrDefault();
                WriteEligible(w, combatState.Hand.Cards, filter);
            }
        }));
    }

    // 过滤条件是游戏自己的判断（例如"能升级"），只做查询。
    private static void WriteEligible(Utf8JsonWriter w, IReadOnlyList<CardModel> cards, Func<CardModel, bool>? filter)
    {
        w.WritePropertyName("eligible");
        w.WriteStartArray();
        foreach (CardModel card in cards)
        {
            if (filter == null || filter(card))
            {
                StateDump.Write(w, card, expandModels: true);
            }
        }
        w.WriteEndArray();
    }

    private static void WriteArguments(Utf8JsonWriter w, MethodBase method, object[] args)
    {
        ParameterInfo[] parameters = method.GetParameters();
        w.WritePropertyName("args");
        w.WriteStartObject();
        for (int i = 0; i < parameters.Length && i < args.Length; i++)
        {
            w.WritePropertyName(parameters[i].Name ?? $"arg{i}");
            StateDump.Write(w, args[i], expandModels: true);
        }
        w.WriteEndObject();
    }

    // ---------- Crystal Sphere ----------

    private static void MinigameStarted(CrystalSphereMinigame __instance)
    {
        Recorder.Hook("minigame_started", r => r.Write("minigame_started", w =>
        {
            w.WritePropertyName("minigame");
            StateDump.Write(w, __instance);
        }));
    }

    private static void MinigameTool(CrystalSphereMinigame __instance, object[] __args)
    {
        Recorder.Hook("minigame_tool", r => r.Write("minigame_tool", w =>
        {
            w.WriteString("tool", __args[0]?.ToString());
            w.WriteString("previous_tool", __instance.CrystalSphereTool.ToString());
        }));
    }

    private static void MinigameClick(CrystalSphereMinigame __instance, CrystalSphereCell clickedCell)
    {
        Recorder.Hook("minigame_click", r => r.Write("minigame_click", w =>
        {
            w.WriteNumber("x", clickedCell.X);
            w.WriteNumber("y", clickedCell.Y);
            w.WriteString("tool", __instance.CrystalSphereTool.ToString());
            w.WriteNumber("divination_count", __instance.DivinationCount);
            w.WritePropertyName("hidden_cells");
            w.WriteStartArray();
            CrystalSphereCell[,] cells = __instance.cells;
            for (int x = 0; x < cells.GetLength(0); x++)
            {
                for (int y = 0; y < cells.GetLength(1); y++)
                {
                    if (cells[x, y].IsHidden)
                    {
                        w.WriteStartArray();
                        w.WriteNumberValue(x);
                        w.WriteNumberValue(y);
                        w.WriteEndArray();
                    }
                }
            }
            w.WriteEndArray();
        }));
    }

    private static void MinigameRewards(List<CrystalSphereItem> revealed)
    {
        Recorder.Hook("minigame_rewards", r => r.Write("minigame_rewards", w =>
        {
            w.WritePropertyName("revealed");
            StateDump.Write(w, revealed);
        }));
    }

    // ---------- 有效范围 ----------

    private static void DebugCommand(string inputValue)
    {
        Recorder.Hook("debug_command", r => r.Write("debug_command", w => w.WriteString("text", inputValue)));
    }

    private static void MainMenu()
    {
        Recorder.Hook("main_menu", r => r.Write("main_menu", _ => { }));
    }

    private static void Abandon()
    {
        Recorder.Hook("abandon", r => r.Write("abandon", _ => { }));
    }

    private static void CleanUp(bool graceful)
    {
        Recorder.Hook("run_cleanup", r => r.Write("run_cleanup", w =>
        {
            w.WriteBoolean("graceful", graceful);
            w.WriteBoolean("in_progress", RunManager.Instance.IsInProgress);
        }));
    }

    private static void RunEnded(bool isVictory)
    {
        Recorder.Hook("run_ended", r => r.Write("run_ended", w => w.WriteBoolean("victory", isVictory)));
    }

    private static void NewRun()
    {
        Recorder.Hook("run_setup", r => r.Write("run_setup", w => w.WriteBoolean("from_save", false)));
    }

    private static void SavedRun(SerializableRun save)
    {
        Recorder.Hook("run_setup", r =>
        {
            r.MarkNextRunFromSave();
            r.Write("run_setup", w =>
            {
                w.WriteBoolean("from_save", true);
                w.WritePropertyName("save");
                RuleState.WriteRunSave(w, save);
            });
        });
    }

    // ---------- 存档和回放 ----------

    private static void SaveRun(AbstractRoom? preFinishedRoom)
    {
        Recorder.Hook("save_run", r => r.OnSaveRun(preFinishedRoom));
    }

    private static void ReplayWritten(CombatReplayWriter __instance, string filePath)
    {
        if (!__instance.IsEnabled)
        {
            return;
        }
        Recorder.Hook("combat_replay", r => r.CopyCombatReplay(filePath));
    }
}
