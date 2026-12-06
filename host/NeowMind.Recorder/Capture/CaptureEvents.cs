using System.Reflection;
using System.Text.Json;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace NeowMind.Recorder.Capture;

/// <summary>
/// 对拍记录里各种事件的内容（信封之外的字段）。记录 mod 和宿主在同样的时点调同一份代码，各自采集。
/// </summary>
/// <remarks>
/// 这里只放与界面无关的部分。只有实机才有的内容（例如地图界面上此刻能点的点）由调用方另写。
/// </remarks>
public static class CaptureEvents
{
    /// <summary>
    /// 一个比对时点：时点说明、位置、联机快照、额外状态；战斗外的时点（或 <paramref name="forceRunSave" />）另带整局状态。
    /// </summary>
    /// <param name="point">往 <c>point</c> 对象里写时点说明。</param>
    public static void WriteCapture(Utf8JsonWriter w, RunState run, Action<Utf8JsonWriter> point, NetFullCombatState netState, AbstractRoom? preFinishedRoom, bool forceRunSave)
    {
        bool inCombat = CombatManager.Instance.IsInProgress;
        w.WritePropertyName("point");
        w.WriteStartObject();
        point(w);
        w.WriteEndObject();
        w.WriteBoolean("in_combat", inCombat);
        WriteLocation(w, run);
        w.WritePropertyName("net_state");
        RuleState.WriteNetState(w, netState);
        w.WritePropertyName("extra");
        RuleState.WriteExtra(w, run);
        // 战斗外的时点另带整局状态（存档原文）。战斗内整局状态不变，联机快照已含随机流。
        if (forceRunSave || !inCombat)
        {
            w.WritePropertyName("run_save");
            RuleState.WriteRunSave(w, RunManager.Instance.ToSave(preFinishedRoom));
        }
    }

    /// <summary>游戏生成联机校验的时点。</summary>
    public static void WriteChecksumPoint(Utf8JsonWriter point, string context, uint checksumId, uint checksum, NetFullCombatState fullState)
    {
        point.WriteString("source", "checksum");
        point.WriteString("context", context);
        point.WriteNumber("checksum_id", checksumId);
        point.WriteNumber("checksum", checksum);
        WriteNullableNumber(point, "action_id", fullState.lastExecutedActionId);
        WriteNullableNumber(point, "hook_id", fullState.lastExecutedHookId);
    }

    /// <summary>游戏不发逐动作校验的两种动作，即"结束玩家回合"和"准备进入敌方回合"。</summary>
    public static bool IsBoundaryAction(GameAction action) => action is EndPlayerTurnAction or ReadyToBeginEnemyTurnAction;

    /// <summary>这两种动作执行完的时点。</summary>
    public static void WriteBoundaryPoint(Utf8JsonWriter point, GameAction action)
    {
        point.WriteString("source", "action_boundary");
        point.WriteString("context", action.GetType().Name);
        WriteNullableNumber(point, "action_id", action.Id);
        point.WriteString("action_type", action.GetType().Name);
    }

    /// <summary>游戏调用存档方法的时点。</summary>
    public static void WriteSavePoint(Utf8JsonWriter point, AbstractRoom? preFinishedRoom)
    {
        point.WriteString("source", "save_run");
        point.WriteString("pre_finished_room", preFinishedRoom?.GetType().Name);
    }

    /// <summary>
    /// 玩家的一个决策：玩家驱动的动作开始执行。投票之后游戏自动排进来的移动不算；选牌暂停之后恢复执行的另记。
    /// </summary>
    public static bool IsDecision(GameAction action)
    {
        return ActionQueueSet.IsGameActionPlayerDriven(action) && action is not MoveToMapCoordAction;
    }

    /// <summary>决策事件的内容：动作、位置、这个玩家此刻的可选项；宝箱选遗物另带可选的遗物。</summary>
    /// <param name="mapOptions">投票选地图点时写地图上此刻能点的点（一个数组）。</param>
    public static void WriteDecision(Utf8JsonWriter w, GameAction action, RunState? run, Action<Utf8JsonWriter> mapOptions)
    {
        w.WriteBoolean("in_combat", CombatManager.Instance.IsInProgress);
        w.WritePropertyName("action");
        WriteAction(w, action, full: false);
        if (run == null)
        {
            return;
        }
        WriteLocation(w, run);
        Player? player = run.GetPlayer(action.OwnerId);
        if (player != null)
        {
            w.WritePropertyName("player_options");
            RuleState.WritePlayerOptions(w, player);
        }
        if (action is VoteForMapCoordAction)
        {
            w.WritePropertyName("map_options");
            mapOptions(w);
        }
        if (action is PickRelicAction)
        {
            w.WritePropertyName("relic_options");
            StateDump.Write(w, RunManager.Instance.TreasureRoomRelicSynchronizer.CurrentRelics, expandModels: true);
        }
    }

    /// <summary>动作：类型、编号、所属玩家、是不是玩家驱动的；<paramref name="full" /> 时另带联机用的动作形式和全部字段。</summary>
    public static void WriteAction(Utf8JsonWriter w, GameAction action, bool full)
    {
        w.WriteStartObject();
        w.WriteString("type", action.GetType().Name);
        WriteNullableNumber(w, "id", action.Id);
        w.WriteNumber("owner", action.OwnerId);
        w.WriteString("action_type", action.ActionType.ToString());
        w.WriteString("state", action.State.ToString());
        w.WriteBoolean("player_driven", ActionQueueSet.IsGameActionPlayerDriven(action));
        if (action is GenericHookGameAction hook)
        {
            w.WriteNumber("hook_id", hook.HookId);
        }
        if (full)
        {
            if (action is not GenericHookGameAction && action.RecordableToReplay)
            {
                w.WritePropertyName("net_action");
                StateDump.Write(w, action.ToNetAction());
            }
            w.WritePropertyName("fields");
            StateDump.Write(w, action);
        }
        w.WriteEndObject();
    }

    /// <summary>选事件选项：序号、事件的全部字段（含当前选项）。玩家此刻的可选项由调用方接着写。</summary>
    public static void WriteEventOption(Utf8JsonWriter w, EventSynchronizer synchronizer, int index)
    {
        w.WriteNumber("index", index);
        w.WritePropertyName("event");
        StateDump.Write(w, synchronizer.GetLocalEvent(), expandModels: true);
    }

    /// <summary>一组奖励摆出来。</summary>
    public static void WriteRewardsOffered(Utf8JsonWriter w, RewardsSet set)
    {
        w.WritePropertyName("set");
        StateDump.Write(w, set, expandModels: true);
    }

    /// <summary>领一项奖励：领的那项和此刻还摆着的各组奖励。玩家此刻的可选项由调用方接着写。</summary>
    public static void WriteRewardSelect(Utf8JsonWriter w, RewardsSetSynchronizer synchronizer, Reward reward)
    {
        w.WritePropertyName("reward");
        StateDump.Write(w, reward, expandModels: true);
        WriteRewardStates(w, synchronizer);
    }

    /// <summary>跳过这组奖励：此刻还摆着的各组奖励。玩家此刻的可选项由调用方接着写。</summary>
    public static void WriteRewardSkip(Utf8JsonWriter w, RewardsSetSynchronizer synchronizer)
    {
        WriteRewardStates(w, synchronizer);
    }

    /// <summary>选休息点的一项：序号和此刻的各项。玩家此刻的可选项由调用方接着写。</summary>
    public static void WriteRestOption(Utf8JsonWriter w, RestSiteSynchronizer synchronizer, int index)
    {
        w.WriteNumber("index", index);
        w.WritePropertyName("options");
        StateDump.Write(w, synchronizer.GetLocalOptions(), expandModels: true);
    }

    /// <summary>宝箱里拿一件遗物（序号）或者跳过（null）：序号和此刻箱里的遗物。玩家此刻的可选项由调用方接着写。</summary>
    public static void WriteTreasurePick(Utf8JsonWriter w, TreasureRoomRelicSynchronizer synchronizer, int? index)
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
        StateDump.Write(w, synchronizer.CurrentRelics, expandModels: true);
    }

    /// <summary>
    /// 在商店买一件：是不是不花钱、能不能取消（只有删牌那一项有这个参数）、这件商品和摆着的货架。玩家此刻的可选项由调用方接着写。
    /// </summary>
    public static void WriteMerchantPurchase(Utf8JsonWriter w, MerchantEntry entry, MerchantInventory? inventory, bool ignoreCost, bool? cancelable)
    {
        w.WriteBoolean("ignore_cost", ignoreCost);
        if (cancelable is bool c)
        {
            w.WriteBoolean("cancelable", c);
        }
        w.WritePropertyName("entry");
        StateDump.Write(w, entry, expandModels: true);
        w.WritePropertyName("inventory");
        StateDump.Write(w, inventory, expandModels: true);
    }

    /// <summary>商店删牌开始选牌：价格和能不能取消。</summary>
    public static void WriteMerchantCardRemoval(Utf8JsonWriter w, int goldCost, bool cancelable)
    {
        w.WriteNumber("gold_cost", goldCost);
        w.WriteBoolean("cancelable", cancelable);
    }

    /// <summary>Crystal Sphere 小游戏开始：小游戏的全部字段。</summary>
    public static void WriteMinigameStarted(Utf8JsonWriter w, CrystalSphereMinigame minigame)
    {
        w.WritePropertyName("minigame");
        StateDump.Write(w, minigame);
    }

    /// <summary>小游戏里换工具：换成的和原来的。</summary>
    public static void WriteMinigameTool(Utf8JsonWriter w, CrystalSphereMinigame minigame, object? tool)
    {
        w.WriteString("tool", tool?.ToString());
        w.WriteString("previous_tool", minigame.CrystalSphereTool.ToString());
    }

    /// <summary>小游戏里点一格：格子、点的那一刻的工具、还剩几次占卜、还遮着的格子。</summary>
    public static void WriteMinigameClick(Utf8JsonWriter w, CrystalSphereMinigame minigame, CrystalSphereCell clickedCell)
    {
        w.WriteNumber("x", clickedCell.X);
        w.WriteNumber("y", clickedCell.Y);
        w.WriteString("tool", minigame.CrystalSphereTool.ToString());
        w.WriteNumber("divination_count", minigame.DivinationCount);
        w.WritePropertyName("hidden_cells");
        w.WriteStartArray();
        CrystalSphereCell[,] cells = minigame.cells;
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
    }

    /// <summary>小游戏结束时揭开的东西。</summary>
    public static void WriteMinigameRewards(Utf8JsonWriter w, List<CrystalSphereItem> revealed)
    {
        w.WritePropertyName("revealed");
        StateDump.Write(w, revealed);
    }

    /// <summary>游戏发起一次选牌：发起的方法和参数。</summary>
    public static void WriteChoiceRequest(Utf8JsonWriter w, MethodBase method, object[] args)
    {
        w.WriteString("method", method.Name);
        WriteArguments(w, method, args);
    }

    /// <summary>方法的各个参数，按参数名写成一个对象。</summary>
    public static void WriteArguments(Utf8JsonWriter w, MethodBase method, object[] args)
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

    /// <summary>位置：第几幕、本幕第几层、地图坐标、当前房间。</summary>
    public static void WriteLocation(Utf8JsonWriter w, RunState run)
    {
        w.WritePropertyName("location");
        w.WriteStartObject();
        w.WriteNumber("act", run.CurrentActIndex);
        w.WriteNumber("act_floor", run.ActFloor);
        w.WritePropertyName("map_coord");
        if (run.CurrentMapCoord is MapCoord coord)
        {
            WriteCoord(w, coord);
        }
        else
        {
            w.WriteNullValue();
        }
        w.WriteString("room", run.CurrentRoom?.GetType().Name);
        w.WriteEndObject();
    }

    public static void WriteCoord(Utf8JsonWriter w, MapCoord coord)
    {
        w.WriteStartObject();
        w.WriteNumber("col", coord.col);
        w.WriteNumber("row", coord.row);
        w.WriteEndObject();
    }

    public static void WriteNullableNumber(Utf8JsonWriter w, string name, uint? value)
    {
        if (value is uint v)
        {
            w.WriteNumber(name, v);
        }
        else
        {
            w.WriteNull(name);
        }
    }

    // 此刻还摆在玩家面前的各组奖励（同步器自己的栈）。
    private static void WriteRewardStates(Utf8JsonWriter w, RewardsSetSynchronizer synchronizer)
    {
        w.WritePropertyName("reward_states");
        StateDump.Write(w, RewardStates.GetValue(synchronizer), expandModels: true);
    }

    private static readonly FieldInfo RewardStates =
        typeof(RewardsSetSynchronizer).GetField("_rewardStates", BindingFlags.Instance | BindingFlags.NonPublic)
        ?? throw new MissingFieldException(nameof(RewardsSetSynchronizer), "_rewardStates");
}
