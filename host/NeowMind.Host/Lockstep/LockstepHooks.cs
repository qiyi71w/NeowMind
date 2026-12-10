using System.Reflection;
using System.Text.Json;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using NeowMind.Host.Session;
using NeowMind.Recorder.Capture;

namespace NeowMind.Host.Lockstep;

/// <summary>
/// 对拍重走时宿主挂在游戏上的挂钩：在记录 mod 采集的同样时点，用同一份采集代码写宿主一侧的私有比对输入
/// （<see cref="CaptureLog" />，可以不开），并把每个能与记录对上的时点交给 <see cref="LockstepInputs" />
/// （见 <see cref="LockstepRecord.AnchorKey" />）。
/// </summary>
/// <remarks>
/// <para>
/// 测试开关下游戏不生成联机校验，这里在游戏调用校验的入口前自己采（入口本身原样执行，测试开关下它什么都不做）。
/// 校验编号是这一局里调用这个入口的次数，与实机上校验器的编号同样从 0 起。
/// </para>
/// <para>挂钩全是前缀和事件订阅：只读，不改参数、返回值和游戏状态。只在对拍重走的进程里装。</para>
/// </remarks>
internal sealed class LockstepHooks
{
    private static LockstepHooks? _current;
    private static bool _patched;

    private readonly CaptureLog? _log;
    private readonly Action<string> _anchor;
    private RunState? _run;
    private uint _checksums;
    private long _saves;
    private bool _stopped = true;

    private LockstepHooks(CaptureLog? log, Action<string> anchor)
    {
        _log = log;
        _anchor = anchor;
    }

    /// <summary>
    /// 装上一份挂钩，下一局开局时接上。对游戏方法的前缀一个进程只挂一次，转给当前这一份；
    /// 同一进程里先后重走几局的（对拍的核对场景）用完一份先 <see cref="Remove" /> 再装下一份。
    /// </summary>
    /// <param name="log">宿主一侧的比对输入写到哪里；null 时不采，只交出时点。</param>
    /// <param name="anchor">每个能与记录对上的时点的键。</param>
    public static LockstepHooks Install(CaptureLog? log, Action<string> anchor)
    {
        LockstepHooks hooks = new(log, anchor);
        _current = hooks;
        RunManager.Instance.RunStarted += hooks.OnRunStarted;
        if (_patched)
        {
            return hooks;
        }
        _patched = true;
        Harmony harmony = new("neowmind.host.lockstep");
        Patch(harmony, typeof(ChecksumTracker), nameof(ChecksumTracker.GenerateChecksum), [typeof(string), typeof(GameAction)], nameof(ChecksumPrefix));
        Patch(harmony, typeof(SaveManager), nameof(SaveManager.SaveRun), [typeof(AbstractRoom), typeof(bool)], nameof(SaveRunPrefix));
        Patch(harmony, typeof(EventSynchronizer), nameof(EventSynchronizer.ChooseLocalOption), [typeof(int)], nameof(EventOptionPrefix));
        Patch(harmony, typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.BeginRewardsSet), [typeof(RewardsSet)], nameof(RewardsOfferedPrefix));
        Patch(harmony, typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.SelectLocalReward), [typeof(Reward)], nameof(RewardSelectPrefix));
        Patch(harmony, typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.SkipLocalRewardsSet), [], nameof(RewardSkipPrefix));
        Patch(harmony, typeof(RestSiteSynchronizer), nameof(RestSiteSynchronizer.ChooseLocalOption), [typeof(int)], nameof(RestOptionPrefix));
        Patch(harmony, typeof(TreasureRoomRelicSynchronizer), nameof(TreasureRoomRelicSynchronizer.PickRelicLocally), [typeof(int?)], nameof(TreasurePickPrefix));
        Patch(harmony, typeof(ActChangeSynchronizer), nameof(ActChangeSynchronizer.SetLocalPlayerReady), [], nameof(ActReadyPrefix));
        Patch(harmony, typeof(MerchantEntry), nameof(MerchantEntry.OnTryPurchaseWrapper), [typeof(MerchantInventory), typeof(bool)], nameof(MerchantPurchasePrefix));
        Patch(harmony, typeof(MerchantCardRemovalEntry), nameof(MerchantCardRemovalEntry.OnTryPurchaseWrapper), [typeof(MerchantInventory), typeof(bool), typeof(bool)], nameof(MerchantCardRemovalPurchasePrefix));
        Patch(harmony, typeof(OneOffSynchronizer), nameof(OneOffSynchronizer.DoLocalMerchantCardRemoval), [typeof(int), typeof(bool)], nameof(MerchantCardRemovalPrefix));
        Patch(harmony, typeof(CrystalSphereMinigame), nameof(CrystalSphereMinigame.PlayMinigame), [], nameof(MinigameStartedPrefix));
        Patch(harmony, typeof(CrystalSphereMinigame), nameof(CrystalSphereMinigame.SetTool), null, nameof(MinigameToolPrefix));
        Patch(harmony, typeof(CrystalSphereMinigame), nameof(CrystalSphereMinigame.CellClicked), [typeof(CrystalSphereCell)], nameof(MinigameClickPrefix));
        Patch(harmony, typeof(OneOffSynchronizer), nameof(OneOffSynchronizer.DoLocalCrystalSphereRewards), [typeof(Player), typeof(Rng), typeof(List<CrystalSphereItem>)], nameof(MinigameRewardsPrefix));
        HarmonyMethod choiceRequest = new(typeof(LockstepHooks), nameof(ChoiceRequestPrefix));
        foreach (MethodInfo method in typeof(CardSelectCmd).GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly))
        {
            if (method.Name.StartsWith("From", StringComparison.Ordinal))
            {
                harmony.Patch(method, prefix: choiceRequest);
            }
        }
        return hooks;
    }

    /// <summary>这一局停下了：之后游戏里发生的事不采、不交出。</summary>
    public void Stop()
    {
        _stopped = true;
    }

    /// <summary>撤下这一份：之后不采、不交出，下一局开局时也不再接上。</summary>
    public void Remove()
    {
        _stopped = true;
        RunManager.Instance.RunStarted -= OnRunStarted;
        if (_current == this)
        {
            _current = null;
        }
    }

    // parameters 为 null 时按名字取（方法没有重载）。
    private static void Patch(Harmony harmony, Type type, string name, Type[]? parameters, string prefix)
    {
        MethodInfo method = AccessTools.Method(type, name, parameters)
            ?? throw new HostFailure(ExitCode.Unexpected, $"找不到要挂钩的方法 {type.FullName}.{name}。");
        harmony.Patch(method, prefix: new HarmonyMethod(typeof(LockstepHooks), prefix));
    }

    private void OnRunStarted(RunState state)
    {
        _run = state;
        _checksums = 0;
        _saves = 0;
        _stopped = false;
        RunManager manager = RunManager.Instance;
        manager.ActionQueueSet.ActionEnqueued += OnActionEnqueued;
        manager.ActionExecutor.BeforeActionExecuted += OnBeforeActionExecuted;
        manager.ActionExecutor.JustBeforeActionFinishedExecuting += OnActionFinishing;
        manager.ActionExecutor.AfterActionExecuted += OnActionExecuted;
        // 比对程序靠它把两边的玩家编号都换成"本地玩家"（实机是平台账号编号，宿主不是）。
        Player? me = MegaCrit.Sts2.Core.Context.LocalContext.GetMe(state);
        Log("host_run_started", w => w.WriteNumber("local_net_id", me?.NetId ?? 0UL));
    }

    private bool Active([System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out RunState? run)
    {
        run = _run;
        return !_stopped && run != null;
    }

    private void Log(string kind, Action<Utf8JsonWriter> body)
    {
        _log?.Write(kind, body);
    }

    // ---------- 比对时点 ----------
    // 每个比对点在采集之前和之后各交出一个时点（LockstepRecord.BeforeKey、AnchorKey）。

    private static void ChecksumPrefix(ChecksumTracker __instance, string context, GameAction? action)
    {
        LockstepHooks? hooks = _current;
        if (hooks == null || !hooks.Active(out RunState? run))
        {
            return;
        }
        uint id = hooks._checksums++;
        string key = LockstepRecord.AnchorKey("checksum", id);
        hooks._anchor(LockstepRecord.BeforeKey(key));
        if (hooks._log != null)
        {
            NetFullCombatState state = NetFullCombatState.FromRun(run, action);
            uint checksum = __instance.GenerateChecksum(state);
            hooks.Log("capture", w => CaptureEvents.WriteCapture(
                w, run, point => CaptureEvents.WriteChecksumPoint(point, context, id, checksum, state), state, preFinishedRoom: null, forceRunSave: false));
        }
        hooks._anchor(key);
    }

    private static void SaveRunPrefix(AbstractRoom? preFinishedRoom)
    {
        LockstepHooks? hooks = _current;
        if (hooks == null || !hooks.Active(out RunState? run) || !RunManager.Instance.IsInProgress)
        {
            return;
        }
        string key = LockstepRecord.AnchorKey("save", hooks._saves++);
        hooks._anchor(LockstepRecord.BeforeKey(key));
        hooks.Log("capture", w => CaptureEvents.WriteCapture(
            w, run, point => CaptureEvents.WriteSavePoint(point, preFinishedRoom), NetFullCombatState.FromRun(run, null), preFinishedRoom, forceRunSave: true));
        hooks._anchor(key);
    }

    private void OnActionFinishing(GameAction action)
    {
        if (!Active(out RunState? run) || !CombatManager.Instance.IsInProgress || !CaptureEvents.IsBoundaryAction(action))
        {
            return;
        }
        string key = LockstepRecord.AnchorKey("boundary", action.Id ?? 0);
        _anchor(LockstepRecord.BeforeKey(key));
        Log("capture", w => CaptureEvents.WriteCapture(
            w, run, point => CaptureEvents.WriteBoundaryPoint(point, action), NetFullCombatState.FromRun(run, action), preFinishedRoom: null, forceRunSave: false));
        _anchor(key);
    }

    // ---------- 动作和决策 ----------

    private void OnActionEnqueued(GameAction action)
    {
        if (!Active(out _))
        {
            return;
        }
        Log("action_enqueued", w =>
        {
            w.WriteBoolean("in_combat", CombatManager.Instance.IsInProgress);
            w.WritePropertyName("action");
            CaptureEvents.WriteAction(w, action, full: true);
        });
        _anchor(LockstepRecord.AnchorKey("enqueued", action.Id ?? 0));
    }

    private void OnBeforeActionExecuted(GameAction action)
    {
        // 测试开关下执行器走不等界面的那一支，不把动作的"即将完成"接到自己的"动作即将执行完"上，
        // 于是游戏的逐动作校验（以及两个回合边界动作的采集点）在宿主里不发生。这里照实机那一支接上：
        // 每次开始执行时订阅一次，转给执行器自己的处理方法；它只在动作确实完成时发"动作即将执行完"，订阅它的只有校验。
        action.JustBeforeFinished -= ForwardJustBeforeFinished;
        action.JustBeforeFinished += ForwardJustBeforeFinished;
        if (!Active(out RunState? run) || !CaptureEvents.IsDecision(action))
        {
            return;
        }
        if (action.State == GameActionState.ReadyToResumeExecuting)
        {
            Log("action_resumed", w =>
            {
                w.WriteBoolean("in_combat", CombatManager.Instance.IsInProgress);
                w.WritePropertyName("action");
                CaptureEvents.WriteAction(w, action, full: false);
            });
            _anchor(LockstepRecord.AnchorKey("resumed", action.Id ?? 0));
            return;
        }
        Log("decision", w => CaptureEvents.WriteDecision(w, action, run, inner => WriteMapOptions(inner, run)));
        _anchor(LockstepRecord.AnchorKey("started", action.Id ?? 0));
    }

    private void OnActionExecuted(GameAction action)
    {
        if (!Active(out _))
        {
            return;
        }
        Log("action_executed", w =>
        {
            w.WriteBoolean("in_combat", CombatManager.Instance.IsInProgress);
            w.WritePropertyName("action");
            CaptureEvents.WriteAction(w, action, full: false);
        });
        _anchor(LockstepRecord.AnchorKey("executed", action.Id ?? 0));
    }

    private static void ForwardJustBeforeFinished(GameAction action)
    {
        JustBeforeActionFinished.Invoke(RunManager.Instance.ActionExecutor, [action]);
    }

    private static readonly MethodInfo JustBeforeActionFinished = AccessTools.Method(typeof(ActionExecutor), "JustBeforeActionFinished", [typeof(GameAction)])
        ?? throw new HostFailure(ExitCode.Unexpected, "找不到 ActionExecutor.JustBeforeActionFinished。");

    // 地图上此刻能走到的点：宿主没有地图界面，用宿主自己给候选动作的同一份（RunSession.TravelablePoints）。实机一侧另带界面节点的类型。
    private static void WriteMapOptions(Utf8JsonWriter w, RunState run)
    {
        w.WriteStartArray();
        foreach (MapPoint point in RunSession.TravelablePoints(run))
        {
            w.WriteStartObject();
            w.WritePropertyName("coord");
            CaptureEvents.WriteCoord(w, point.coord);
            w.WriteString("point_type", point.PointType.ToString());
            w.WriteEndObject();
        }
        w.WriteEndArray();
    }

    // ---------- 不经动作队列的决策 ----------

    private static void EventOptionPrefix(EventSynchronizer __instance, int index)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out RunState? run))
        {
            hooks.Log("event_option", w =>
            {
                CaptureEvents.WriteEventOption(w, __instance, index);
                WriteLocalPlayerOptions(w, run);
            });
        }
    }

    private static void RewardsOfferedPrefix(RewardsSet set)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out _))
        {
            hooks.Log("rewards_offered", w => CaptureEvents.WriteRewardsOffered(w, set));
        }
    }

    private static void RewardSelectPrefix(RewardsSetSynchronizer __instance, Reward reward)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out RunState? run))
        {
            hooks.Log("reward_select", w =>
            {
                CaptureEvents.WriteRewardSelect(w, __instance, reward);
                WriteLocalPlayerOptions(w, run);
            });
        }
    }

    private static void RewardSkipPrefix(RewardsSetSynchronizer __instance)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out RunState? run))
        {
            hooks.Log("reward_skip", w =>
            {
                CaptureEvents.WriteRewardSkip(w, __instance);
                WriteLocalPlayerOptions(w, run);
            });
        }
    }

    private static void ChoiceRequestPrefix(MethodBase __originalMethod, object[] __args)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out _))
        {
            hooks.Log("choice_request", w => CaptureEvents.WriteChoiceRequest(w, __originalMethod, __args));
        }
    }

    private static void RestOptionPrefix(RestSiteSynchronizer __instance, int index)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out RunState? run))
        {
            hooks.Log("rest_option", w =>
            {
                CaptureEvents.WriteRestOption(w, __instance, index);
                WriteLocalPlayerOptions(w, run);
            });
        }
    }

    private static void TreasurePickPrefix(TreasureRoomRelicSynchronizer __instance, int? index)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out RunState? run))
        {
            hooks.Log("treasure_pick", w =>
            {
                CaptureEvents.WriteTreasurePick(w, __instance, index);
                WriteLocalPlayerOptions(w, run);
            });
        }
    }

    private static void ActReadyPrefix()
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out _))
        {
            hooks.Log("act_ready", static _ => { });
        }
    }

    private static void MerchantPurchasePrefix(MerchantEntry __instance, MerchantInventory? inventory, bool ignoreCost)
    {
        LogMerchantPurchase(__instance, inventory, ignoreCost, cancelable: null);
    }

    private static void MerchantCardRemovalPurchasePrefix(MerchantCardRemovalEntry __instance, MerchantInventory? inventory, bool ignoreCost, bool cancelable)
    {
        LogMerchantPurchase(__instance, inventory, ignoreCost, cancelable);
    }

    private static void LogMerchantPurchase(MerchantEntry entry, MerchantInventory? inventory, bool ignoreCost, bool? cancelable)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out RunState? run))
        {
            // 与记录 mod 相同：调用方没给货架时取当前商店里本地玩家的那一份。
            MerchantInventory? shown = inventory ?? (run.CurrentRoom as MerchantRoom)?.GetLocalInventory();
            hooks.Log("merchant_purchase", w =>
            {
                CaptureEvents.WriteMerchantPurchase(w, entry, shown, ignoreCost, cancelable);
                WriteLocalPlayerOptions(w, run);
            });
        }
    }

    private static void MerchantCardRemovalPrefix(int goldCost, bool cancelable)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out _))
        {
            hooks.Log("merchant_card_removal", w => CaptureEvents.WriteMerchantCardRemoval(w, goldCost, cancelable));
        }
    }

    // ---------- Crystal Sphere ----------

    private static void MinigameStartedPrefix(CrystalSphereMinigame __instance)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out _))
        {
            hooks.Log("minigame_started", w => CaptureEvents.WriteMinigameStarted(w, __instance));
        }
    }

    private static void MinigameToolPrefix(CrystalSphereMinigame __instance, object[] __args)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out _))
        {
            hooks.Log("minigame_tool", w => CaptureEvents.WriteMinigameTool(w, __instance, __args[0]));
        }
    }

    private static void MinigameClickPrefix(CrystalSphereMinigame __instance, CrystalSphereCell clickedCell)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out _))
        {
            hooks.Log("minigame_click", w => CaptureEvents.WriteMinigameClick(w, __instance, clickedCell));
        }
    }

    // 发奖励之前交出一个时点（LockstepRecord.BeforeMinigameRewards）：最后一下点完之后换的工具在这一刻换。
    private static void MinigameRewardsPrefix(List<CrystalSphereItem> revealed)
    {
        LockstepHooks? hooks = _current;
        if (hooks != null && hooks.Active(out _))
        {
            hooks._anchor(LockstepRecord.BeforeMinigameRewards);
            hooks.Log("minigame_rewards", w => CaptureEvents.WriteMinigameRewards(w, revealed));
        }
    }

    private static void WriteLocalPlayerOptions(Utf8JsonWriter w, RunState run)
    {
        Player? me = MegaCrit.Sts2.Core.Context.LocalContext.GetMe(run);
        if (me != null)
        {
            w.WritePropertyName("player_options");
            RuleState.WritePlayerOptions(w, me);
        }
    }

    /// <summary>宿主自己的一条事件（开头、消耗了记录里的一个输入、结尾），写在比对输入里，供比对程序对位。</summary>
    public void Note(string kind, Action<Utf8JsonWriter> body)
    {
        Log(kind, body);
    }
}
