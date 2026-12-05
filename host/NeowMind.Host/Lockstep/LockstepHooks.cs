using System.Reflection;
using System.Text.Json;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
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

    /// <param name="log">宿主一侧的比对输入写到哪里；null 时不采，只交出时点。</param>
    /// <param name="anchor">每个能与记录对上的时点的键。</param>
    public static LockstepHooks Install(CaptureLog? log, Action<string> anchor)
    {
        LockstepHooks hooks = new(log, anchor);
        _current = hooks;
        Harmony harmony = new("neowmind.host.lockstep");
        Patch(harmony, typeof(ChecksumTracker), nameof(ChecksumTracker.GenerateChecksum), [typeof(string), typeof(GameAction)], nameof(ChecksumPrefix));
        Patch(harmony, typeof(SaveManager), nameof(SaveManager.SaveRun), [typeof(AbstractRoom), typeof(bool)], nameof(SaveRunPrefix));
        Patch(harmony, typeof(EventSynchronizer), nameof(EventSynchronizer.ChooseLocalOption), [typeof(int)], nameof(EventOptionPrefix));
        Patch(harmony, typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.BeginRewardsSet), [typeof(RewardsSet)], nameof(RewardsOfferedPrefix));
        Patch(harmony, typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.SelectLocalReward), [typeof(Reward)], nameof(RewardSelectPrefix));
        Patch(harmony, typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.SkipLocalRewardsSet), [], nameof(RewardSkipPrefix));
        HarmonyMethod choiceRequest = new(typeof(LockstepHooks), nameof(ChoiceRequestPrefix));
        foreach (MethodInfo method in typeof(CardSelectCmd).GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly))
        {
            if (method.Name.StartsWith("From", StringComparison.Ordinal))
            {
                harmony.Patch(method, prefix: choiceRequest);
            }
        }
        RunManager.Instance.RunStarted += hooks.OnRunStarted;
        return hooks;
    }

    /// <summary>这一局停下了：之后游戏里发生的事不采、不交出。</summary>
    public void Stop()
    {
        _stopped = true;
    }

    private static void Patch(Harmony harmony, Type type, string name, Type[] parameters, string prefix)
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

    private static void ChecksumPrefix(ChecksumTracker __instance, string context, GameAction? action)
    {
        LockstepHooks? hooks = _current;
        if (hooks == null || !hooks.Active(out RunState? run))
        {
            return;
        }
        uint id = hooks._checksums++;
        if (hooks._log != null)
        {
            NetFullCombatState state = NetFullCombatState.FromRun(run, action);
            uint checksum = __instance.GenerateChecksum(state);
            hooks.Log("capture", w => CaptureEvents.WriteCapture(
                w, run, point => CaptureEvents.WriteChecksumPoint(point, context, id, checksum, state), state, preFinishedRoom: null, forceRunSave: false));
        }
        hooks._anchor(LockstepRecord.AnchorKey("checksum", id));
    }

    private static void SaveRunPrefix(AbstractRoom? preFinishedRoom)
    {
        LockstepHooks? hooks = _current;
        if (hooks == null || !hooks.Active(out RunState? run) || !RunManager.Instance.IsInProgress)
        {
            return;
        }
        long index = hooks._saves++;
        hooks.Log("capture", w => CaptureEvents.WriteCapture(
            w, run, point => CaptureEvents.WriteSavePoint(point, preFinishedRoom), NetFullCombatState.FromRun(run, null), preFinishedRoom, forceRunSave: true));
        hooks._anchor(LockstepRecord.AnchorKey("save", index));
    }

    private void OnActionFinishing(GameAction action)
    {
        if (!Active(out RunState? run) || !CombatManager.Instance.IsInProgress || !CaptureEvents.IsBoundaryAction(action))
        {
            return;
        }
        Log("capture", w => CaptureEvents.WriteCapture(
            w, run, point => CaptureEvents.WriteBoundaryPoint(point, action), NetFullCombatState.FromRun(run, action), preFinishedRoom: null, forceRunSave: false));
        _anchor(LockstepRecord.AnchorKey("boundary", action.Id ?? 0));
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

    // 地图上此刻能走到的点：宿主没有地图界面，问游戏走地图用的同一个函数。实机一侧另带界面节点的类型。
    private static void WriteMapOptions(Utf8JsonWriter w, RunState run)
    {
        w.WriteStartArray();
        if (run.CurrentMapPoint is { } current)
        {
            foreach (MapPoint point in MapTravel.GetTravelablePointsFrom(run, current).OrderBy(static p => p.coord.row).ThenBy(static p => p.coord.col))
            {
                w.WriteStartObject();
                w.WritePropertyName("coord");
                CaptureEvents.WriteCoord(w, point.coord);
                w.WriteString("point_type", point.PointType.ToString());
                w.WriteEndObject();
            }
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
