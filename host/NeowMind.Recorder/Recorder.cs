using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Debug;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Runs;
using NeowMind.Recorder.Capture;
using FileAccess = System.IO.FileAccess;

namespace NeowMind.Recorder;

/// <summary>
/// 一次启动的记录：开一个事件流，订阅游戏的事件，给 <see cref="Patches" /> 里的只读挂钩写事件。
/// </summary>
/// <remarks>
/// 所有处理器都只读游戏状态。处理器里抛出的异常就地接住，记成 <c>recorder_error</c> 事件，不传回游戏。
/// </remarks>
internal sealed class Recorder
{
    public const string Tag = "[NeowMindRecorder]";

    private readonly RecordWriter _out;
    private readonly string _userDataDir;
    private RunState? _run;
    private int _runIndex = -1;
    private bool _nextRunFromSave;
    private int _replayCopies;

    private Recorder(RecordWriter output, string userDataDir)
    {
        _out = output;
        _userDataDir = userDataDir;
    }

    public static Recorder? Current { get; private set; }

    /// <summary>开始记录：写启动事件（含档案的完整副本），订阅开局事件，装上挂钩。</summary>
    public static void Start(string recordDir)
    {
        string userDataDir = OS.GetUserDataDir();
        var recorder = new Recorder(new RecordWriter(recordDir), userDataDir);
        Current = recorder;
        List<Patches.Result> patches = Patches.Apply(new Harmony("NeowMindRecorder"));
        recorder.WriteLaunch(patches);
        RunManager.Instance.RunStarted += state => Hook("run_started", r => r.OnRunStarted(state));
        Log.Info($"{Tag} 记录写到 {recordDir}");
    }

    /// <summary>在记录开着时执行 <paramref name="body" />，异常记成事件，不往外抛。</summary>
    public static void Hook(string where, Action<Recorder> body)
    {
        Recorder? recorder = Current;
        if (recorder == null)
        {
            return;
        }
        try
        {
            body(recorder);
        }
        catch (Exception e)
        {
            recorder.WriteError(where, e);
        }
    }

    public RunState? Run => _run;

    public void Write(string kind, Action<Utf8JsonWriter> body)
    {
        _out.Write(kind, w =>
        {
            w.WriteNumber("run", _runIndex);
            body(w);
        });
    }

    private void WriteError(string where, Exception error)
    {
        Log.Warn($"{Tag} {where} 出错：{error}");
        try
        {
            Write("recorder_error", w =>
            {
                w.WriteString("where", where);
                w.WriteString("error", error.ToString());
            });
        }
        catch (Exception writeError)
        {
            Log.Warn($"{Tag} 没能把这个错误记进事件流：{writeError}");
        }
    }

    // ---------- 启动和开局 ----------

    private void WriteLaunch(List<Patches.Result> patches)
    {
        string sts2Path = typeof(RunManager).Assembly.Location;
        List<CopiedFile> profile = CopyProfile();
        Write("launch", w =>
        {
            w.WriteString("recorder_version", typeof(Recorder).Assembly.GetName().Version?.ToString());
            WriteGameIdentity(w, sts2Path);
            w.WriteString("user_data_dir", _userDataDir);
            w.WritePropertyName("cmdline");
            w.WriteStartArray();
            foreach (string arg in OS.GetCmdlineArgs())
            {
                w.WriteStringValue(arg);
            }
            w.WriteEndArray();
            w.WritePropertyName("profile_copy");
            WriteFiles(w, profile);
            w.WritePropertyName("patches");
            w.WriteStartArray();
            foreach (Patches.Result patch in patches)
            {
                w.WriteStartObject();
                w.WriteString("target", patch.Target);
                w.WriteString("error", patch.Error);
                w.WriteEndObject();
            }
            w.WriteEndArray();
        });
    }

    private static void WriteGameIdentity(Utf8JsonWriter w, string sts2Path)
    {
        ReleaseInfo? release = ReleaseInfoManager.Instance.ReleaseInfo;
        w.WritePropertyName("game");
        w.WriteStartObject();
        w.WriteString("version", release?.Version);
        w.WriteString("commit", release?.Commit);
        w.WriteString("branch", release?.Branch);
        w.WriteString("date", release?.Date.ToString("O"));
        w.WritePropertyName("release_main_assembly_hash");
        if (release != null)
        {
            w.WriteNumberValue(release.MainAssemblyHash);
        }
        else
        {
            w.WriteNullValue();
        }
        w.WriteString("main_assembly_path", sts2Path);
        w.WriteString("main_assembly_sha256", Sha256(sts2Path));
        w.WriteEndObject();
    }

    // 启动时把用户数据目录里平台无关的那一份账号数据（default/）整份拷进记录，即这次启动开局时的档案。
    // 一次启动只打一局，所以它就是这一局开局时的档案。
    private List<CopiedFile> CopyProfile()
    {
        var copied = new List<CopiedFile>();
        string source = Path.Combine(_userDataDir, "default");
        string target = Path.Combine(_out.Directory, "profile_at_launch");
        if (!Directory.Exists(source))
        {
            return copied;
        }
        foreach (string file in Directory.EnumerateFiles(source, "*", SearchOption.AllDirectories).Order(StringComparer.Ordinal))
        {
            string relative = Path.GetRelativePath(_userDataDir, file).Replace('\\', '/');
            string destination = Path.Combine(target, relative);
            Directory.CreateDirectory(Path.GetDirectoryName(destination)!);
            File.Copy(file, destination, overwrite: false);
            copied.Add(new CopiedFile(relative, Sha256(destination), new FileInfo(destination).Length));
        }
        return copied;
    }

    private void OnRunStarted(RunState state)
    {
        _run = state;
        _runIndex++;
        RunManager manager = RunManager.Instance;
        manager.ChecksumTracker.ChecksumGenerated += (data, context, fullState) => Hook("checksum", r => r.OnChecksum(data, context, fullState));
        manager.ActionQueueSet.ActionEnqueued += action => Hook("action_enqueued", r => r.OnActionEnqueued(action));
        manager.ActionExecutor.BeforeActionExecuted += action => Hook("decision", r => r.OnBeforeActionExecuted(action));
        manager.ActionExecutor.JustBeforeActionFinishedExecuting += action => Hook("action_boundary", r => r.OnActionFinishing(action));
        manager.ActionExecutor.AfterActionExecuted += action => Hook("action_executed", r => r.OnActionExecuted(action));
        manager.PlayerChoiceSynchronizer.PlayerChoiceReceived += (player, choiceId, result) => Hook("choice_result", r => r.OnChoiceResult(player, choiceId, result));

        bool fromSave = _nextRunFromSave;
        _nextRunFromSave = false;
        string sts2Path = typeof(RunManager).Assembly.Location;
        Write("run_started", w =>
        {
            w.WriteBoolean("from_save", fromSave);
            WriteGameIdentity(w, sts2Path);
            w.WritePropertyName("mods");
            w.WriteStartArray();
            foreach (Mod mod in ModManager.Mods)
            {
                w.WriteStartObject();
                w.WriteString("id", mod.manifest?.id);
                w.WriteString("name", mod.manifest?.name);
                w.WriteString("version", mod.manifest?.version);
                w.WriteString("source", mod.modSource.ToString());
                w.WriteString("state", mod.state.ToString());
                w.WriteString("path", mod.path);
                w.WriteEndObject();
            }
            w.WriteEndArray();
            w.WritePropertyName("loaded_mods");
            w.WriteStartArray();
            foreach (Mod mod in ModManager.GetLoadedMods())
            {
                w.WriteStringValue(mod.manifest?.id);
            }
            w.WriteEndArray();
            w.WriteString("seed", state.Rng.StringSeed);
            w.WriteNumber("seed_value", state.Rng.Seed);
            w.WriteString("character", state.Players[0].Character.Id.ToString());
            w.WriteNumber("ascension", state.AscensionLevel);
            w.WriteString("game_mode", state.GameMode.ToString());
            w.WritePropertyName("modifiers");
            w.WriteStartArray();
            foreach (ModifierModel modifier in state.Modifiers)
            {
                w.WriteStringValue(modifier.Id.ToString());
            }
            w.WriteEndArray();
            w.WritePropertyName("players");
            w.WriteStartArray();
            foreach (Player player in state.Players)
            {
                w.WriteStartObject();
                w.WriteNumber("net_id", player.NetId);
                w.WriteString("character", player.Character.Id.ToString());
                w.WriteEndObject();
            }
            w.WriteEndArray();
            w.WriteString("platform", manager.NetService.Platform.ToString());
            // 开局这一刻用户数据目录里档案各文件的哈希，与启动时拷下的副本对照，看开局前游戏有没有改写档案。
            w.WritePropertyName("profile_files_now");
            WriteFiles(w, HashProfileFiles());
        });
    }

    private List<CopiedFile> HashProfileFiles()
    {
        var files = new List<CopiedFile>();
        string source = Path.Combine(_userDataDir, "default");
        if (!Directory.Exists(source))
        {
            return files;
        }
        foreach (string file in Directory.EnumerateFiles(source, "*", SearchOption.AllDirectories).Order(StringComparer.Ordinal))
        {
            files.Add(new CopiedFile(Path.GetRelativePath(_userDataDir, file).Replace('\\', '/'), Sha256(file), new FileInfo(file).Length));
        }
        return files;
    }

    public void MarkNextRunFromSave()
    {
        _nextRunFromSave = true;
    }

    // ---------- 比对时点 ----------

    private void OnChecksum(NetChecksumData data, string context, NetFullCombatState fullState)
    {
        WriteCapture(
            point =>
            {
                point.WriteString("source", "checksum");
                point.WriteString("context", context);
                point.WriteNumber("checksum_id", data.id);
                point.WriteNumber("checksum", data.checksum);
                WriteNullableNumber(point, "action_id", fullState.lastExecutedActionId);
                WriteNullableNumber(point, "hook_id", fullState.lastExecutedHookId);
            },
            fullState,
            preFinishedRoom: null);
    }

    // 游戏不给"结束玩家回合"和"准备进入敌方回合"两个动作发逐动作校验，这两个点自己采。
    private void OnActionFinishing(GameAction action)
    {
        if (_run == null || !CombatManager.Instance.IsInProgress || action is not (EndPlayerTurnAction or ReadyToBeginEnemyTurnAction))
        {
            return;
        }
        WriteCapture(
            point =>
            {
                point.WriteString("source", "action_boundary");
                point.WriteString("context", action.GetType().Name);
                WriteNullableNumber(point, "action_id", action.Id);
                point.WriteString("action_type", action.GetType().Name);
            },
            NetFullCombatState.FromRun(_run, action),
            preFinishedRoom: null);
    }

    /// <summary>游戏存档的那一刻（进地图点、战斗胜利后、事件房）：采存档原文和其余状态。</summary>
    public void OnSaveRun(MegaCrit.Sts2.Core.Rooms.AbstractRoom? preFinishedRoom)
    {
        if (_run == null || !RunManager.Instance.IsInProgress)
        {
            return;
        }
        WriteCapture(
            point =>
            {
                point.WriteString("source", "save_run");
                point.WriteString("pre_finished_room", preFinishedRoom?.GetType().Name);
            },
            NetFullCombatState.FromRun(_run, null),
            preFinishedRoom,
            forceRunSave: true);
    }

    private void WriteCapture(Action<Utf8JsonWriter> point, NetFullCombatState netState, MegaCrit.Sts2.Core.Rooms.AbstractRoom? preFinishedRoom, bool forceRunSave = false)
    {
        RunState run = _run ?? throw new InvalidOperationException("比对时点出现在开局之前。");
        bool inCombat = CombatManager.Instance.IsInProgress;
        Write("capture", w =>
        {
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
        });
    }

    private static void WriteLocation(Utf8JsonWriter w, RunState run)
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

    // ---------- 动作和决策 ----------

    private void OnActionEnqueued(GameAction action)
    {
        Write("action_enqueued", w =>
        {
            w.WriteBoolean("in_combat", CombatManager.Instance.IsInProgress);
            w.WritePropertyName("action");
            WriteAction(w, action, full: true);
        });
    }

    // 玩家的一个决策：玩家驱动的动作开始执行前，即它前面的动作都已执行完、轮到它的时刻，对应宿主的决策点。此刻记下可选项。
    // 不算决策的两种：玩家投票选地图点后游戏自动排进来的移动；选牌暂停之后恢复执行的动作（单独记成 action_resumed）。
    private void OnBeforeActionExecuted(GameAction action)
    {
        if (!ActionQueueSet.IsGameActionPlayerDriven(action) || action is MoveToMapCoordAction)
        {
            return;
        }
        if (action.State == GameActionState.ReadyToResumeExecuting)
        {
            Write("action_resumed", w =>
            {
                w.WriteBoolean("in_combat", CombatManager.Instance.IsInProgress);
                w.WritePropertyName("action");
                WriteAction(w, action, full: false);
            });
            return;
        }
        RunState? run = _run;
        Write("decision", w =>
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
                WriteMapOptions(w);
            }
            if (action is PickRelicAction)
            {
                w.WritePropertyName("relic_options");
                StateDump.Write(w, RunManager.Instance.TreasureRoomRelicSynchronizer.CurrentRelics, expandModels: true);
            }
        });
    }

    /// <summary>不经动作队列的决策（事件、休息点、奖励、宝箱、商店）发生时，本地玩家此刻的可选项（主要是药水）。</summary>
    public void WriteLocalPlayerOptions(Utf8JsonWriter w)
    {
        Player? me = _run == null ? null : MegaCrit.Sts2.Core.Context.LocalContext.GetMe(_run);
        if (me != null)
        {
            w.WritePropertyName("player_options");
            RuleState.WritePlayerOptions(w, me);
        }
    }

    private void OnActionExecuted(GameAction action)
    {
        Write("action_executed", w =>
        {
            w.WriteBoolean("in_combat", CombatManager.Instance.IsInProgress);
            w.WritePropertyName("action");
            WriteAction(w, action, full: false);
        });
    }

    private void OnChoiceResult(Player player, uint choiceId, NetPlayerChoiceResult result)
    {
        Write("choice_result", w =>
        {
            w.WriteNumber("player", player.NetId);
            w.WriteNumber("choice_id", choiceId);
            w.WritePropertyName("result");
            StateDump.Write(w, result);
        });
    }

    private static void WriteAction(Utf8JsonWriter w, GameAction action, bool full)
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

    // 地图上此刻能点的点：读地图界面上各点的状态，即玩家实际能点的那些。
    private static void WriteMapOptions(Utf8JsonWriter w)
    {
        w.WriteStartArray();
        NMapScreen? screen = NMapScreen.Instance;
        if (screen != null)
        {
            var nodes = new List<NMapPoint>();
            if (MapPointDictionary.GetValue(screen) is Dictionary<MapCoord, NMapPoint> dictionary)
            {
                nodes.AddRange(dictionary.Values);
            }
            foreach (FieldInfo field in ExtraMapPointFields)
            {
                if (field.GetValue(screen) is NMapPoint node && !nodes.Contains(node))
                {
                    nodes.Add(node);
                }
            }
            foreach (NMapPoint node in nodes.OrderBy(n => n.Point.coord.row).ThenBy(n => n.Point.coord.col))
            {
                if (node.State != MapPointState.Travelable)
                {
                    continue;
                }
                w.WriteStartObject();
                w.WritePropertyName("coord");
                WriteCoord(w, node.Point.coord);
                w.WriteString("point_type", node.Point.PointType.ToString());
                w.WriteString("node", node.GetType().Name);
                w.WriteEndObject();
            }
        }
        w.WriteEndArray();
    }

    private static readonly FieldInfo MapPointDictionary = AccessTools.Field(typeof(NMapScreen), "_mapPointDictionary");

    private static readonly FieldInfo[] ExtraMapPointFields =
    [
        AccessTools.Field(typeof(NMapScreen), "_startingPointNode"),
        AccessTools.Field(typeof(NMapScreen), "_bossPointNode"),
        AccessTools.Field(typeof(NMapScreen), "_secondBossPointNode"),
    ];

    // ---------- 战斗回放的另存 ----------

    public void CopyCombatReplay(string filePath)
    {
        string source = ProjectSettings.GlobalizePath(filePath);
        string directory = Path.Combine(_out.Directory, "replays");
        Directory.CreateDirectory(directory);
        string copy = Path.Combine(directory, $"combat-{_replayCopies:D3}.mcr");
        _replayCopies++;
        File.Copy(source, copy, overwrite: false);
        Write("combat_replay", w =>
        {
            w.WriteString("source", source);
            w.WriteString("copy", Path.GetRelativePath(_out.Directory, copy).Replace('\\', '/'));
            w.WriteString("sha256", Sha256(copy));
            w.WriteNumber("bytes", new FileInfo(copy).Length);
        });
    }

    // ---------- 小工具 ----------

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

    private static void WriteFiles(Utf8JsonWriter w, List<CopiedFile> files)
    {
        w.WriteStartArray();
        foreach (CopiedFile file in files)
        {
            w.WriteStartObject();
            w.WriteString("path", file.RelativePath);
            w.WriteString("sha256", file.Sha256);
            w.WriteNumber("bytes", file.Bytes);
            w.WriteEndObject();
        }
        w.WriteEndArray();
    }

    private static string Sha256(string path)
    {
        using FileStream stream = new(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        return Convert.ToHexStringLower(SHA256.HashData(stream));
    }

    private readonly record struct CopiedFile(string RelativePath, string Sha256, long Bytes);
}
