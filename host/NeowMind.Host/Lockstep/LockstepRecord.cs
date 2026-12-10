using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

namespace NeowMind.Host.Lockstep;

/// <summary>记录里玩家的一个输入是哪一种。</summary>
internal enum InputKind
{
    /// <summary>排进动作队列的动作：出牌、结束回合、用药水、丢药水、投票选地图点。</summary>
    QueuedAction,

    /// <summary>选事件选项。</summary>
    EventOption,

    /// <summary>一次选牌或选牌奖励的结果。</summary>
    Choice,

    /// <summary>领一组奖励里的一项。</summary>
    RewardSelect,

    /// <summary>跳过一组奖励。</summary>
    RewardSkip,

    /// <summary>Crystal Sphere 小游戏里点一格（带着点的那一刻用的工具）。</summary>
    MinigameClick,

    /// <summary>Crystal Sphere 小游戏里换一次工具。</summary>
    MinigameTool,

    /// <summary>选休息点的一项。</summary>
    RestOption,

    /// <summary>宝箱里拿一件遗物，或者跳过。</summary>
    TreasurePick,

    /// <summary>打完这一幕的 Boss 之后准备进下一幕（终结奖励上的"继续"）。</summary>
    ActReady,

    /// <summary>在商店买一件（含删牌服务）。</summary>
    MerchantPurchase,
}

/// <summary>对拍记录里玩家的一个输入。</summary>
internal sealed class RecordedInput
{
    public required long Seq { get; init; }

    /// <summary>事件种类，例如 <c>action_enqueued</c>、<c>event_option</c>。</summary>
    public required string EventKind { get; init; }

    public required InputKind Kind { get; init; }

    public required JsonObject Event { get; init; }

    /// <summary>排进队列的动作：类型名。</summary>
    public string? ActionType { get; init; }

    /// <summary>排进队列的动作：游戏用于联机的动作形式。</summary>
    public JsonObject? NetAction { get; init; }

    /// <summary>
    /// 排进队列的动作：记录方排它进去时如果还有动作没执行完，这里是它之前最后一个宿主也会产生的事件的键
    /// （见 <see cref="LockstepRecord.AnchorKey" />），宿主走到同一个事件时就把它排进去；游戏空闲时排进去的是 null，宿主在决策点上走。
    /// 出牌阶段之外点的药水是某个比对点采集之前的那一刻（<see cref="LockstepRecord.BeforeKey" />）。
    /// </summary>
    public string? Anchor { get; init; }

    /// <summary>选牌：发起这次选牌的方法名（最近一个 <c>choice_request</c>）；选牌奖励没有。</summary>
    public string? ChoiceMethod { get; init; }

    public string Describe() => ActionType == null ? $"第 {Seq} 号事件（{EventKind}）" : $"第 {Seq} 号事件（{EventKind} {ActionType}）";
}

/// <summary>
/// 一份对拍记录：记录 mod 写下的事件流和开局时档案的副本。宿主只读其中重走要用的部分：
/// 游戏身份、开局参数、档案、玩家的各个输入。比对由比对程序做。
/// </summary>
internal sealed class LockstepRecord
{
    public const string EventsFile = "events.jsonl.gz";
    public const string ProfileCopyDir = "profile_at_launch";

    /// <summary>档案副本里账号目录的前缀；去掉它就是宿主存储里的路径。</summary>
    private const string AccountPrefix = "default/1/";

    private LockstepRecord()
    {
    }

    public required string GameVersion { get; init; }

    public required string MainAssemblySha256 { get; init; }

    public required string Seed { get; init; }

    public required int Ascension { get; init; }

    public required string Character { get; init; }

    /// <summary>开局时的档案：宿主存储里的相对路径到内容。</summary>
    public required SortedDictionary<string, string> ProfileFiles { get; init; }

    /// <summary>档案各文件的 SHA-256，路径同 <see cref="ProfileFiles" />。</summary>
    public required SortedDictionary<string, string> ProfileSha256 { get; init; }

    /// <summary>第 0 局里序号小于截止序号的输入，按发生的先后。</summary>
    public required IReadOnlyList<RecordedInput> Inputs { get; init; }

    /// <summary>读过的文件：事件流和档案副本的各个文件。重走的输出不能写到它们上面。</summary>
    public required IReadOnlyList<string> Files { get; init; }

    /// <summary>
    /// 读一份对拍记录。
    /// </summary>
    /// <param name="recordDir">记录 mod 的输出目录（里面有 <c>events.jsonl.gz</c> 和 <c>profile_at_launch/</c>）。</param>
    /// <param name="untilSeq">只取序号小于它的输入：比对程序按有效范围（调试命令、退到主菜单之前）给。</param>
    public static LockstepRecord Load(string recordDir, long untilSeq)
    {
        List<JsonObject> events = ReadEvents(Path.Combine(recordDir, EventsFile));
        JsonObject launch = events.FirstOrDefault(e => Kind(e) == "launch")
            ?? throw Refuse("记录里没有 launch 事件。");
        JsonObject started = events.FirstOrDefault(e => Kind(e) == "run_started" && Run(e) == 0)
            ?? throw Refuse("记录里第 0 局没有开局（run_started）。");
        if (started["from_save"]?.GetValue<bool>() != false)
        {
            throw Refuse("记录里第 0 局是从存档继续的，不比。");
        }

        JsonObject game = launch["game"]!.AsObject();
        string version = game["version"]!.GetValue<string>();
        string assembly = game["main_assembly_sha256"]!.GetValue<string>();
        if (version != GameIdentity.Version || assembly != GameIdentity.MainAssemblySha256)
        {
            throw Refuse(
                "记录与宿主加载的不是同一份游戏，拒绝比。\n"
                + $"  游戏版本 记录 {version}，宿主 {GameIdentity.Version}\n"
                + $"  主程序集 SHA-256 记录 {assembly}，宿主 {GameIdentity.MainAssemblySha256}");
        }

        (SortedDictionary<string, string> profile, SortedDictionary<string, string> profileSha) = ReadProfile(recordDir, launch);
        return new LockstepRecord
        {
            GameVersion = version,
            MainAssemblySha256 = assembly,
            Seed = started["seed"]!.GetValue<string>(),
            Ascension = started["ascension"]!.GetValue<int>(),
            Character = started["character"]!.GetValue<string>(),
            ProfileFiles = profile,
            ProfileSha256 = profileSha,
            Inputs = CollectInputs(events, untilSeq),
            Files = [Path.Combine(recordDir, EventsFile), .. profile.Keys.Select(relative => Path.Combine(recordDir, ProfileCopyDir, AccountPrefix + relative))],
        };
    }

    /// <summary>
    /// 能在两边对上的事件的键。宿主的挂钩在同样的时点产生同样的键（<see cref="LockstepHooks" />）。
    /// </summary>
    public static string AnchorKey(string kind, long id) => $"{kind}:{id}";

    /// <summary>比对点采集之前的那一刻（比对点的键见 <see cref="AnchorKey" />）。</summary>
    public static string BeforeKey(string captureKey) => $"before {captureKey}";

    /// <summary>Crystal Sphere 小游戏发奖励（<c>minigame_rewards</c>）之前的那一刻。</summary>
    public static readonly string BeforeMinigameRewards = BeforeKey("minigame_rewards");

    // 玩家驱动、但由游戏在玩家的一次选择里自己排进队列的动作：投票选点之后的移动、宝箱里拿遗物之后的 PickRelicAction
    // （PickRelicLocally 排的）、准备进下一幕之后的投票（SetLocalPlayerReady 排的）。它们不是输入：宿主走那次选择时游戏照样排它们。
    private static readonly HashSet<string> EnqueuedByGame = ["MoveToMapCoordAction", "PickRelicAction", "VoteToMoveToNextActAction"];

    // 玩家的输入，以及排进队列的动作是不是在游戏忙着的时候排进去的。
    private static List<RecordedInput> CollectInputs(List<JsonObject> events, long untilSeq)
    {
        var inputs = new List<RecordedInput>();
        // 已排进队列、还没执行完的动作。战斗里每个比对时点按那一刻的队列重新取，被取消的动作不会一直留着。
        var pending = new HashSet<long>();
        string? lastAnchor = null;
        string? choiceMethod = null;
        int saves = 0;
        // 上一个输入之后的比对点（键和事件）。出牌阶段之外点的药水不清空它（见 QueuedBefore）。
        var capturesSinceInput = new List<(string Key, JsonObject Event)>();
        foreach (JsonObject e in events)
        {
            long seq = e["seq"]!.GetValue<long>();
            if (Run(e) != 0 || seq >= untilSeq)
            {
                continue;
            }
            string kind = Kind(e);
            int inputsBefore = inputs.Count;
            bool queuedEarly = false;
            switch (kind)
            {
                case "action_enqueued":
                {
                    JsonObject action = e["action"]!.AsObject();
                    long id = action["id"]!.GetValue<long>();
                    string type = action["type"]!.GetValue<string>();
                    if (action["player_driven"]!.GetValue<bool>() && !EnqueuedByGame.Contains(type))
                    {
                        string? queuedBefore = type == "UsePotionAction" ? QueuedBefore(capturesSinceInput, action) : null;
                        queuedEarly = queuedBefore != null;
                        inputs.Add(new RecordedInput
                        {
                            Seq = seq,
                            EventKind = kind,
                            Kind = InputKind.QueuedAction,
                            Event = e,
                            ActionType = type,
                            NetAction = action["net_action"]?.AsObject(),
                            Anchor = queuedBefore != null ? BeforeKey(queuedBefore) : pending.Count > 0 ? lastAnchor : null,
                        });
                    }
                    pending.Add(id);
                    lastAnchor = AnchorKey("enqueued", id);
                    break;
                }
                case "decision":
                    lastAnchor = AnchorKey("started", e["action"]!["id"]!.GetValue<long>());
                    break;
                case "action_resumed":
                    lastAnchor = AnchorKey("resumed", e["action"]!["id"]!.GetValue<long>());
                    break;
                case "action_executed":
                {
                    long id = e["action"]!["id"]!.GetValue<long>();
                    pending.Remove(id);
                    lastAnchor = AnchorKey("executed", id);
                    break;
                }
                case "capture":
                {
                    JsonObject point = e["point"]!.AsObject();
                    lastAnchor = point["source"]!.GetValue<string>() switch
                    {
                        "checksum" => AnchorKey("checksum", point["checksum_id"]!.GetValue<long>()),
                        "action_boundary" => AnchorKey("boundary", point["action_id"]!.GetValue<long>()),
                        _ => AnchorKey("save", saves++),
                    };
                    if (e["extra"]?["action_queues"] is JsonObject queues)
                    {
                        pending = PendingIn(queues);
                    }
                    capturesSinceInput.Add((lastAnchor, e));
                    break;
                }
                case "choice_request":
                    choiceMethod = e["method"]!.GetValue<string>();
                    break;
                case "event_option":
                    inputs.Add(new RecordedInput { Seq = seq, EventKind = kind, Kind = InputKind.EventOption, Event = e });
                    break;
                case "choice_result":
                    inputs.Add(new RecordedInput { Seq = seq, EventKind = kind, Kind = InputKind.Choice, Event = e, ChoiceMethod = choiceMethod });
                    choiceMethod = null;
                    break;
                case "reward_select":
                    inputs.Add(new RecordedInput { Seq = seq, EventKind = kind, Kind = InputKind.RewardSelect, Event = e });
                    break;
                case "reward_skip":
                    inputs.Add(new RecordedInput { Seq = seq, EventKind = kind, Kind = InputKind.RewardSkip, Event = e });
                    break;
                case "minigame_click":
                    inputs.Add(new RecordedInput { Seq = seq, EventKind = kind, Kind = InputKind.MinigameClick, Event = e });
                    break;
                case "minigame_tool":
                    inputs.Add(new RecordedInput { Seq = seq, EventKind = kind, Kind = InputKind.MinigameTool, Event = e });
                    break;
                case "rest_option":
                    inputs.Add(new RecordedInput { Seq = seq, EventKind = kind, Kind = InputKind.RestOption, Event = e });
                    break;
                case "treasure_pick":
                    inputs.Add(new RecordedInput { Seq = seq, EventKind = kind, Kind = InputKind.TreasurePick, Event = e });
                    break;
                case "act_ready":
                    inputs.Add(new RecordedInput { Seq = seq, EventKind = kind, Kind = InputKind.ActReady, Event = e });
                    break;
                case "merchant_purchase":
                    // 遗物替玩家买下的（LordsParasol 进店就把货架买空，不花金币）不是输入：宿主进同一家店时游戏照样买，
                    // 买的每一件仍是比对点。之后它要玩家选一张牌删，那次选牌的结果照旧是输入。
                    if (e["ignore_cost"]?.GetValue<bool>() != true)
                    {
                        inputs.Add(new RecordedInput { Seq = seq, EventKind = kind, Kind = InputKind.MerchantPurchase, Event = e });
                    }
                    break;
                // 商店删牌开始选牌（merchant_card_removal）是买删牌服务的一部分，不是另一个输入。
            }
            if (inputs.Count != inputsBefore && !queuedEarly)
            {
                capturesSinceInput.Clear();
            }
        }
        return inputs;
    }

    // 战斗中出牌阶段开始之前（每回合开始结算、发牌的那一段）点的药水：游戏当场把药水标成"已排队"，动作却要等到出牌阶段才排进队列。
    // 记录只记下排进队列的那一刻。药水从点下到排进队列一直显示已排队，所以点下的时刻在这格药水最后一段一直显示已排队的
    // 比对点里第一个之前、再前一个比对点之后；宿主在采集那个比对点之前点它，两边在每个比对点上看到的都一样。
    // 返回那个比对点的键；排进队列之前最后一个比对点上这格药水没显示已排队（出牌阶段里点的）时是 null。
    // 连点的几瓶在出牌阶段开始时按点下的先后接连排进队列，每一瓶点下的时刻都在它们之前最后一个别的输入之后，
    // 所以这样的药水不清空比对点列表，后面几瓶各自在同一份列表里找。
    private static string? QueuedBefore(List<(string Key, JsonObject Event)> captures, JsonObject action)
    {
        if (action["net_action"]?["potionIndex"] is not JsonValue slot)
        {
            return null;
        }
        int index = slot.GetValue<int>();
        string? first = null;
        for (int i = captures.Count - 1; i >= 0; i--)
        {
            if (captures[i].Event["extra"]?["players"]?[0]?["potion_slots"]?[index]?["IsQueued"] is not JsonValue queued || !queued.GetValue<bool>())
            {
                break;
            }
            first = captures[i].Key;
        }
        return first;
    }

    // 队列里还没执行完的动作。正在执行、执行到最后一刻的动作状态已是 Finished。
    private static HashSet<long> PendingIn(JsonObject queues)
    {
        var pending = new HashSet<long>();
        foreach (JsonNode? queue in queues["_actionQueues"]?.AsArray() ?? [])
        {
            foreach (JsonNode? action in queue?["actions"]?.AsArray() ?? [])
            {
                string? state = action?["State"]?.GetValue<string>();
                if (action?["Id"] is JsonValue id && state is not ("Finished" or "Canceled"))
                {
                    pending.Add(id.GetValue<long>());
                }
            }
        }
        return pending;
    }

    private static (SortedDictionary<string, string> Files, SortedDictionary<string, string> Sha256) ReadProfile(string recordDir, JsonObject launch)
    {
        var files = new SortedDictionary<string, string>(StringComparer.Ordinal);
        var hashes = new SortedDictionary<string, string>(StringComparer.Ordinal);
        foreach (JsonNode? entry in launch["profile_copy"]!.AsArray())
        {
            string path = entry!["path"]!.GetValue<string>();
            string expected = entry["sha256"]!.GetValue<string>();
            if (!path.StartsWith(AccountPrefix, StringComparison.Ordinal))
            {
                throw Refuse($"档案副本里有账号目录之外的文件 {path}。");
            }
            string file = Path.Combine(recordDir, ProfileCopyDir, path);
            if (!File.Exists(file))
            {
                throw Refuse($"档案副本缺文件 {path}。");
            }
            byte[] bytes = File.ReadAllBytes(file);
            string actual = Convert.ToHexStringLower(SHA256.HashData(bytes));
            if (actual != expected)
            {
                throw Refuse($"档案副本 {path} 的 SHA-256 是 {actual}，记录里写的是 {expected}。");
            }
            string relative = path[AccountPrefix.Length..];
            files[relative] = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true).GetString(bytes);
            hashes[relative] = actual;
        }
        if (files.Count == 0)
        {
            throw Refuse("记录里没有开局时的档案。");
        }
        return (files, hashes);
    }

    /// <summary>
    /// 读事件流。记录 mod 每行刷新一次、从不写 gzip 的结尾，所以读到最后一个刷新点为止；
    /// 不完整的最后一行（游戏在写的时候被关掉）不要。
    /// </summary>
    private static List<JsonObject> ReadEvents(string path)
    {
        using var buffer = new MemoryStream();
        using (FileStream file = File.OpenRead(path))
        using (var gzip = new GZipStream(file, CompressionMode.Decompress))
        {
            byte[] chunk = new byte[1 << 16];
            try
            {
                int read;
                while ((read = gzip.Read(chunk, 0, chunk.Length)) > 0)
                {
                    buffer.Write(chunk, 0, read);
                }
            }
            catch (Exception e) when (e is InvalidDataException or EndOfStreamException)
            {
                // 没有 gzip 结尾：已解出的内容都在 buffer 里。
            }
        }
        var events = new List<JsonObject>();
        ReadOnlySpan<byte> text = buffer.GetBuffer().AsSpan(0, (int)buffer.Length);
        while (text.IndexOf((byte)'\n') is int end and >= 0)
        {
            events.Add(JsonNode.Parse(text[..end])!.AsObject());
            text = text[(end + 1)..];
        }
        return events;
    }

    private static string Kind(JsonObject e) => e["kind"]!.GetValue<string>();

    private static long Run(JsonObject e) => e["run"]?.GetValue<long>() ?? -1;

    private static HostFailure Refuse(string message) => new(ExitCode.LockstepRecord, message);
}
