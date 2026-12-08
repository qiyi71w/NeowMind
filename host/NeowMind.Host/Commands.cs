using System.Globalization;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
using NeowMind.Host.Engine;
using NeowMind.Host.Game;
using NeowMind.Host.Lockstep;
using NeowMind.Host.Observation;
using NeowMind.Host.Session;
using NeowMind.Protocol;

namespace NeowMind.Host;

/// <summary>命令行。各子命令的说明见设计文档。</summary>
internal static class Commands
{
    private const string RunSavePath = "modded/profile1/saves/current_run.save";

    public static int Run(string gameDir, string[] args)
    {
        if (args.Length == 0)
        {
            throw new HostFailure(ExitCode.Usage, "缺少子命令。");
        }
        Arguments arguments = new(args.AsSpan(1));
        Interventions.Verbose = arguments.Flag("--verbose");
        switch (args[0])
        {
            case "serve":
                return Serve(gameDir, arguments);
            case "replay":
                return Replay(gameDir, arguments);
            case "lockstep":
                return Lockstep(gameDir, arguments);
            case "write-profile":
            {
                string output = arguments.Required("--out");
                arguments.RequireAllUsed();
                GameRuntime runtime = GameRuntime.Start(gameDir, languageOverride: null);
                runtime.Profile.WriteTo(output);
                Console.WriteLine($"{FixedProfile.Name} profile_sha256={FixedProfile.ProgressSha256} manifest_sha256={FixedProfile.ManifestSha256}");
                return 0;
            }
            case "write-tables":
            {
                string output = arguments.Required("--out");
                arguments.RequireAllUsed();
                GameRuntime runtime = GameRuntime.Start(gameDir, languageOverride: null);
                Vocabulary vocabulary = Vocabulary.Build(runtime.Pack);
                ContentTable content = ContentTable.Build(vocabulary);
                Directory.CreateDirectory(output);
                File.WriteAllBytes(Path.Combine(output, "vocabulary.txt"), vocabulary.Bytes);
                File.WriteAllBytes(Path.Combine(output, "content_table.jsonl"), content.Bytes);
                Console.WriteLine(
                    $"vocabulary_size={vocabulary.Size} vocabulary_sha256={Convert.ToHexStringLower(vocabulary.Sha256)} content_table_sha256={Convert.ToHexStringLower(content.Sha256)}");
                return 0;
            }
            case "list-interventions":
            {
                arguments.RequireAllUsed();
                GameRuntime.Start(gameDir, languageOverride: null);
                foreach (string intervention in Interventions.Applied)
                {
                    Console.WriteLine(intervention);
                }
                Console.WriteLine($"换回实机分支的 {RealBranches.Applied.Count} 处：");
                foreach (string branch in RealBranches.Applied)
                {
                    Console.WriteLine($"  {branch}");
                }
                Console.WriteLine($"换成宿主替身的界面入口 {ScreenStandIns.Applied.Count} 个：");
                foreach (string screen in ScreenStandIns.Applied)
                {
                    Console.WriteLine($"  {screen}");
                }
                Console.WriteLine($"改成判空调用的界面表现调用 {NullUiCalls.Applied.Count} 处：");
                foreach (string call in NullUiCalls.Applied)
                {
                    Console.WriteLine($"  {call}");
                }
                Console.WriteLine("动作执行器测试开关那一支的补位 1 处：");
                Console.WriteLine($"  {CanceledActionPop.Description}");
                Console.WriteLine($"引擎函数表共 {EngineTable.SlotCount} 个入口，有真实现的 {EngineTable.ImplementedSlots.Count} 个：");
                foreach (string slot in EngineTable.ImplementedSlots)
                {
                    Console.WriteLine($"  {slot}");
                }
                return 0;
            }
            case "check-start":
                return CheckStart(gameDir, arguments);
            case "check-branch":
            {
                // 核对用：在布置好的局面里走到一处换回实机分支的地方，打印看得到的事实。布置的办法只在这个子命令里。
                string site = arguments.Required("--site");
                arguments.RequireAllUsed();
                return RealBranchChecks.Run(gameDir, site);
            }
            case "check-scenario":
            {
                // 核对用：布置好局面，经和 serve 同一个会话打，打印看得到的事实。布置的办法只在这个子命令里。
                // 给了 --socket 就像 serve 那样连上客户端，每一帧发给它、照它回的动作走。
                string scenario = arguments.Required("--scenario");
                string? traceDir = arguments.Optional("--trace-dir");
                string? socketPath = arguments.Optional("--socket");
                arguments.RequireAllUsed();
                return ScenarioChecks.Run(gameDir, scenario, traceDir, socketPath);
            }
            case "check-permutation":
            {
                // 置换检查：打一批整局，每个决策点打乱抽牌堆、改写随机流之后再编一次观测，必须逐字节相同。全部通过才写通过记录。
                string output = arguments.Required("--out");
                int seedCount = arguments.OptionalInt("--seed-count", 4);
                int batchSeed = arguments.OptionalInt("--batch-seed", 0);
                int stepLimit = arguments.OptionalInt("--step-limit", 20000);
                string ascensionText = arguments.Optional("--ascensions") ?? "0,10";
                string? traceDir = arguments.Optional("--trace-dir");
                arguments.RequireAllUsed();
                int[] ascensions = ascensionText.Split(',').Select(static text =>
                    int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out int value)
                        ? value
                        : throw new HostFailure(ExitCode.Usage, "参数 --ascensions 要是逗号分隔的非负整数。")).ToArray();
                if (seedCount <= 0 || stepLimit <= 0)
                {
                    throw new HostFailure(ExitCode.Usage, "--seed-count 和 --step-limit 要是正数。");
                }
                return PermutationCheck.Run(gameDir, seedCount, batchSeed, ascensions, stepLimit, output, traceDir);
            }
            case "check-engine-fault":
            {
                // 核对用：故意调一个宿主没有实现的、有返回值的引擎方法。进程应当在这里以错误退出，走不到下一行。
                arguments.RequireAllUsed();
                GameRuntime.Start(gameDir, languageOverride: null);
                string name = Godot.OS.GetName();
                throw new HostFailure(ExitCode.Unexpected, $"没有实现的引擎方法返回了值：{name}");
            }
            default:
                throw new HostFailure(ExitCode.Usage, $"不认识的子命令 {args[0]}。");
        }
    }

    // 连到客户端监听的套接字，握手，然后一局接一局地打，直到客户端关掉连接。
    private static int Serve(string gameDir, Arguments arguments)
    {
        string socketPath = arguments.Required("--socket");
        string? recordDir = arguments.Optional("--record-dir");
        string? lockstepDir = arguments.Optional("--lockstep-dir");
        string? stateDir = arguments.Optional("--state-dir");
        string? traceDir = arguments.Optional("--trace-dir");
        string? language = arguments.Optional("--language");
        string? ledgerPath = arguments.Optional("--ledger");
        int entityLimit = arguments.OptionalInt("--entity-limit", Wire.DefaultEntityLimit);
        int candidateLimit = arguments.OptionalInt("--candidate-limit", Wire.DefaultCandidateLimit);
        arguments.RequireAllUsed();

        // 计步账本一次启动一个文件：已经在的文件不接着写。
        StepLedger? ledger;
        try
        {
            ledger = ledgerPath == null ? null : new StepLedger(ledgerPath);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            throw new HostFailure(ExitCode.Usage, $"建不了计步账本 {ledgerPath}：{exception.Message}");
        }
        using StepLedger? ledgerScope = ledger;

        GameRuntime runtime = GameRuntime.Start(gameDir, language);
        Vocabulary vocabulary = Vocabulary.Build(runtime.Pack);
        ContentTable content = ContentTable.Build(vocabulary);
        SelectionProbe.Install();
        RunSession session = new(runtime, vocabulary, entityLimit, candidateLimit);
        foreach (string? directory in (ReadOnlySpan<string?>)[recordDir, lockstepDir, stateDir, traceDir])
        {
            if (directory != null)
            {
                Directory.CreateDirectory(directory);
            }
        }

        using Channel channel = Connect(socketPath);
        try
        {
            SendHello(channel, runtime, vocabulary, content, entityLimit, candidateLimit);
            StepMeter meter = new(channel, ledger);
            ChannelDecisionSource source = new(channel, meter);
            byte[] startPayload = new byte[Wire.StartRunBytes];
            byte[] outcomePayload = new byte[Wire.OutcomeBytes];
            while (channel.ReceiveHeader() is { } next)
            {
                if (next.Type != MessageType.StartRun || next.PayloadBytes != Wire.StartRunBytes)
                {
                    throw new HostFailure(ExitCode.Protocol, $"两局之间收到 {next.Type}（{next.PayloadBytes} 字节），只接受开局消息。");
                }
                channel.ReceivePayload(startPayload);
                StartRun start = StartRun.Read(startPayload);
                CharacterModel character = ModelDb.AllCharacters.FirstOrDefault(candidate => vocabulary.Model(candidate.Id) == start.Character)
                    ?? throw new HostFailure(ExitCode.Protocol, $"词表编号 {start.Character} 不是一个可选的角色。");
                if (start.StepLimit <= 0)
                {
                    throw new HostFailure(ExitCode.Protocol, $"单局步数上限要是正数，收到的是 {start.StepLimit}。");
                }
                meter.BeginRun(start);

                RunHeader header = Header(vocabulary, entityLimit, candidateLimit, start.Seed, start.Ascension, character, start.StepLimit);
                string name = string.Create(CultureInfo.InvariantCulture, $"run-{start.RunId:x16}");
                using StreamWriter? trace = traceDir == null ? null : OpenTrace(Path.Combine(traceDir, name + ".trace"));
                session.Trace = trace;
                RoomStates? states = stateDir == null ? null : new RoomStates(expected: null);
                RunResult result = session.Play(
                    header,
                    character,
                    start.RunId,
                    source,
                    expectedRecord: null,
                    lockstep: lockstepDir != null,
                    roomStates: states,
                    meter: meter.Metered ? meter : null);
                if (recordDir != null)
                {
                    WriteRunFile(Path.Combine(recordDir, name + ".record"), result.Record);
                }
                if (lockstepDir != null)
                {
                    WriteRunFile(Path.Combine(lockstepDir, name + ".lockstep"), result.Lockstep!);
                }
                if (states != null)
                {
                    WriteRunFile(Path.Combine(stateDir!, name + ".states"), states.ToBytes());
                }
                (result.Outcome with { RecordSha256 = SHA256.HashData(result.Record) }).Write(outcomePayload);
                channel.Send(MessageType.Outcome, outcomePayload);
            }
            return 0;
        }
        catch (HostFailure failure)
        {
            SendFault(channel, failure);
            throw;
        }
        catch (Exception exception) when (exception is IOException or InvalidDataException or SocketException)
        {
            throw new HostFailure(ExitCode.Protocol, $"与客户端的连接出错：{exception.Message}");
        }
        catch (Exception exception)
        {
            SendFault(channel, new HostFailure(ExitCode.Unexpected, $"{exception.GetType().Name}: {exception.Message}"));
            throw;
        }
    }

    // 在一个新进程里按对局记录重走一局，重新生成的记录要与原记录逐字节相同；给了房间状态摘要就同样逐行核对。
    private static int Replay(string gameDir, Arguments arguments)
    {
        string recordPath = arguments.Required("--record");
        string? statesPath = arguments.Optional("--states");
        string? lockstepOut = arguments.Optional("--lockstep-out");
        string? traceOut = arguments.Optional("--trace-out");
        string? language = arguments.Optional("--language");
        arguments.RequireAllUsed();
        string[] inputs = statesPath == null ? [Path.GetFullPath(recordPath)] : [Path.GetFullPath(recordPath), Path.GetFullPath(statesPath)];
        foreach ((string flag, string? output) in (ReadOnlySpan<(string, string?)>)[("--trace-out", traceOut), ("--lockstep-out", lockstepOut)])
        {
            if (output != null && inputs.Contains(Path.GetFullPath(output)))
            {
                throw new HostFailure(ExitCode.Usage, $"{flag} 和 --record 或 --states 是同一个路径：写出去会盖掉要核对的文件。");
            }
        }

        byte[] original = File.ReadAllBytes(recordPath);
        RecordedRun recorded = RecordedRun.Parse(original);
        RoomStates? states = statesPath == null ? null : new RoomStates(RoomStates.Parse(File.ReadAllBytes(statesPath)));

        GameRuntime runtime = GameRuntime.Start(gameDir, language);
        Vocabulary vocabulary = Vocabulary.Build(runtime.Pack);
        SelectionProbe.Install();
        CharacterModel character = ModelDb.AllCharacters.FirstOrDefault(candidate => candidate.Id.ToString() == recorded.Character)
            ?? throw new HostFailure(ExitCode.ReplayMismatch, $"对局记录里的角色 {recorded.Character} 不是一个可选的角色。");
        RunSession session = new(runtime, vocabulary, recorded.EntityLimit, recorded.CandidateLimit);
        RunHeader header = Header(vocabulary, recorded.EntityLimit, recorded.CandidateLimit, recorded.Seed, recorded.Ascension, character, recorded.StepLimit);
        using StreamWriter? trace = traceOut == null ? null : OpenTrace(traceOut);
        session.Trace = trace;
        RunResult result = session.Play(header, character, runId: 0, new RecordDecisionSource(recorded), recorded.Lines, lockstep: lockstepOut != null, roomStates: states);
        if (!result.Record.AsSpan().SequenceEqual(original))
        {
            throw new HostFailure(ExitCode.ReplayMismatch, "重走生成的记录与原记录不是逐字节相同。");
        }
        // 行数也要对上：重走提前结束时，原来那份摘要剩下的行就是没核对到的房间。
        states?.ToBytes();
        if (lockstepOut != null)
        {
            File.WriteAllBytes(lockstepOut, result.Lockstep!);
        }
        Console.WriteLine(
            $"replay_identical steps={result.Outcome.Steps} end_reason={RunRecord.EndReasonName(result.Outcome.EndReason)} record_sha256={Convert.ToHexStringLower(SHA256.HashData(result.Record))}"
            + (states == null ? "" : $" room_states_identical rooms={states.Rooms}"));
        return 0;
    }

    // 对拍重走：载入对拍记录里的档案，照记录里玩家的每一个输入走；在记录 mod 采集的同样时点采宿主一侧的状态，交给比对程序。
    private static int Lockstep(string gameDir, Arguments arguments)
    {
        string recordDir = arguments.Required("--record");
        string untilText = arguments.Required("--until-seq");
        string? captureOut = arguments.Optional("--capture-out");
        string? framesOut = arguments.Optional("--frames-out");
        arguments.RequireAllUsed();
        if (!long.TryParse(untilText, NumberStyles.None, CultureInfo.InvariantCulture, out long untilSeq))
        {
            throw new HostFailure(ExitCode.Usage, "参数 --until-seq 要是非负整数。");
        }

        LockstepRecord record = LockstepRecord.Load(recordDir, untilSeq);
        GameRuntime runtime = GameRuntime.Start(gameDir, languageOverride: null, record.ProfileFiles);
        Vocabulary vocabulary = Vocabulary.Build(runtime.Pack);
        SelectionProbe.Install();
        CharacterModel character = ModelDb.AllCharacters.FirstOrDefault(candidate => candidate.Id.ToString() == record.Character)
            ?? throw new HostFailure(ExitCode.LockstepRecord, $"对拍记录里的角色 {record.Character} 不是一个可选的角色。");
        RunSession session = new(runtime, vocabulary, Wire.DefaultEntityLimit, Wire.DefaultCandidateLimit);

        using CaptureLog? log = captureOut == null ? null : new CaptureLog(captureOut);
        LockstepInputs inputs = new(record) { ApplyQueued = session.ApplyQueued, SelectRefusedReward = session.SelectRefusedReward };
        LockstepHooks hooks = LockstepHooks.Install(log, inputs.OnAnchor);
        inputs.Hooks = hooks;
        hooks.Note("host_lockstep", w =>
        {
            w.WritePropertyName("game");
            w.WriteStartObject();
            w.WriteString("version", GameIdentity.Version);
            w.WriteString("steam_build_id", GameIdentity.SteamBuildId);
            w.WriteString("main_assembly_sha256", GameIdentity.MainAssemblySha256);
            w.WriteEndObject();
            w.WritePropertyName("profile_sha256");
            w.WriteStartObject();
            foreach ((string path, string sha) in record.ProfileSha256)
            {
                w.WriteString(path, sha);
            }
            w.WriteEndObject();
            w.WriteString("language", runtime.Language);
            w.WriteString("seed", record.Seed);
            w.WriteNumber("ascension", record.Ascension);
            w.WriteString("character", record.Character);
            w.WriteNumber("until_seq", untilSeq);
        });

        string manifestSha = FixedProfile.Sha256(FixedProfile.BuildManifest(runtime.ProfileFiles));
        RunHeader header = Header(vocabulary, Wire.DefaultEntityLimit, Wire.DefaultCandidateLimit, record.Seed, record.Ascension, character, int.MaxValue) with
        {
            ProfileName = manifestSha == FixedProfile.ManifestSha256 ? FixedProfile.Name : "lockstep-record-profile",
            ProfileProgressSha256 = FixedProfile.Sha256(runtime.ProfileFiles[FixedProfile.ProgressPath]),
            ProfileManifestSha256 = manifestSha,
        };
        string reason;
        string? message = null;
        int steps = 0;
        try
        {
            RunResult result = session.Play(header, character, runId: 0, inputs, expectedRecord: null, lockstep: false);
            reason = RunRecord.EndReasonName(result.Outcome.EndReason);
            steps = result.Outcome.Steps;
        }
        catch (HostFailure failure) when (inputs.Exhausted)
        {
            reason = "record_end";
            message = failure.Message;
        }
        catch (HostFailure failure)
        {
            reason = "failure";
            message = failure.Message;
            FinishLockstep(hooks, inputs, framesOut, reason, message, steps);
            throw;
        }
        FinishLockstep(hooks, inputs, framesOut, reason, message, steps);
        Console.WriteLine($"lockstep_end reason={reason} next_record_seq={inputs.Next?.Seq.ToString(CultureInfo.InvariantCulture) ?? "-"}");
        return 0;
    }

    private static void FinishLockstep(LockstepHooks hooks, LockstepInputs inputs, string? framesOut, string reason, string? message, int steps)
    {
        hooks.Note("host_end", w =>
        {
            w.WriteString("reason", reason);
            w.WriteString("message", message);
            w.WriteNumber("steps", steps);
            if (inputs.Next is { } next)
            {
                w.WriteNumber("next_record_seq", next.Seq);
                w.WriteString("next_record_kind", next.EventKind);
            }
            else
            {
                w.WriteNull("next_record_seq");
                w.WriteNull("next_record_kind");
            }
        });
        if (framesOut != null)
        {
            File.WriteAllText(framesOut, inputs.Frames);
        }
    }

    // 核对用：开一局，停在 Neow 给出选项的地方，把选项键和游戏这时写下的存档存出来，与实机留下的比。
    private static int CheckStart(string gameDir, Arguments arguments)
    {
        string seed = arguments.Required("--seed");
        int ascension = arguments.OptionalInt("--ascension", 0);
        string characterId = arguments.Required("--character");
        string output = arguments.Required("--out");
        string? progressSave = arguments.Optional("--progress-save");
        arguments.RequireAllUsed();

        GameRuntime runtime = GameRuntime.Start(gameDir, languageOverride: null);
        CharacterModel character = ModelDb.AllCharacters.FirstOrDefault(candidate => candidate.Id.ToString() == characterId)
            ?? throw new HostFailure(ExitCode.Usage, $"{characterId} 不是一个可选的角色。");
        if (progressSave == null)
        {
            runtime.ReloadProfile();
        }
        else
        {
            runtime.ReloadProfileWithProgress(File.ReadAllText(progressSave));
        }
        RunStarter.Start(runtime.Loop, seed, ascension, character);
        EventModel first = RunManager.Instance.EventSynchronizer.GetLocalEvent();
        Directory.CreateDirectory(output);
        File.WriteAllLines(Path.Combine(output, "event_options.txt"), first.CurrentOptions.Select(static option => option.TextKey));
        File.WriteAllText(
            Path.Combine(output, "current_run.save"),
            runtime.ReadSave(RunSavePath) ?? throw new HostFailure(ExitCode.Unexpected, "进第一个地图点之后游戏没有写局内存档。"));
        File.WriteAllText(Path.Combine(output, "progress.save"), runtime.ReadSave(FixedProfile.ProgressPath)!);
        RunManager.Instance.CleanUp();
        runtime.Loop.Drain();
        runtime.ThrowIfGameLoggedErrors("开局");
        Console.WriteLine($"event={first.Id} options={string.Join(",", first.CurrentOptions.Select(static option => option.TextKey))}");
        return 0;
    }

    internal static Channel Connect(string socketPath)
    {
        try
        {
            return Channel.Connect(socketPath);
        }
        catch (SocketException exception)
        {
            throw new HostFailure(ExitCode.Protocol, $"连不上客户端的套接字 {socketPath}：{exception.Message}");
        }
    }

    internal static void SendHello(Channel channel, GameRuntime runtime, Vocabulary vocabulary, ContentTable content, int entityLimit, int candidateLimit)
    {
        Hello hello = new()
        {
            EntityLimit = entityLimit,
            CandidateLimit = candidateLimit,
            VocabularySize = vocabulary.Size,
            NamespaceFirstIds = vocabulary.NamespaceFirstIds,
            NamespaceCounts = vocabulary.NamespaceCounts,
            VocabularySha256 = vocabulary.Sha256,
            ContentTableSha256 = content.Sha256,
            MainAssemblySha256 = Convert.FromHexString(GameIdentity.MainAssemblySha256),
            ProfileProgressSha256 = Convert.FromHexString(FixedProfile.ProgressSha256),
            ProfileManifestSha256 = Convert.FromHexString(FixedProfile.ManifestSha256),
            VocabularyBytes = vocabulary.Bytes.Length,
            ContentTableBytes = content.Bytes.Length,
            Language = runtime.Language,
            GameVersion = GameIdentity.Version,
            SteamBuildId = GameIdentity.SteamBuildId,
            ProfileName = FixedProfile.Name,
        };
        byte[] payload = new byte[Wire.HelloFixedBytes + vocabulary.Bytes.Length + content.Bytes.Length];
        hello.Write(payload);
        vocabulary.Bytes.CopyTo(payload, Wire.HelloFixedBytes);
        content.Bytes.CopyTo(payload, Wire.HelloFixedBytes + vocabulary.Bytes.Length);
        channel.Send(MessageType.Hello, payload);
    }

    // 写盘失败是宿主自己的事，不是连接出错：单独报，免得被当成客户端断线。
    private static void WriteRunFile(string path, byte[] content)
    {
        try
        {
            File.WriteAllBytes(path, content);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            throw new HostFailure(ExitCode.Unexpected, $"写不了 {path}：{exception.Message}");
        }
    }

    // 一局的走向边打边写，出错停下的那一局也留得下来。
    private static StreamWriter OpenTrace(string path)
    {
        try
        {
            return new StreamWriter(path, append: false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false)) { AutoFlush = true, NewLine = "\n" };
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            throw new HostFailure(ExitCode.Unexpected, $"写不了 {path}：{exception.Message}");
        }
    }

    internal static void SendFault(Channel channel, HostFailure failure)
    {
        FaultCode code = failure.Code switch
        {
            ExitCode.FrameCapacity => FaultCode.FrameCapacity,
            ExitCode.Protocol => FaultCode.Protocol,
            _ => FaultCode.Internal,
        };
        byte[] payload = new byte[Wire.FaultBytes];
        new Fault(code, failure.Message).Write(payload);
        try
        {
            channel.Send(MessageType.Fault, payload);
        }
        catch (SocketException)
        {
            // 连接已经断了，这条通知发不出去；退出码和标准错误上仍然有原因。
        }
    }

    internal static RunHeader Header(Vocabulary vocabulary, int entityLimit, int candidateLimit, string seed, int ascension, CharacterModel character, int stepLimit)
    {
        return new RunHeader
        {
            GameVersion = GameIdentity.Version,
            SteamBuildId = GameIdentity.SteamBuildId,
            MainAssemblySha256 = GameIdentity.MainAssemblySha256,
            VocabularySha256 = Convert.ToHexStringLower(vocabulary.Sha256),
            ProfileName = FixedProfile.Name,
            ProfileProgressSha256 = FixedProfile.ProgressSha256,
            ProfileManifestSha256 = FixedProfile.ManifestSha256,
            EntityLimit = entityLimit,
            CandidateLimit = candidateLimit,
            Seed = seed,
            Ascension = ascension,
            Character = character.Id.ToString(),
            StepLimit = stepLimit,
        };
    }

    /// <summary>"--名字 值"形式的参数。没用到的参数算错误，免得拼错的名字被悄悄忽略。</summary>
    private sealed class Arguments
    {
        private readonly Dictionary<string, string?> _values = new(StringComparer.Ordinal);
        private readonly HashSet<string> _used = new(StringComparer.Ordinal);

        public Arguments(ReadOnlySpan<string> args)
        {
            for (int i = 0; i < args.Length; i++)
            {
                if (!args[i].StartsWith("--", StringComparison.Ordinal))
                {
                    throw new HostFailure(ExitCode.Usage, $"多出来的参数 {args[i]}。");
                }
                bool hasValue = i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal);
                _values[args[i]] = hasValue ? args[++i] : null;
            }
        }

        public bool Flag(string name)
        {
            _used.Add(name);
            return _values.ContainsKey(name);
        }

        public string? Optional(string name)
        {
            _used.Add(name);
            if (!_values.TryGetValue(name, out string? value))
            {
                return null;
            }
            return value ?? throw new HostFailure(ExitCode.Usage, $"参数 {name} 后面要跟一个值。");
        }

        public string Required(string name)
        {
            return Optional(name) ?? throw new HostFailure(ExitCode.Usage, $"缺少参数 {name}。");
        }

        public int OptionalInt(string name, int fallback)
        {
            string? value = Optional(name);
            if (value == null)
            {
                return fallback;
            }
            return int.TryParse(value, out int parsed) ? parsed : throw new HostFailure(ExitCode.Usage, $"参数 {name} 要是整数。");
        }

        public void RequireAllUsed()
        {
            string? unknown = _values.Keys.FirstOrDefault(name => !_used.Contains(name));
            if (unknown != null)
            {
                throw new HostFailure(ExitCode.Usage, $"不认识的参数 {unknown}。");
            }
        }
    }
}
