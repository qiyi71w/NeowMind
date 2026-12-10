using System.Buffers.Binary;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using NeowMind.Protocol;
using Xunit;

namespace NeowMind.Host.Tests;

/// <summary>
/// 起真的宿主进程来测：启动时的把关、固定档案、词表和内容表、经协议打一局、新进程按记录重走。
/// 要先把环境变量 NEOWMIND_GAME_DIR 设成固定版本副本的游戏目录。
/// </summary>
public class HostProcessTests
{
    private const string MainAssemblySha256 = "3fb1fa1bf0249087b706a5d0f062a60579e2f5b08df4ee477ddd6f2607f654d5";
    private const string ProfileProgressSha256 = "31359b4b9084ec0107bbef11c4c57f01451a6c4bab2244022842e84241fc7d44";
    private const string ProfileManifestSha256 = "070e8b5e0245666961fa3192f594da84b0d928400fddb817871183fe4ee4252c";
    private const string Ironclad = "model:CHARACTER.IRONCLAD";

    [Fact]
    public void 主程序集哈希不符时拒绝启动_报出期望值和实际值()
    {
        using TemporaryDirectory fake = new();
        byte[] notTheGame = "不是游戏的主程序集"u8.ToArray();
        Directory.CreateDirectory(Path.Combine(fake.Path, "data_sts2_windows_x86_64"));
        File.WriteAllBytes(Path.Combine(fake.Path, "data_sts2_windows_x86_64", "sts2.dll"), notTheGame);

        HostRun run = HostRun.Execute(["write-tables", "--out", Path.Combine(fake.Path, "out")], gameDir: fake.Path);

        Assert.Equal(4, run.ExitCode);
        Assert.Contains(MainAssemblySha256, run.Error);
        Assert.Contains(Convert.ToHexStringLower(SHA256.HashData(notTheGame)), run.Error);
        Assert.False(Directory.Exists(Path.Combine(fake.Path, "out")));
    }

    [Fact]
    public void 调到没有真实现的有返回值的引擎方法时_进程以错误退出()
    {
        HostRun run = HostRun.Execute(["check-engine-fault"]);

        Assert.Equal(3, run.ExitCode);
        Assert.Contains("没有真实现的引擎入口", run.Error);
        Assert.DoesNotContain("返回了值", run.Error);
    }

    [Fact]
    public void 固定档案两次生成逐字节相同_哈希与记下的一致()
    {
        using TemporaryDirectory output = new();
        string first = Path.Combine(output.Path, "a");
        string second = Path.Combine(output.Path, "b");
        Assert.Equal(0, HostRun.Execute(["write-profile", "--out", first]).ExitCode);
        Assert.Equal(0, HostRun.Execute(["write-profile", "--out", second]).ExitCode);

        string[] files = Directory.GetFiles(first, "*", SearchOption.AllDirectories).Select(path => Path.GetRelativePath(first, path)).Order(StringComparer.Ordinal).ToArray();
        Assert.Equal(6, files.Length);
        foreach (string file in files)
        {
            Assert.Equal(File.ReadAllBytes(Path.Combine(first, file)), File.ReadAllBytes(Path.Combine(second, file)));
        }
        string progress = Path.Combine(first, "appdata", "SlayTheSpire2", "default", "1", "modded", "profile1", "saves", "progress.save");
        Assert.Equal(ProfileProgressSha256, Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(progress))));
        Assert.Equal(ProfileManifestSha256, Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(Path.Combine(first, "SHA256SUMS")))));
    }

    [Fact]
    public void 词表两次启动相同_四个命名空间各自按序数排序_内容表每个编号一行()
    {
        using TemporaryDirectory output = new();
        string first = Path.Combine(output.Path, "a");
        string second = Path.Combine(output.Path, "b");
        HostRun firstRun = HostRun.Execute(["write-tables", "--out", first]);
        HostRun secondRun = HostRun.Execute(["write-tables", "--out", second]);
        Assert.Equal(0, firstRun.ExitCode);
        Assert.Equal(firstRun.Output, secondRun.Output);
        Assert.Equal(File.ReadAllBytes(Path.Combine(first, "vocabulary.txt")), File.ReadAllBytes(Path.Combine(second, "vocabulary.txt")));
        Assert.Equal(File.ReadAllBytes(Path.Combine(first, "content_table.jsonl")), File.ReadAllBytes(Path.Combine(second, "content_table.jsonl")));

        string[] names = File.ReadAllLines(Path.Combine(first, "vocabulary.txt"));
        string[] spaces = names.Select(static name => name[..name.IndexOf(':')]).ToArray();
        Assert.Equal(["model", "enum", "event_option", "monster_move"], spaces.Distinct().ToArray());
        foreach (IGrouping<string, string> space in names.GroupBy(static name => name[..name.IndexOf(':')]))
        {
            string[] entries = space.Select(name => name[(space.Key.Length + 1)..]).ToArray();
            Assert.Equal(entries.Order(StringComparer.Ordinal).ToArray(), entries);
            Assert.Equal(entries.Length, entries.Distinct(StringComparer.Ordinal).Count());
        }
        Assert.Contains("model:CARD.MOCK_ATTACK_CARD", names);
        Assert.Contains("event_option:NEOW.pages.INITIAL.options.LOST_COFFER", names);

        string[] rows = File.ReadAllLines(Path.Combine(first, "content_table.jsonl"));
        Assert.Equal(names.Length, rows.Length);
        int modelCount = spaces.Count(static space => space == "model");
        int cardsWhoseValuesChange = 0;
        int cardsWhoseCostChanges = 0;
        int rowsNamingEntities = 0;
        int rowsWithCommands = 0;
        int rowsWithHooks = 0;
        foreach (string row in rows)
        {
            using JsonDocument document = JsonDocument.Parse(row);
            JsonElement root = document.RootElement;
            if (root.TryGetProperty("names", out JsonElement named))
            {
                // 点名的实体是词表编号的列表，编号都落在模型那个命名空间里。
                Assert.All(named.EnumerateArray(), id => Assert.InRange(id.GetInt32(), Wire.FirstVocabularyId, Wire.FirstVocabularyId + modelCount - 1));
                rowsNamingEntities += named.GetArrayLength() > 0 ? 1 : 0;
                rowsWithCommands += root.GetProperty("commands").GetArrayLength() > 0 ? 1 : 0;
                rowsWithHooks += root.GetProperty("hooks").GetArrayLength() > 0 ? 1 : 0;
            }
            if (root.TryGetProperty("levels", out JsonElement levels) && levels.GetArrayLength() >= 2)
            {
                JsonElement unupgraded = levels[0];
                JsonElement upgraded = levels[levels.GetArrayLength() - 1];
                cardsWhoseValuesChange += unupgraded.GetProperty("vars").GetRawText() != upgraded.GetProperty("vars").GetRawText() ? 1 : 0;
                cardsWhoseCostChanges += unupgraded.GetProperty("cost").GetInt32() != upgraded.GetProperty("cost").GetInt32() ? 1 : 0;
            }
        }
        // 按升级级数给值：有的卡升级改数值，有的改费用，两种都要在各级的行里看得出来。
        Assert.True(cardsWhoseValuesChange > 0, "没有一张卡的各级数值不同");
        Assert.True(cardsWhoseCostChanges > 0, "没有一张卡的各级费用不同");
        // 效果签名的三个集合都有内容。
        Assert.True(rowsNamingEntities > 0, "没有一行点名了实体");
        Assert.True(rowsWithCommands > 0, "没有一行带指令");
        Assert.True(rowsWithHooks > 0, "没有一行带钩子");
    }

    [Fact]
    public void 经协议连打几局_每局在新进程里按记录重走逐字节相同_房间结束时的状态摘要也相同()
    {
        using TemporaryDirectory work = new();
        string records = Path.Combine(work.Path, "records");
        string states = Path.Combine(work.Path, "states");
        (string Seed, int Ascension)[] runs = [("YJEEMT76YSMP", 0), ("CC42XL1NNTZM", 10), ("YJEEMT76YSMP", 0)];
        string[][] expectedFirstOptions =
        [
            ["BOOMING_CONCH", "NEOWS_TORMENT", "SILKEN_TRESS"],
            ["LOST_COFFER", "KALEIDOSCOPE", "DOWSING_ROD"],
            ["BOOMING_CONCH", "NEOWS_TORMENT", "SILKEN_TRESS"],
        ];

        using HostSession session = HostSession.Start(work.Path, ["--record-dir", records, "--state-dir", states]);
        Hello hello = session.Hello;
        Assert.Equal((Wire.DefaultEntityLimit, Wire.DefaultCandidateLimit), (hello.EntityLimit, hello.CandidateLimit));
        Assert.Equal(("zhs", "v0.111.1", "full-unlock-v0.111.1-r1"), (hello.Language, hello.GameVersion, hello.ProfileName));
        Assert.Equal(MainAssemblySha256, Convert.ToHexStringLower(hello.MainAssemblySha256));
        Assert.Equal(ProfileProgressSha256, Convert.ToHexStringLower(hello.ProfileProgressSha256));
        Assert.Equal(hello.VocabularySha256, SHA256.HashData(session.Vocabulary));
        Assert.Equal(hello.ContentTableSha256, SHA256.HashData(session.ContentTable));
        Assert.Equal(hello.VocabularySize, session.Names.Length);
        // 0 和 1 保留；四个命名空间首尾相接。
        Assert.Equal(Wire.FirstVocabularyId, hello.NamespaceFirstIds[0]);
        for (int space = 1; space < Hello.NamespaceCount; space++)
        {
            Assert.Equal(hello.NamespaceFirstIds[space - 1] + hello.NamespaceCounts[space - 1], hello.NamespaceFirstIds[space]);
        }
        Assert.Equal(hello.VocabularySize, hello.NamespaceFirstIds[^1] + hello.NamespaceCounts[^1]);

        List<Outcome> outcomes = [];
        for (int run = 0; run < runs.Length; run++)
        {
            int frames = 0;
            Outcome outcome = session.Play(runs[run].Seed, runs[run].Ascension, Ironclad, stepLimit: 5000, runId: (ulong)run, frame =>
            {
                if (frames++ == 0)
                {
                    // 第一帧是 Neow 的三个选项，与实机上同一个种子看到的一致。
                    Assert.Equal((int)Occasion.EventOption, frame.Globals[GlobalField.Occasion]);
                    Assert.Equal(runs[run].Ascension, frame.Globals[GlobalField.Ascension]);
                    Assert.Equal(expectedFirstOptions[run], frame.Entities(EntityKind.Option).Select(option => session.Names[option[EntityField.VocabularyId]].Split('.')[^1]).ToArray());
                    Assert.Equal([(int)FactKind.EnteredFloor, 0, 1], frame.Fact(0).ToArray());
                }
                Assert.True(frame.Globals[GlobalField.CandidateCount] >= 2, "只有一个候选动作的步不该发给客户端");
                return ((frame.Globals[GlobalField.Step] * 7) + 3) % frame.Globals[GlobalField.CandidateCount];
            });
            Assert.Equal(frames, outcome.ClientDecisions);
            Assert.Contains(outcome.EndReason, new[] { EndReason.Victory, EndReason.Death, EndReason.StepLimit });
            outcomes.Add(outcome);
        }
        session.Close();

        // 同一个进程里隔了一局再打同一个种子，记录相同：每局开局前档案重新载入，上一局没有留下东西。
        Assert.Equal(outcomes[0].RecordSha256, outcomes[2].RecordSha256);
        Assert.NotEqual(outcomes[0].RecordSha256, outcomes[1].RecordSha256);

        for (int run = 0; run < runs.Length; run++)
        {
            string record = Path.Combine(records, $"run-{run:x16}.record");
            byte[] bytes = File.ReadAllBytes(record);
            Assert.Equal(outcomes[run].RecordSha256, SHA256.HashData(bytes));
            string[] lines = Encoding.UTF8.GetString(bytes).Split('\n', StringSplitOptions.RemoveEmptyEntries);
            string[][] steps = lines.Where(static line => line.StartsWith("step ", StringComparison.Ordinal)).Select(static line => line.Split(' ')).ToArray();
            Assert.Equal(outcomes[run].Steps, steps.Length);
            Assert.Equal(outcomes[run].ClientDecisions, steps.Count(static step => step[2] == "client"));
            // 截断前只有一个候选动作的步由宿主自己走，仍然记进记录、计入步数。
            Assert.All(steps, static step => Assert.Equal(step[2] == "auto", step[3] == "1"));
            Assert.Contains(steps, static step => step[2] == "auto");
            // 公开的记录只带档案的名字和哈希。
            Assert.Contains("profile_name full-unlock-v0.111.1-r1", lines);
            Assert.Contains($"profile_progress_sha256 {ProfileProgressSha256}", lines);

            // 状态摘要每个房间结束时一行，最后一行是结局；它读了隐藏状态，不进对局记录。
            string roomStates = Path.Combine(states, $"run-{run:x16}.states");
            string[] stateLines = File.ReadAllLines(roomStates);
            Assert.Equal("neowmind-room-states 1", stateLines[0]);
            Assert.StartsWith("end ", stateLines[^1], StringComparison.Ordinal);
            Assert.True(stateLines.Length > 3, "这一局没有走完几个房间");

            HostRun replay = HostRun.Execute(["replay", "--record", record, "--states", roomStates]);
            Assert.True(replay.ExitCode == 0, replay.Error);
            Assert.Contains("replay_identical", replay.Output);
            Assert.Contains($"room_states_identical rooms={stateLines.Length - 2}", replay.Output);
        }

        // 读英文表重走，结果与读简体中文表时逐字节相同。
        string asc10 = Path.Combine(records, $"run-{1:x16}.record");
        HostRun english = HostRun.Execute(["replay", "--record", asc10, "--language", "eng"]);
        Assert.True(english.ExitCode == 0, english.Error);

        // 记录被改过（第一步改选另一个候选动作）时重走报不一致。
        string tampered = Path.Combine(work.Path, "tampered.record");
        string[] original = File.ReadAllLines(asc10);
        int firstStep = Array.FindIndex(original, static line => line.StartsWith("step 0 ", StringComparison.Ordinal));
        string[] parts = original[firstStep].Split(' ');
        parts[4] = parts[4] == "0" ? "1" : "0";
        original[firstStep] = string.Join(' ', parts);
        File.WriteAllText(tampered, string.Join('\n', original) + "\n");
        HostRun mismatch = HostRun.Execute(["replay", "--record", tampered]);
        Assert.Equal(10, mismatch.ExitCode);

        // 状态摘要的某一行被改过时，记录照样重走得出来，摘要那一行报不一致。
        string tamperedStates = Path.Combine(work.Path, "tampered.states");
        string[] stateLinesOf10 = File.ReadAllLines(Path.Combine(states, $"run-{1:x16}.states"));
        int roomLine = Array.FindIndex(stateLinesOf10, static line => line.StartsWith("room 1 ", StringComparison.Ordinal));
        stateLinesOf10[roomLine] = stateLinesOf10[roomLine][..^1] + (stateLinesOf10[roomLine][^1] == '0' ? '1' : '0');
        File.WriteAllText(tamperedStates, string.Join('\n', stateLinesOf10) + "\n");
        HostRun statesMismatch = HostRun.Execute(["replay", "--record", asc10, "--states", tamperedStates]);
        Assert.Equal(10, statesMismatch.ExitCode);
        Assert.Contains("房间状态摘要第", statesMismatch.Error);
    }

    [Fact]
    public void 到了单局步数上限就以触顶结束()
    {
        using TemporaryDirectory work = new();
        using HostSession session = HostSession.Start(work.Path, []);

        Outcome outcome = session.Play("YJEEMT76YSMP", 0, Ironclad, stepLimit: 4, runId: 9, static _ => 0);
        session.Close();

        Assert.Equal(EndReason.StepLimit, outcome.EndReason);
        Assert.Equal(4, outcome.Steps);
        Assert.Equal(9UL, outcome.RunId);
    }

    [Fact]
    public void 最后一步走进新的一层时_结局带着到了这一层的事实()
    {
        using TemporaryDirectory work = new();
        using HostSession session = HostSession.Start(work.Path, []);

        // 先打一遍，找到在地图上走第一步的那一帧是第几步；再把上限卡在这一步刚执行完的地方。
        int travelStep = -1;
        session.Play("YJEEMT76YSMP", 0, Ironclad, stepLimit: 5000, runId: 1, frame =>
        {
            if (travelStep < 0 && frame.Globals[GlobalField.Occasion] == (int)Occasion.Map)
            {
                travelStep = frame.Globals[GlobalField.Step];
            }
            return 0;
        });
        Assert.True(travelStep >= 0, "这一局没有走到地图");
        Outcome outcome = session.Play("YJEEMT76YSMP", 0, Ironclad, stepLimit: travelStep + 1, runId: 2, static _ => 0);
        session.Close();

        Assert.Equal(EndReason.StepLimit, outcome.EndReason);
        Assert.Equal(travelStep + 1, outcome.Steps);
        Assert.Equal([new Fact(FactKind.EnteredFloor, outcome.ActIndex, outcome.TotalFloor)], outcome.Facts);
    }

    [Fact]
    public void 选牌时公开状态相同的几张牌各有一个候选动作_指向同一条牌堆记录()
    {
        using TemporaryDirectory work = new();
        using HostSession session = HostSession.Start(work.Path, []);

        // 这个种子的第三个 Neow 选项要从牌组里选两张牌；牌组里同名的起始牌并成一条带张数的记录。
        int checkedRecords = 0;
        session.Play("TS4F5T37E3R3", 0, Ironclad, stepLimit: 3, runId: 1, frame =>
        {
            if (frame.Globals[GlobalField.Occasion] == (int)Occasion.EventOption)
            {
                return 2;
            }
            Assert.Equal((int)Occasion.CardSelection, frame.Globals[GlobalField.Occasion]);
            List<int[]> candidates = frame.Candidates();
            List<int[]> picks = candidates.Where(static candidate => candidate[CandidateField.Category] == (int)CandidateCategory.PickCard).ToList();
            foreach (IGrouping<int, int[]> group in picks.GroupBy(static candidate => candidate[CandidateField.FirstPointer]))
            {
                int[] record = frame.Entity(group.Key);
                if (record[EntityField.Kind] == (int)EntityKind.PileRecord)
                {
                    int count = record[EntityField.FirstValue + EntityValue.PileCount];
                    int selected = record[EntityField.FirstValue + EntityValue.PileSelectedCount];
                    Assert.Equal(count - selected, group.Count());
                    checkedRecords += count >= 2 ? 1 : 0;
                }
            }
            return picks.Count > 0 ? candidates.IndexOf(picks[0]) : 0;
        });
        session.Close();

        Assert.True(checkedRecords > 0, "没有碰到张数大于 1 的可选牌堆记录");
    }

    [Fact]
    public void 对局记录写不了盘时_宿主报内部错误_不当成连接出错()
    {
        using TemporaryDirectory work = new();
        string records = Path.Combine(work.Path, "records");
        using HostSession session = HostSession.Start(work.Path, ["--record-dir", records]);
        Directory.Delete(records);

        Fault fault = Assert.Throws<HostFaultException>(() => session.Play("YJEEMT76YSMP", 0, Ironclad, stepLimit: 2, runId: 1, static _ => 0)).Fault;

        Assert.Equal(FaultCode.Internal, fault.Code);
        Assert.Equal(1, session.WaitForExit());
    }

    [Fact]
    public void 客户端选了帧里没有的候选动作时_宿主报协议错误后退出()
    {
        using TemporaryDirectory work = new();
        using HostSession session = HostSession.Start(work.Path, []);

        Fault fault = Assert.Throws<HostFaultException>(() => session.Play("YJEEMT76YSMP", 0, Ironclad, stepLimit: 100, runId: 1, static frame => frame.Globals[GlobalField.CandidateCount])).Fault;

        Assert.Equal(FaultCode.Protocol, fault.Code);
        Assert.Equal(7, session.WaitForExit());
    }

    [Fact]
    public void 帧装不下两个完整候选动作时_宿主报格式容量不足后退出_不接着打下一局()
    {
        using TemporaryDirectory work = new();
        // 实体记录上限只有两条：玩家之外只放得下一个 Neow 选项，第一帧就装不下两个完整的候选动作。
        using HostSession session = HostSession.Start(work.Path, ["--entity-limit", "2"]);

        Fault fault = Assert.Throws<HostFaultException>(() => session.Play("YJEEMT76YSMP", 0, Ironclad, stepLimit: 100, runId: 1, static _ => 0)).Fault;

        Assert.Equal(FaultCode.FrameCapacity, fault.Code);
        Assert.Contains("截断前", fault.Message, StringComparison.Ordinal);
        Assert.Equal(8, session.WaitForExit());
    }

    [Fact]
    public void 计步的局里每一步用掉一步额度_额度用完时停在自走之前发完成回执_账本记下的与结局一致()
    {
        using TemporaryDirectory work = new();
        string ledger = Path.Combine(work.Path, "launch.ledger");
        using HostSession session = HostSession.Start(work.Path, ["--ledger", ledger]);
        List<Receipt> receipts = [];

        // 固定版本副本上的一局：第 4、8、12 步和第 17 到 19 步是宿主自己走的，其余各步选帧里的这一个候选动作。
        int[] choices = [2, 3, 4, 3, -1, 4, 3, 3, -1, 4, 4, 3, -1, 3, 2, 0, 1];
        // 每个回答只带它自己那一步的额度：宿主每次要自己走一步，手上都没有额度。
        Outcome outcome = session.Play(
            "G6SCH0XBVH4F", 10, Ironclad, stepLimit: 20, runId: 9, frame => choices[frame.Globals[GlobalField.Step]], new Metering(SegmentId: 3, LaunchId: 5, receipts));
        session.Close();

        Assert.Equal((EndReason.StepLimit, 20, 14), (outcome.EndReason, outcome.Steps, outcome.ClientDecisions));
        Assert.All(receipts, static receipt => Assert.Equal((3UL, 5UL, 9UL, 0), (receipt.SegmentId, receipt.LaunchId, receipt.RunId, receipt.QuotaLeft)));
        // 每份回执报的是到那一刻这一局完成了几步：正好是宿主要自己走的那一步的步序。
        Assert.Equal([4, 8, 12, 17, 18, 19], receipts.Select(static receipt => receipt.CompletedSteps));
        Assert.Equal(
            new StepLedgerState(InFlight: false, SegmentId: 3, LaunchId: 5, RunId: 9, outcome.Steps, outcome.Steps, outcome.Steps, outcome.Steps, outcome.Steps),
            StepLedger.Read(ledger));
    }

    [Fact]
    public void 计步的局没有账本_回答没带够额度_不计步的局却带了额度_都按协议错误处理()
    {
        (bool Ledger, Metering Metering)[] cases =
        [
            (false, new Metering(SegmentId: 3, LaunchId: 5, [])),
            (true, new Metering(SegmentId: 3, LaunchId: 5, [], GrantPerAction: 0)),
            (true, new Metering(SegmentId: 0, LaunchId: 0, [])),
        ];
        foreach ((bool ledger, Metering metering) in cases)
        {
            using TemporaryDirectory work = new();
            using HostSession session = HostSession.Start(work.Path, ledger ? ["--ledger", Path.Combine(work.Path, "launch.ledger")] : []);

            Fault fault = Assert.Throws<HostFaultException>(() => session.Play("YJEEMT76YSMP", 0, Ironclad, stepLimit: 60, runId: 1, static _ => 0, metering)).Fault;

            Assert.Equal(FaultCode.Protocol, fault.Code);
            Assert.Equal(7, session.WaitForExit());
        }
    }
}

/// <summary>怎么打计步的一局：训练段编号、启动编号，每个回答带几步额度；宿主发来的完成回执收在这里，每份回一步额度。</summary>
internal sealed record Metering(ulong SegmentId, ulong LaunchId, List<Receipt> Receipts, int GrantPerAction = 1);

/// <summary>宿主停下并发来了原因。</summary>
internal sealed class HostFaultException(Fault fault) : Exception(fault.Message)
{
    public Fault Fault { get; } = fault;
}

/// <summary>收到的一帧，按布局读。</summary>
internal sealed class ReceivedFrame
{
    private readonly int[] _values;
    private readonly int _entityLimit;

    public ReceivedFrame(ReadOnlySpan<byte> payload, int entityLimit)
    {
        _entityLimit = entityLimit;
        _values = new int[payload.Length / sizeof(int)];
        for (int i = 0; i < _values.Length; i++)
        {
            _values[i] = BinaryPrimitives.ReadInt32LittleEndian(payload[(i * sizeof(int))..]);
        }
    }

    public ReadOnlySpan<int> Globals => _values.AsSpan(0, Wire.GlobalFieldCount);

    public ReadOnlySpan<int> Fact(int index) => _values.AsSpan(Wire.GlobalFieldCount + (index * Wire.FactFieldCount), Wire.FactFieldCount);

    public int[] Entity(int index)
    {
        Assert.InRange(index, 0, Globals[GlobalField.EntityCount] - 1);
        return _values.AsSpan(Wire.GlobalFieldCount + (Wire.FactSlotCount * Wire.FactFieldCount) + (index * Wire.EntityFieldCount), Wire.EntityFieldCount).ToArray();
    }

    public List<int[]> Candidates()
    {
        List<int[]> candidates = [];
        int first = Wire.GlobalFieldCount + (Wire.FactSlotCount * Wire.FactFieldCount) + (_entityLimit * Wire.EntityFieldCount);
        for (int i = 0; i < Globals[GlobalField.CandidateCount]; i++)
        {
            candidates.Add(_values.AsSpan(first + (i * Wire.CandidateFieldCount), Wire.CandidateFieldCount).ToArray());
        }
        return candidates;
    }

    public List<int[]> Entities(EntityKind kind)
    {
        List<int[]> entities = [];
        int first = Wire.GlobalFieldCount + (Wire.FactSlotCount * Wire.FactFieldCount);
        for (int i = 0; i < Globals[GlobalField.EntityCount]; i++)
        {
            int[] entity = _values.AsSpan(first + (i * Wire.EntityFieldCount), Wire.EntityFieldCount).ToArray();
            if (entity[EntityField.Kind] == (int)kind)
            {
                entities.Add(entity);
            }
        }
        Assert.InRange(Globals[GlobalField.EntityCount], 0, _entityLimit);
        return entities;
    }
}

/// <summary>一个正在 serve 的宿主进程，和测试这一侧的连接。</summary>
internal sealed class HostSession : IDisposable
{
    private static readonly TimeSpan StartLimit = TimeSpan.FromSeconds(120);
    private static readonly TimeSpan RunLimit = TimeSpan.FromSeconds(300);

    private readonly Process _process;
    private readonly ChannelListener _listener;
    private readonly Channel _channel;

    private HostSession(Process process, ChannelListener listener, Channel channel, Hello hello, byte[] vocabulary, byte[] contentTable)
    {
        _process = process;
        _listener = listener;
        _channel = channel;
        Hello = hello;
        Vocabulary = vocabulary;
        ContentTable = contentTable;
        Names = ["<padding>", "<unknown>", .. Encoding.UTF8.GetString(vocabulary).Split('\n', StringSplitOptions.RemoveEmptyEntries)];
    }

    public Hello Hello { get; }

    public byte[] Vocabulary { get; }

    public byte[] ContentTable { get; }

    /// <summary>下标就是词表编号。</summary>
    public string[] Names { get; }

    public static HostSession Start(string workDirectory, string[] serveArguments)
    {
        string socket = Path.Combine(workDirectory, "host.sock");
        ChannelListener listener = new(socket);
        Process process = HostRun.Start(["serve", "--socket", socket, .. serveArguments], gameDir: null);
        Channel? channel = null;
        try
        {
            Channel connected = channel = HostRun.Within(StartLimit, process, listener.Accept, "连上来");
            byte[] payload = HostRun.Within(StartLimit, process, () => ReceiveHello(connected), "握手");
            Hello hello = Hello.Read(payload);
            Assert.Equal(Wire.HelloFixedBytes + hello.VocabularyBytes + hello.ContentTableBytes, payload.Length);
            return new HostSession(
                process,
                listener,
                connected,
                hello,
                payload.AsSpan(Wire.HelloFixedBytes, hello.VocabularyBytes).ToArray(),
                payload.AsSpan(Wire.HelloFixedBytes + hello.VocabularyBytes).ToArray());
        }
        catch
        {
            channel?.Dispose();
            listener.Dispose();
            HostRun.Stop(process);
            process.Dispose();
            throw;
        }
    }

    private static byte[] ReceiveHello(Channel channel)
    {
        (MessageType type, int bytes) = channel.ReceiveHeader() ?? throw new EndOfStreamException("宿主没有握手就关了连接。");
        Assert.Equal(MessageType.Hello, type);
        byte[] payload = new byte[bytes];
        channel.ReceivePayload(payload);
        return payload;
    }

    public Outcome Play(string seed, int ascension, string character, int stepLimit, ulong runId, Func<ReceivedFrame, int> choose, Metering? metering = null)
    {
        return HostRun.Within(RunLimit, _process, () => PlayUnguarded(seed, ascension, character, stepLimit, runId, choose, metering), "打完一局");
    }

    private Outcome PlayUnguarded(string seed, int ascension, string character, int stepLimit, ulong runId, Func<ReceivedFrame, int> choose, Metering? metering)
    {
        byte[] start = new byte[Wire.StartRunBytes];
        new StartRun(seed, ascension, Array.IndexOf(Names, character), stepLimit, runId, Grant: 0, metering?.SegmentId ?? 0, metering?.LaunchId ?? 0).Write(start);
        _channel.Send(MessageType.StartRun, start);
        byte[] action = new byte[Wire.ActionBytes];
        byte[] quota = new byte[Wire.QuotaBytes];
        new QuotaGrant(1).Write(quota);
        int stepBytes = Wire.StepBytes(Hello.EntityLimit, Hello.CandidateLimit);
        while (true)
        {
            (MessageType type, int bytes) = _channel.ReceiveHeader() ?? throw new EndOfStreamException("宿主在一局当中关了连接。");
            byte[] payload = new byte[bytes];
            _channel.ReceivePayload(payload);
            switch (type)
            {
                case MessageType.Step:
                    Assert.Equal(stepBytes, bytes);
                    ReceivedFrame frame = new(payload, Hello.EntityLimit);
                    new ActionReply(choose(frame), frame.Globals[GlobalField.Step], metering?.GrantPerAction ?? 0).Write(action);
                    _channel.Send(MessageType.Action, action);
                    break;
                case MessageType.Receipt when metering != null:
                    Assert.Equal(Wire.ReceiptBytes, bytes);
                    metering.Receipts.Add(Receipt.Read(payload));
                    _channel.Send(MessageType.Quota, quota);
                    break;
                case MessageType.Outcome:
                    Assert.Equal(Wire.OutcomeBytes, bytes);
                    return Outcome.Read(payload);
                case MessageType.Fault:
                    throw new HostFaultException(Fault.Read(payload));
                default:
                    throw new InvalidDataException($"一局当中收到了 {type}。");
            }
        }
    }

    /// <summary>关掉连接；宿主应当正常退出。</summary>
    public void Close()
    {
        _channel.Dispose();
        Assert.Equal(0, WaitForExit());
    }

    /// <summary>关掉连接，不管宿主这时在哪里、怎样退出。</summary>
    public void Disconnect() => _channel.Dispose();

    public int WaitForExit()
    {
        if (!_process.WaitForExit(TimeSpan.FromSeconds(60)))
        {
            HostRun.Stop(_process);
            Assert.Fail("宿主没有在 60 秒内退出。");
        }
        return _process.ExitCode;
    }

    public void Dispose()
    {
        _channel.Dispose();
        _listener.Dispose();
        HostRun.Stop(_process);
        _process.Dispose();
    }
}

/// <summary>跑一次宿主的命令行，收它的退出码和输出。</summary>
internal sealed record HostRun(int ExitCode, string Output, string Error)
{
    private const string GameDirVariable = "NEOWMIND_GAME_DIR";

    public static HostRun Execute(string[] arguments, string? gameDir = null)
    {
        using Process process = Start(arguments, gameDir, capture: true);
        Task<string> output = process.StandardOutput.ReadToEndAsync();
        Task<string> error = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(TimeSpan.FromSeconds(120)))
        {
            Stop(process);
            Assert.Fail("宿主没有在 120 秒内退出。");
        }
        return new HostRun(process.ExitCode, output.Result, error.Result);
    }

    /// <summary>
    /// 在另一个线程上等宿主的一件事。宿主先退出了、或者过了时限，就把宿主停掉再报错：
    /// 连接随之断开，等着的那一头会醒，测试不会一直挂着。
    /// </summary>
    public static T Within<T>(TimeSpan limit, Process process, Func<T> wait, string what)
    {
        Task<T> task = Task.Run(wait);
        WaitHandle done = ((IAsyncResult)task).AsyncWaitHandle;
        Stopwatch elapsed = Stopwatch.StartNew();
        while (!done.WaitOne(TimeSpan.FromMilliseconds(20)))
        {
            if (process.HasExited)
            {
                // 宿主可能是发完最后一条消息才退出的：给读的那一头一点时间把它收完。
                if (!done.WaitOne(TimeSpan.FromSeconds(5)))
                {
                    throw new InvalidOperationException($"宿主没有{what}就退出了，退出码 {process.ExitCode}。");
                }
                break;
            }
            if (elapsed.Elapsed > limit)
            {
                Stop(process);
                throw new TimeoutException($"宿主没有在 {limit.TotalSeconds:0} 秒内{what}。");
            }
        }
        return task.GetAwaiter().GetResult();
    }

    public static void Stop(Process process)
    {
        if (!process.HasExited)
        {
            process.Kill(entireProcessTree: true);
            process.WaitForExit();
        }
    }

    public static Process Start(string[] arguments, string? gameDir, bool capture = false)
    {
        ProcessStartInfo start = new(HostBinary()) { RedirectStandardOutput = capture, RedirectStandardError = capture, UseShellExecute = false };
        foreach (string argument in arguments)
        {
            start.ArgumentList.Add(argument);
        }
        if (gameDir != null)
        {
            start.Environment[GameDirVariable] = gameDir;
        }
        else if (Environment.GetEnvironmentVariable(GameDirVariable) == null)
        {
            throw new InvalidOperationException($"先把环境变量 {GameDirVariable} 设成固定版本副本的游戏目录。");
        }
        return Process.Start(start) ?? throw new InvalidOperationException("起不了宿主进程。");
    }

    // 测试的输出目录是 host/NeowMind.Host.Tests/bin/<配置>/net9.0/linux-x64/，宿主在旁边那个工程的同名目录里。
    private static string HostBinary()
    {
        string output = AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar);
        string relative = Path.GetRelativePath(Path.GetFullPath(Path.Combine(output, "..", "..", "..")), output);
        string binary = Path.GetFullPath(Path.Combine(output, "..", "..", "..", "..", "..", "NeowMind.Host", "bin", relative, "neowmind-host"));
        return File.Exists(binary) ? binary : throw new FileNotFoundException("找不到宿主的可执行文件，先构建 NeowMind.Host。", binary);
    }
}

/// <summary>一个用完就删的临时目录。</summary>
internal sealed class TemporaryDirectory : IDisposable
{
    public string Path { get; } = Directory.CreateTempSubdirectory("neowmind-test-").FullName;

    public void Dispose()
    {
        Directory.Delete(Path, recursive: true);
    }
}
