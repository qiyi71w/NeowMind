using System.Runtime.InteropServices;
using NeowMind.Protocol;
using Xunit;

namespace NeowMind.Host.Tests;

/// <summary>
/// 一局当中出错停下的宿主留下的半截对局记录，和 replay 对它的三种判定。故障只用 serve 和 replay 都有的走向文件选项给出：
/// 走向文件的目标是写不进去的 /dev/full，打开时不出错，写这一局的第一行走向时才报磁盘满。serve 在第 0 步的动作选定、
/// 记进对局记录之后写第一行走向，所以故障在一次客户端决策之后。这些测试只验判定逻辑；局内由游戏状态决定的故障本机造不出来。
/// </summary>
public class PartialRecordTests(CrashedServe crashed) : IClassFixture<CrashedServe>
{
    [Fact]
    public void serve一局当中出错停下时_给定路径下留下这一局的半截对局记录_末行是这个错误_打完的那一局不写()
    {
        Assert.False(crashed.RecordAfterCompletedRun);
        Assert.Equal(1, crashed.ExitCode);
        Assert.Equal(FaultCode.Internal, crashed.Fault.Code);
        string[] lines = crashed.Lines;
        Assert.Equal("neowmind-run-record 1", lines[0]);
        Assert.Contains($"seed {CrashedServe.Seed}", lines);
        string[][] steps = lines.Where(static line => line.StartsWith("step ", StringComparison.Ordinal)).Select(static line => line.Split(' ')).ToArray();
        Assert.Equal(crashed.ClientDecisions, steps.Count(static step => step[2] == "client"));
        Assert.True(crashed.ClientDecisions >= 1);
        Assert.DoesNotContain(lines, static line => line.StartsWith("outcome ", StringComparison.Ordinal));
        Assert.Equal($"failure 1 {crashed.Fault.Message}", lines[^1]);
        Assert.StartsWith("写不了走向文件", crashed.Fault.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void 照半截记录重走_同一个故障条件下出了退出码和错误信息都相同的错_判为重现()
    {
        HostRun replay = HostRun.Execute(["replay", "--record", crashed.Record, "--trace-out", crashed.FailingTrace]);

        Assert.True(replay.ExitCode == 0, replay.Error);
        Assert.Contains($"failure_reproduced steps={crashed.Steps} exit_code=1 message={crashed.Fault.Message}", replay.Output, StringComparison.Ordinal);
    }

    [Fact]
    public void 照半截记录重走_不给故障条件_逐行核对走完记录里的每一步_到要下一个决策时判为没重现()
    {
        HostRun replay = HostRun.Execute(["replay", "--record", crashed.Record]);

        Assert.True(replay.ExitCode == 13, replay.Error);
        Assert.Contains($"failure_not_reproduced steps={crashed.Steps} stopped_at=next_decision recorded_exit_code=1 recorded_message={crashed.Fault.Message}", replay.Output, StringComparison.Ordinal);
    }

    [Fact]
    public void 照半截记录重走_出了信息不同的错_照这个错退出并打出记录里的那一个()
    {
        using TemporaryDirectory work = new();
        string other = Path.Combine(work.Path, "other.trace");
        File.CreateSymbolicLink(other, "/dev/full");

        HostRun replay = HostRun.Execute(["replay", "--record", crashed.Record, "--trace-out", other]);

        Assert.Equal(1, replay.ExitCode);
        Assert.Contains($"failure_differs recorded_exit_code=1 recorded_message={crashed.Fault.Message}", replay.Output, StringComparison.Ordinal);
        Assert.Contains("写不了走向文件", replay.Error, StringComparison.Ordinal);
        Assert.Contains(other, replay.Error, StringComparison.Ordinal);
    }

    [Fact]
    public async Task 照半截记录重走_同一个错在记录的各步核对完之前就出现_判为别的错_不判重现()
    {
        // 两边的走向文件是同一个命名管道。serve 在第 5 次客户端决策时读的一方关掉管道，答完这一步写走向时报 EPIPE；
        // replay 时读的一方一打开就关掉，重走在开头就出同一个错（同码同文：路径相同），比记录的故障点早得多。
        using TemporaryDirectory work = new();
        string traces = Path.Combine(work.Path, "traces");
        Directory.CreateDirectory(traces);
        string fifo = Path.Combine(traces, $"run-{1:x16}.trace");
        Assert.Equal(0, MakeFifo(fifo, Convert.ToUInt32("600", 8)));
        string record = Path.Combine(work.Path, "crash.record");
        Task<FileStream> reader = Task.Run(() => new FileStream(fifo, FileMode.Open, FileAccess.Read));
        int decisions = 0;
        using (HostSession session = HostSession.Start(work.Path, ["--trace-dir", traces, "--crash-record", record]))
        {
            Fault fault = Assert.Throws<HostFaultException>(() => session.Play(CrashedServe.Seed, 0, CrashedServe.Ironclad, stepLimit: 100, runId: 1, _ =>
            {
                if (++decisions == 5)
                {
                    CloseWhenOpen(reader);
                }
                return 0;
            })).Fault;
            Assert.StartsWith("写不了走向文件", fault.Message, StringComparison.Ordinal);
            Assert.Equal(1, session.WaitForExit());
        }
        string[] lines = File.ReadAllLines(record);
        int steps = lines.Count(static line => line.StartsWith("step ", StringComparison.Ordinal));
        Assert.Equal(5, lines.Count(static line => line.StartsWith("step ", StringComparison.Ordinal) && line.Split(' ')[2] == "client"));
        string message = lines[^1]["failure 1 ".Length..];

        Task closer = Task.Run(() => new FileStream(fifo, FileMode.Open, FileAccess.Read).Dispose());
        HostRun replay = HostRun.Execute(["replay", "--record", record, "--trace-out", fifo]);
        await closer;

        Assert.True(replay.ExitCode == 10, replay.Output + replay.Error);
        Assert.DoesNotContain("failure_reproduced", replay.Output, StringComparison.Ordinal);
        string line = Assert.Single(replay.Output.Split('\n'), static output => output.StartsWith("failure_differs early ", StringComparison.Ordinal));
        int replayed = int.Parse(line.Split(' ')[2]["steps=".Length..]);
        Assert.True(replayed < steps, line);
        Assert.Contains($"recorded_steps={steps} recorded_exit_code=1 recorded_message={message}", line, StringComparison.Ordinal);
        Assert.Contains(message, replay.Error, StringComparison.Ordinal);
    }

    // 宿主已经在等这一步的回答，管道早就两头都打开了：这里等的读端不会阻塞。
    private static void CloseWhenOpen(Task<FileStream> reader) => reader.Result.Dispose();

    [DllImport("libc", EntryPoint = "mkfifo", SetLastError = true)]
    private static extern int MakeFifo(string path, uint mode);

    [Fact]
    public void 半截记录写不出来时_宿主照常以原来的错误退出()
    {
        using TemporaryDirectory work = new();
        string traces = Path.Combine(work.Path, "traces");
        Directory.CreateDirectory(traces);
        File.CreateSymbolicLink(Path.Combine(traces, $"run-{1:x16}.trace"), "/dev/full");
        // 要写半截记录的目录所在的位置是一个普通文件：建不了目录。
        string blocker = Path.Combine(work.Path, "not-a-directory");
        File.WriteAllText(blocker, "");
        using HostSession session = HostSession.Start(work.Path, ["--trace-dir", traces, "--crash-record", Path.Combine(blocker, "crash.record")]);

        Fault fault = Assert.Throws<HostFaultException>(() => session.Play(CrashedServe.Seed, 0, CrashedServe.Ironclad, stepLimit: 100, runId: 1, static _ => 0)).Fault;

        Assert.Equal(FaultCode.Internal, fault.Code);
        Assert.StartsWith("写不了走向文件", fault.Message, StringComparison.Ordinal);
        Assert.Equal(1, session.WaitForExit());
    }

    [Fact]
    public void 开局请求被拒时不写半截记录_已开局还没有动作时出的错照样留档()
    {
        using (TemporaryDirectory work = new())
        {
            string record = Path.Combine(work.Path, "crash.record");
            using HostSession session = HostSession.Start(work.Path, ["--crash-record", record]);

            Fault fault = Assert.Throws<HostFaultException>(() => session.Play(CrashedServe.Seed, 11, CrashedServe.Ironclad, stepLimit: 100, runId: 1, static _ => 0)).Fault;

            Assert.Equal(FaultCode.Protocol, fault.Code);
            Assert.Contains("进阶 11 开不了", fault.Message, StringComparison.Ordinal);
            Assert.Equal(7, session.WaitForExit());
            Assert.False(File.Exists(record));
        }
        using (TemporaryDirectory work = new())
        {
            string record = Path.Combine(work.Path, "crash.record");
            // 实体记录上限只有两条：开局之后的第一帧就装不下，这一局还没有一步。
            using HostSession session = HostSession.Start(work.Path, ["--entity-limit", "2", "--crash-record", record]);

            Fault fault = Assert.Throws<HostFaultException>(() => session.Play(CrashedServe.Seed, 0, CrashedServe.Ironclad, stepLimit: 100, runId: 1, static _ => 0)).Fault;

            Assert.Equal(FaultCode.FrameCapacity, fault.Code);
            Assert.Equal(8, session.WaitForExit());
            string[] lines = File.ReadAllLines(record);
            Assert.DoesNotContain(lines, static line => line.StartsWith("step ", StringComparison.Ordinal));
            Assert.StartsWith("failure 8 第 0 步格式容量不足", lines[^1], StringComparison.Ordinal);
        }
    }

    [Fact]
    public void 半截记录的路径用不了时_原来的错误和退出码不变_空路径在开局前就拒绝()
    {
        using (TemporaryDirectory work = new())
        {
            // 根目录：没有上一级目录，也不能当文件写。
            using HostSession session = HostSession.Start(work.Path, ["--entity-limit", "2", "--crash-record", "/"]);

            Fault fault = Assert.Throws<HostFaultException>(() => session.Play(CrashedServe.Seed, 0, CrashedServe.Ironclad, stepLimit: 100, runId: 1, static _ => 0)).Fault;

            Assert.Equal(FaultCode.FrameCapacity, fault.Code);
            Assert.Equal(8, session.WaitForExit());
        }
        using (TemporaryDirectory work = new())
        {
            string blocker = Path.Combine(work.Path, "not-a-directory");
            File.WriteAllText(blocker, "");
            using HostSession session = HostSession.Start(work.Path, ["--crash-record", Path.Combine(blocker, "crash.record")]);

            Fault fault = Assert.Throws<HostFaultException>(() => session.Play(CrashedServe.Seed, 0, CrashedServe.Ironclad, stepLimit: 100, runId: 1, static frame => frame.Globals[GlobalField.CandidateCount])).Fault;

            Assert.Equal(FaultCode.Protocol, fault.Code);
            Assert.DoesNotContain("半截对局记录", fault.Message, StringComparison.Ordinal);
            Assert.Equal(7, session.WaitForExit());
        }
        using (TemporaryDirectory work = new())
        {
            HostRun run = HostRun.Execute(["serve", "--socket", Path.Combine(work.Path, "host.sock"), "--crash-record", ""]);

            Assert.Equal(2, run.ExitCode);
            Assert.Contains("--crash-record 不能是空路径", run.Error, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void 照半截记录重走_走向文件打不开时_照实际的错退出并打出记录里的那一个_不说成到了故障点()
    {
        using TemporaryDirectory work = new();

        // 走向文件的目标是一个目录。
        HostRun replay = HostRun.Execute(["replay", "--record", crashed.Record, "--trace-out", work.Path]);

        Assert.Equal(1, replay.ExitCode);
        Assert.Contains($"failure_differs before_start recorded_exit_code=1 recorded_message={crashed.Fault.Message}", replay.Output, StringComparison.Ordinal);
        Assert.DoesNotContain("failure_reproduced", replay.Output, StringComparison.Ordinal);
        Assert.Contains($"写不了 {work.Path}", replay.Error, StringComparison.Ordinal);
    }

    [Fact]
    public void 截在换行处的记录前缀_没有结局行也没有故障行_打开重走输出之前就判为不完整()
    {
        using TemporaryDirectory work = new();
        // 半截记录写到一半被打断、正好截在最后一步的换行处。
        string prefix = Path.Combine(work.Path, "cut.record");
        File.WriteAllLines(prefix, crashed.Lines[..^1]);
        string trace = Path.Combine(work.Path, "replay.trace");

        HostRun replay = HostRun.Execute(["replay", "--record", prefix, "--trace-out", trace]);

        Assert.Equal(10, replay.ExitCode);
        Assert.Contains("对局记录不完整", replay.Error, StringComparison.Ordinal);
        Assert.DoesNotContain("failure_", replay.Output, StringComparison.Ordinal);
        Assert.False(File.Exists(trace));
    }

    [Fact]
    public void 一局当中客户端断开连接时_宿主留下这一局的半截记录_以7退出()
    {
        using TemporaryDirectory work = new();
        string record = Path.Combine(work.Path, "crash.record");
        using HostSession session = HostSession.Start(work.Path, ["--crash-record", record]);
        int decisions = 0;

        // 第三次要决策时客户端不回答、关掉连接：宿主正停在一局当中等动作。
        Assert.ThrowsAny<Exception>(() => session.Play(CrashedServe.Seed, 0, CrashedServe.Ironclad, stepLimit: 100, runId: 1, _ =>
            ++decisions == 3 ? throw new InvalidOperationException("客户端走开了") : 0));
        session.Disconnect();

        Assert.Equal(7, session.WaitForExit());
        string[] lines = File.ReadAllLines(record);
        Assert.Equal(2, lines.Count(static line => line.StartsWith("step ", StringComparison.Ordinal) && line.Split(' ')[2] == "client"));
        Assert.StartsWith("failure 7 ", lines[^1], StringComparison.Ordinal);
    }
}

/// <summary>一次 serve：先正常打完一局，再打一局在写第一行走向时出错停下，留下半截对局记录。几条测试共用。</summary>
public sealed class CrashedServe : IDisposable
{
    public const string Seed = "YJEEMT76YSMP";
    public const string Ironclad = "model:CHARACTER.IRONCLAD";
    private const ulong CrashedRun = 1;

    private readonly TemporaryDirectory _work = new();

    public CrashedServe()
    {
        string traces = Path.Combine(_work.Path, "traces");
        Directory.CreateDirectory(traces);
        FailingTrace = Path.Combine(traces, $"run-{CrashedRun:x16}.trace");
        File.CreateSymbolicLink(FailingTrace, "/dev/full");
        Record = Path.Combine(_work.Path, "crashes", "host-01-0001.record");
        string records = Path.Combine(_work.Path, "records");
        CompletedRecord = Path.Combine(records, $"run-{0:x16}.record");
        string states = Path.Combine(_work.Path, "states");
        CompletedStates = Path.Combine(states, $"run-{0:x16}.states");
        using HostSession session = HostSession.Start(_work.Path, ["--trace-dir", traces, "--crash-record", Record, "--record-dir", records, "--state-dir", states]);
        session.Play(Seed, 0, Ironclad, stepLimit: 3, runId: 0, static _ => 0);
        RecordAfterCompletedRun = File.Exists(Record);
        Fault = Assert.Throws<HostFaultException>(() => session.Play(Seed, 0, Ironclad, stepLimit: 100, runId: CrashedRun, _ =>
        {
            ClientDecisions++;
            return 0;
        })).Fault;
        ExitCode = session.WaitForExit();
        Lines = File.ReadAllLines(Record);
        Steps = Lines.Count(static line => line.StartsWith("step ", StringComparison.Ordinal));
    }

    /// <summary>出错那一局的走向文件：指向 /dev/full 的链接。</summary>
    public string FailingTrace { get; }

    public string Record { get; }

    /// <summary>出错之前正常打完的那一局的完整对局记录。</summary>
    public string CompletedRecord { get; }

    /// <summary>那一局的房间状态摘要。</summary>
    public string CompletedStates { get; }

    /// <summary>正常打完第一局之后，半截记录的路径上有没有文件。</summary>
    public bool RecordAfterCompletedRun { get; }

    public Fault Fault { get; }

    public int ExitCode { get; }

    public int ClientDecisions { get; private set; }

    public string[] Lines { get; }

    /// <summary>半截记录里的步数。</summary>
    public int Steps { get; }

    public void Dispose() => _work.Dispose();
}
