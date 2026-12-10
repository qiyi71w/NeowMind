using System.Security.Cryptography;
using Xunit;

namespace NeowMind.Host.Tests;

/// <summary>
/// replay 的两个输出（<c>--trace-out</c>、<c>--lockstep-out</c>）不能盖掉要重走的对局记录。
/// 输入是真宿主写下的记录：正常打完的那一局的完整记录，和下一局出错停下留下的半截记录。
/// </summary>
public class ReplayOutputTests(CrashedServe crashed) : IClassFixture<CrashedServe>
{
    public enum Input
    {
        Partial,
        Completed,
    }

    [Theory]
    [InlineData(Input.Partial, LockstepOutputTests.Alias.SamePath)]
    [InlineData(Input.Partial, LockstepOutputTests.Alias.SymbolicLink)]
    [InlineData(Input.Partial, LockstepOutputTests.Alias.HardLink)]
    [InlineData(Input.Partial, LockstepOutputTests.Alias.LinkedDirectoryThenParent)]
    [InlineData(Input.Completed, LockstepOutputTests.Alias.SamePath)]
    [InlineData(Input.Completed, LockstepOutputTests.Alias.SymbolicLink)]
    [InlineData(Input.Completed, LockstepOutputTests.Alias.HardLink)]
    [InlineData(Input.Completed, LockstepOutputTests.Alias.LinkedDirectoryThenParent)]
    public void 走向输出与要重走的记录是同一个文件时_写任何东西之前以用法错误拒绝_记录不变(Input input, LockstepOutputTests.Alias alias)
    {
        using TemporaryDirectory work = new();
        string record = input == Input.Partial ? crashed.Record : crashed.CompletedRecord;
        byte[] original = SHA256.HashData(File.ReadAllBytes(record));
        string output = LockstepOutputTests.AliasOf(record, alias, Path.Combine(work.Path, "alias"));

        HostRun replay = HostRun.Execute(["replay", "--record", record, "--trace-out", output]);

        Assert.True(replay.ExitCode == 2, $"退出码 {replay.ExitCode}\n{replay.Output}\n{replay.Error}");
        Assert.Contains("同一个文件", replay.Error, StringComparison.Ordinal);
        Assert.DoesNotContain("failure_", replay.Output, StringComparison.Ordinal);
        Assert.Equal(original, SHA256.HashData(File.ReadAllBytes(record)));
    }

    [Theory]
    [InlineData(LockstepOutputTests.Alias.SymbolicLink)]
    [InlineData(LockstepOutputTests.Alias.HardLink)]
    public void 整状态校验和输出与完整记录是同一个文件时_写任何东西之前以用法错误拒绝_记录不变_另一个输出不留下(LockstepOutputTests.Alias alias)
    {
        using TemporaryDirectory work = new();
        string record = crashed.CompletedRecord;
        byte[] original = SHA256.HashData(File.ReadAllBytes(record));
        string output = LockstepOutputTests.AliasOf(record, alias, Path.Combine(work.Path, "alias"));
        string trace = Path.Combine(work.Path, "replay.trace");

        HostRun replay = HostRun.Execute(["replay", "--record", record, "--trace-out", trace, "--lockstep-out", output]);

        Assert.True(replay.ExitCode == 2, $"退出码 {replay.ExitCode}\n{replay.Output}\n{replay.Error}");
        Assert.Contains("同一个文件", replay.Error, StringComparison.Ordinal);
        Assert.Equal(original, SHA256.HashData(File.ReadAllBytes(record)));
        Assert.False(File.Exists(trace));
    }

    [Fact]
    public void 两个输出是同一个文件时_写任何东西之前以用法错误拒绝_新建的文件删掉()
    {
        using TemporaryDirectory work = new();
        string trace = Path.Combine(work.Path, "out");
        string alias = Path.Combine(work.Path, "alias");
        File.CreateSymbolicLink(alias, "out");

        HostRun replay = HostRun.Execute(["replay", "--record", crashed.CompletedRecord, "--trace-out", trace, "--lockstep-out", alias]);

        Assert.True(replay.ExitCode == 2, $"退出码 {replay.ExitCode}\n{replay.Output}\n{replay.Error}");
        Assert.Contains("同一个文件", replay.Error, StringComparison.Ordinal);
        Assert.False(File.Exists(trace));
    }

    [Fact]
    public void 重走不一致或游戏起不来时_整状态校验和输出不写_已有的文件不变_不存在的不留下()
    {
        using TemporaryDirectory work = new();
        // 结局那一行的哈希改掉一位：摘要照样解析得了，重走到最后一行报不一致。
        string[] lines = File.ReadAllLines(crashed.CompletedStates);
        lines[^1] = lines[^1][..^1] + (lines[^1][^1] == '0' ? '1' : '0');
        string tampered = Path.Combine(work.Path, "tampered.states");
        File.WriteAllText(tampered, string.Join('\n', lines) + "\n");
        string existing = Path.Combine(work.Path, "existing.lockstep");
        File.WriteAllText(existing, "上一次留下的内容\n");
        byte[] before = SHA256.HashData(File.ReadAllBytes(existing));
        string missing = Path.Combine(work.Path, "missing.lockstep");
        string fakeGame = Path.Combine(work.Path, "no-game");
        Directory.CreateDirectory(fakeGame);

        foreach (string output in (ReadOnlySpan<string>)[existing, missing])
        {
            HostRun mismatch = HostRun.Execute(["replay", "--record", crashed.CompletedRecord, "--states", tampered, "--lockstep-out", output]);
            HostRun noGame = HostRun.Execute(["replay", "--record", crashed.CompletedRecord, "--lockstep-out", output], gameDir: fakeGame);

            Assert.True(mismatch.ExitCode == 10, $"{output}：退出码 {mismatch.ExitCode}\n{mismatch.Error}");
            Assert.Contains("房间状态摘要", mismatch.Error, StringComparison.Ordinal);
            Assert.True(noGame.ExitCode is not (0 or 2), $"{output}：退出码 {noGame.ExitCode}\n{noGame.Error}");
        }
        Assert.Equal(before, SHA256.HashData(File.ReadAllBytes(existing)));
        Assert.False(File.Exists(missing));
    }

    [Fact]
    public void 输出各自独立时照常重走_已有的输出文件先清空再写_记录不变()
    {
        using TemporaryDirectory work = new();
        const string stale = "上一次留下的内容\n";
        byte[] completed = SHA256.HashData(File.ReadAllBytes(crashed.CompletedRecord));
        byte[] partial = SHA256.HashData(File.ReadAllBytes(crashed.Record));
        string trace = Path.Combine(work.Path, "completed.trace");
        string lockstep = Path.Combine(work.Path, "completed.lockstep");
        string partialTrace = Path.Combine(work.Path, "partial.trace");
        foreach (string path in (ReadOnlySpan<string>)[trace, lockstep, partialTrace])
        {
            File.WriteAllText(path, string.Concat(Enumerable.Repeat(stale, 4096)));
        }

        HostRun full = HostRun.Execute(["replay", "--record", crashed.CompletedRecord, "--trace-out", trace, "--lockstep-out", lockstep]);
        HostRun cut = HostRun.Execute(["replay", "--record", crashed.Record, "--trace-out", partialTrace]);

        Assert.True(full.ExitCode == 0, full.Error);
        Assert.Contains("replay_identical", full.Output, StringComparison.Ordinal);
        Assert.True(cut.ExitCode == 13, cut.Error);
        Assert.Contains($"failure_not_reproduced steps={crashed.Steps} stopped_at=next_decision", cut.Output, StringComparison.Ordinal);
        foreach (string path in (ReadOnlySpan<string>)[trace, lockstep, partialTrace])
        {
            string written = File.ReadAllText(path);
            Assert.NotEmpty(written);
            Assert.DoesNotContain(stale, written, StringComparison.Ordinal);
            Assert.EndsWith("\n", written, StringComparison.Ordinal);
        }
        Assert.Equal(completed, SHA256.HashData(File.ReadAllBytes(crashed.CompletedRecord)));
        Assert.Equal(partial, SHA256.HashData(File.ReadAllBytes(crashed.Record)));
    }
}
