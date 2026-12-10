using System.Diagnostics;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Xunit;

namespace NeowMind.Host.Tests;

/// <summary>
/// 对拍重走（<c>neowmind-host lockstep</c>）的两个输出不能盖掉要比的记录，也不能互相盖掉。
/// 记录是测试自己造的：固定档案作开局档案，事件流里只有启动、开局和退到主菜单，没有玩家的输入。
/// </summary>
public class LockstepOutputTests
{
    private const string GameVersion = "v0.111.1";
    private const string MainAssemblySha256 = "3fb1fa1bf0249087b706a5d0f062a60579e2f5b08df4ee477ddd6f2607f654d5";
    private const string ProfileCopyFile = "modded/profile1/saves/progress.save";
    private const int UntilSeq = 2;

    public enum Alias
    {
        SamePath,
        SymbolicLink,
        HardLink,

        /// <summary>经一个不存在的目录再 <c>..</c> 回来：按字面收拢 <c>..</c> 时就是原件。</summary>
        MissingDirectoryThenParent,

        /// <summary>经一个指向别处的目录符号链接再 <c>..</c> 回来：按字面收拢时是原件，按物理路径解析时是另一处（不存在）。</summary>
        LinkedDirectoryThenParent,
    }

    [Theory]
    [InlineData(Alias.SamePath)]
    [InlineData(Alias.SymbolicLink)]
    [InlineData(Alias.HardLink)]
    [InlineData(Alias.MissingDirectoryThenParent)]
    [InlineData(Alias.LinkedDirectoryThenParent)]
    public void 输出与记录的事件流或档案副本的文件是同一个文件时_写任何东西之前以用法错误拒绝_原件不变(Alias alias)
    {
        using TemporaryDirectory work = new();
        string record = WriteRecord(work.Path);
        string[] inputs = [Path.Combine(record, "events.jsonl.gz"), Path.Combine(record, "profile_at_launch", "default", "1", ProfileCopyFile)];
        string independent = Path.Combine(work.Path, "independent.out");
        foreach (string input in inputs)
        {
            byte[] original = SHA256.HashData(File.ReadAllBytes(input));
            foreach (string flag in (ReadOnlySpan<string>)["--capture-out", "--frames-out"])
            {
                string output = AliasOf(input, alias, Path.Combine(work.Path, $"alias-{Guid.NewGuid():N}"));
                string other = flag == "--capture-out" ? "--frames-out" : "--capture-out";

                HostRun run = HostRun.Execute(["lockstep", "--record", record, "--until-seq", $"{UntilSeq}", flag, output, other, independent]);

                Assert.True(run.ExitCode == 2, $"{alias} {flag} → {input}：退出码 {run.ExitCode}\n{run.Error}");
                Assert.Contains("同一个文件", run.Error);
                Assert.Equal(original, SHA256.HashData(File.ReadAllBytes(input)));
                Assert.False(File.Exists(independent));
            }
        }
    }

    [Fact]
    public void 两个输出是同一个文件时_写任何东西之前以用法错误拒绝()
    {
        using TemporaryDirectory work = new();
        string record = WriteRecord(work.Path);
        string output = Path.Combine(work.Path, "out.jsonl");
        // 经指向同一目录的符号链接写的是同一个文件。
        string viaLink = Path.Combine(work.Path, "link", "out.jsonl");
        Directory.CreateSymbolicLink(Path.Combine(work.Path, "link"), work.Path);

        foreach (string frames in (ReadOnlySpan<string>)[output, viaLink])
        {
            HostRun run = HostRun.Execute(["lockstep", "--record", record, "--until-seq", $"{UntilSeq}", "--capture-out", output, "--frames-out", frames]);

            Assert.True(run.ExitCode == 2, $"{frames}：退出码 {run.ExitCode}\n{run.Error}");
            Assert.Contains("同一个文件", run.Error);
            Assert.False(File.Exists(output));
        }
    }

    [Fact]
    public void 两个还不存在的输出经悬空符号链接落到同一个文件时_以用法错误拒绝_新建的文件删掉_链接留着()
    {
        using TemporaryDirectory work = new();
        string record = WriteRecord(work.Path);
        // hop → real/deep，alias → hop/../out：按物理路径 alias 就是 real/out，按字面收拢是另一处。
        string real = Path.Combine(work.Path, "real");
        Directory.CreateDirectory(Path.Combine(real, "deep"));
        Directory.CreateSymbolicLink(Path.Combine(work.Path, "hop"), Path.Combine(real, "deep"));
        string alias = Path.Combine(work.Path, "alias");
        File.CreateSymbolicLink(alias, "hop/../out");
        string target = Path.Combine(real, "out");

        foreach ((string capture, string frames) in (ReadOnlySpan<(string, string)>)[(target, alias), (alias, target)])
        {
            HostRun run = HostRun.Execute(["lockstep", "--record", record, "--until-seq", $"{UntilSeq}", "--capture-out", capture, "--frames-out", frames]);

            Assert.True(run.ExitCode == 2, $"{capture} {frames}：退出码 {run.ExitCode}\n{run.Error}");
            Assert.Contains("同一个文件", run.Error);
            Assert.False(File.Exists(target));
            Assert.NotNull(new FileInfo(alias).LinkTarget);
        }
    }

    [Fact]
    public void 另一个输出是空路径时_以用法错误拒绝_不留下已经建好的输出_记录不变()
    {
        using TemporaryDirectory work = new();
        string record = WriteRecord(work.Path);
        string events = Path.Combine(record, "events.jsonl.gz");
        byte[] original = SHA256.HashData(File.ReadAllBytes(events));
        string capture = Path.Combine(work.Path, "host.jsonl");

        HostRun run = HostRun.Execute(["lockstep", "--record", record, "--until-seq", $"{UntilSeq}", "--capture-out", capture, "--frames-out", ""]);

        Assert.True(run.ExitCode == 2, $"退出码 {run.ExitCode}\n{run.Error}");
        Assert.Contains("--frames-out", run.Error);
        Assert.False(File.Exists(capture));
        Assert.Equal(original, SHA256.HashData(File.ReadAllBytes(events)));
    }

    [Fact]
    public void 两个输出各自独立时照常重走_比对输入有开头和结尾_帧哈希写出来_记录不变()
    {
        using TemporaryDirectory work = new();
        string record = WriteRecord(work.Path);
        string events = Path.Combine(record, "events.jsonl.gz");
        byte[] original = SHA256.HashData(File.ReadAllBytes(events));
        // 输出放在记录目录里、名字不同，不算同一个文件。
        string capture = Path.Combine(record, "host.jsonl");
        string frames = Path.Combine(work.Path, "frames.txt");

        HostRun run = HostRun.Execute(["lockstep", "--record", record, "--until-seq", $"{UntilSeq}", "--capture-out", capture, "--frames-out", frames]);

        Assert.True(run.ExitCode == 0, run.Error);
        Assert.Contains("lockstep_end reason=record_end", run.Output);
        JsonObject[] host = File.ReadAllLines(capture).Select(static line => JsonNode.Parse(line)!.AsObject()).ToArray();
        Assert.Equal("host_lockstep", host[0]["kind"]!.GetValue<string>());
        Assert.Equal(UntilSeq, host[0]["until_seq"]!.GetValue<int>());
        Assert.Equal("host_end", host[^1]["kind"]!.GetValue<string>());
        Assert.Equal("record_end", host[^1]["reason"]!.GetValue<string>());
        // 记录里没有输入：宿主停在第一个决策点上，一步也没走，帧哈希文件照样写出（空的）。
        Assert.Equal("", File.ReadAllText(frames));
        Assert.Equal(original, SHA256.HashData(File.ReadAllBytes(events)));
    }

    internal static string AliasOf(string target, Alias alias, string path)
    {
        string work = Path.GetDirectoryName(path)!;
        string backToTarget = Path.GetRelativePath(work, target);
        switch (alias)
        {
            case Alias.SamePath:
                return target;
            case Alias.SymbolicLink:
                File.CreateSymbolicLink(path, target);
                return path;
            case Alias.HardLink:
                using (Process link = Process.Start("ln", [target, path]))
                {
                    link.WaitForExit();
                    Assert.Equal(0, link.ExitCode);
                }
                return path;
            case Alias.MissingDirectoryThenParent:
                return $"{path}/../{backToTarget}";
            default:
                string elsewhere = Path.Combine(work, $"elsewhere-{Guid.NewGuid():N}", "sub");
                Directory.CreateDirectory(elsewhere);
                Directory.CreateSymbolicLink(path, elsewhere);
                return $"{path}/../{backToTarget}";
        }
    }

    // 一份没有玩家输入的对拍记录：开局档案是宿主写出的固定档案（按记录 mod 的布局放在 profile_at_launch/default/1/ 下）。
    private static string WriteRecord(string root)
    {
        string profile = Path.Combine(root, "profile");
        HostRun written = HostRun.Execute(["write-profile", "--out", profile]);
        Assert.True(written.ExitCode == 0, written.Error);
        string account = Path.Combine(profile, "appdata", "SlayTheSpire2", "default", "1");
        string record = Path.Combine(root, "record");
        JsonArray copies = [];
        foreach (string file in Directory.GetFiles(account, "*", SearchOption.AllDirectories).Order(StringComparer.Ordinal))
        {
            string relative = Path.GetRelativePath(account, file).Replace(Path.DirectorySeparatorChar, '/');
            string copy = Path.Combine(record, "profile_at_launch", "default", "1", relative);
            Directory.CreateDirectory(Path.GetDirectoryName(copy)!);
            File.Copy(file, copy);
            copies.Add(new JsonObject { ["path"] = $"default/1/{relative}", ["sha256"] = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(file))) });
        }
        Assert.Contains(copies, copy => copy!["path"]!.GetValue<string>() == $"default/1/{ProfileCopyFile}");
        JsonObject[] events =
        [
            new() { ["seq"] = 0, ["kind"] = "launch", ["run"] = -1, ["game"] = new JsonObject { ["version"] = GameVersion, ["main_assembly_sha256"] = MainAssemblySha256 }, ["profile_copy"] = copies, ["patches"] = new JsonArray() },
            new()
            {
                ["seq"] = 1, ["kind"] = "run_started", ["run"] = 0, ["from_save"] = false, ["loaded_mods"] = new JsonArray("NeowMindRecorder"),
                ["seed"] = "QT0UHE6L1110", ["character"] = "CHARACTER.IRONCLAD", ["ascension"] = 0, ["players"] = new JsonArray(new JsonObject { ["net_id"] = 1 }),
            },
            new() { ["seq"] = UntilSeq, ["kind"] = "main_menu", ["run"] = 0 },
        ];
        using (FileStream file = File.Create(Path.Combine(record, "events.jsonl.gz")))
        using (GZipStream gzip = new(file, CompressionLevel.Optimal))
        {
            foreach (JsonObject e in events)
            {
                gzip.Write(Encoding.UTF8.GetBytes(e.ToJsonString(new JsonSerializerOptions { WriteIndented = false }) + "\n"));
            }
        }
        return record;
    }
}
