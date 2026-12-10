using System.Globalization;
using System.Text;
using NeowMind.Protocol;

namespace NeowMind.Host.Session;

/// <summary>对局记录开头的那些行：这一局是在什么上面、用什么参数打的。</summary>
internal sealed record RunHeader
{
    public required string GameVersion { get; init; }
    public required string SteamBuildId { get; init; }
    public required string MainAssemblySha256 { get; init; }
    public required string VocabularySha256 { get; init; }
    public required string ProfileName { get; init; }
    public required string ProfileProgressSha256 { get; init; }
    public required string ProfileManifestSha256 { get; init; }
    public required int EntityLimit { get; init; }
    public required int CandidateLimit { get; init; }
    public required string Seed { get; init; }
    public required int Ascension { get; init; }

    /// <summary>角色的模型编号，例如 CHARACTER.IRONCLAD。</summary>
    public required string Character { get; init; }
    public required int StepLimit { get; init; }
}

/// <summary>
/// 公开的对局记录：一个文本文件，UTF-8，换行是 LF，每行"键 值…"。格式见设计文档。
/// 只带档案的名字和哈希，不带档案内容，也不带隐藏状态的摘要。
///
/// 一个动作的标识是"这一步截断前有几个候选动作、选了第几个"。候选动作的枚举顺序由宿主的代码和游戏状态确定，
/// 所以同一个 commit 构建的宿主拿同一份记录能重走；每步另带帧的哈希和动作的公开描述，重走时逐行核对。
/// </summary>
internal sealed class RunRecord
{
    public const string FirstLine = "neowmind-run-record 1";

    /// <summary>半截对局记录最后一行的键：宿主在这一局当中停下时的退出码和错误信息。</summary>
    public const string FailureKey = "failure";

    private readonly StringBuilder _text = new();
    private readonly string[]? _expected;
    private readonly bool _expectedEndsEarly;
    private int _lines;

    /// <param name="header">这一局的身份和参数。</param>
    /// <param name="expected">重走时给：原记录的各行，写下每一行时与它核对。</param>
    /// <param name="expectedEndsEarly">原记录是半截的：它的各行走完之后，这一局再写下的行（结局）不核对。</param>
    public RunRecord(RunHeader header, string[]? expected, bool expectedEndsEarly = false)
    {
        _expected = expected;
        _expectedEndsEarly = expectedEndsEarly;
        Append(FirstLine);
        Append($"format_version {Wire.FormatVersion}");
        Append($"game_version {header.GameVersion}");
        Append($"steam_build_id {header.SteamBuildId}");
        Append($"main_assembly_sha256 {header.MainAssemblySha256}");
        Append($"vocabulary_sha256 {header.VocabularySha256}");
        Append($"profile_name {header.ProfileName}");
        Append($"profile_progress_sha256 {header.ProfileProgressSha256}");
        Append($"profile_manifest_sha256 {header.ProfileManifestSha256}");
        Append(string.Create(CultureInfo.InvariantCulture, $"entity_limit {header.EntityLimit}"));
        Append(string.Create(CultureInfo.InvariantCulture, $"candidate_limit {header.CandidateLimit}"));
        Append($"seed {header.Seed}");
        Append(string.Create(CultureInfo.InvariantCulture, $"ascension {header.Ascension}"));
        Append($"character {header.Character}");
        Append(string.Create(CultureInfo.InvariantCulture, $"step_limit {header.StepLimit}"));
    }

    /// <summary>记一步。</summary>
    /// <param name="step">步序，从 0 起。</param>
    /// <param name="auto">是不是宿主自己走的（截断前只有一个候选动作）。</param>
    /// <param name="candidates">截断前的候选动作个数。</param>
    /// <param name="chosen">选了截断前列表里的第几个。</param>
    /// <param name="frameSha256">这一步的帧的 SHA-256。</param>
    /// <param name="label">所选动作的公开描述。</param>
    public void Step(int step, bool auto, int candidates, int chosen, ReadOnlySpan<byte> frameSha256, string label)
    {
        Append(string.Create(
            CultureInfo.InvariantCulture,
            $"step {step} {(auto ? "auto" : "client")} {candidates} {chosen} {Convert.ToHexStringLower(frameSha256)} {label}"));
    }

    /// <summary>
    /// 记 Crystal Sphere 小游戏里的一次点击。它不发给客户端（训练和评测里由写死的规则代打），仍是一个模拟步。
    /// 截断前的候选动作个数是格子数，选的是第几格；帧哈希换成点之前看得到的盘面的哈希。
    /// </summary>
    public void MinigameStep(int step, int cells, int chosen, ReadOnlySpan<byte> boardSha256, string label)
    {
        Append(string.Create(CultureInfo.InvariantCulture, $"step {step} minigame {cells} {chosen} {Convert.ToHexStringLower(boardSha256)} {label}"));
    }

    public void Outcome(Outcome outcome)
    {
        Append(string.Create(
            CultureInfo.InvariantCulture,
            $"outcome {EndReasonName(outcome.EndReason)} hp={outcome.Hp} max_hp={outcome.MaxHp} steps={outcome.Steps} client_decisions={outcome.ClientDecisions} act_index={outcome.ActIndex} total_floor={outcome.TotalFloor} act_floor={outcome.ActFloor} entered_second_act={Flag(outcome.EnteredSecondAct)} entered_third_act={Flag(outcome.EnteredThirdAct)} reached_final_boss={Flag(outcome.ReachedFinalBoss)} overflow_frames={outcome.OverflowFrames} max_entities={outcome.MaxEntitiesBeforeTruncation} max_candidates={outcome.MaxCandidatesBeforeTruncation} crystal_sphere_encounters={outcome.CrystalSphereEncounters} crystal_sphere_curses={outcome.CrystalSphereCurses} elites_fought={string.Join(',', outcome.ElitesFought)} elites_won={string.Join(',', outcome.ElitesWon)}"));
    }

    private static int Flag(bool value) => value ? 1 : 0;

    /// <summary>重走时：原记录的各行是不是都已写下、核对过了。</summary>
    public bool ExpectedAllChecked => _expected != null && _lines >= _expected.Length;

    public byte[] ToBytes()
    {
        // 原记录还有没核对到的行：重走提前结束了。多出来的行在写下时已经报过（半截的原记录除外）。
        if (_expected != null && _lines < _expected.Length)
        {
            throw new HostFailure(ExitCode.ReplayMismatch, $"重走在第 {_lines} 行结束，原记录有 {_expected.Length} 行，下一行是：{_expected[_lines]}");
        }
        return Encoding.UTF8.GetBytes(_text.ToString());
    }

    /// <summary>
    /// 半截对局记录：这一局到停下为止已经写下的各行（记录头和已做的每一步），末尾一行是停下时的退出码和错误信息，没有结局行。
    /// </summary>
    public byte[] ToPartialBytes(ExitCode code, string message)
    {
        return Encoding.UTF8.GetBytes(string.Create(CultureInfo.InvariantCulture, $"{_text}{FailureKey} {(int)code} {EscapeMessage(message)}\n"));
    }

    /// <summary>错误信息写成一行：反斜杠、换行和回车转义。重走时拿同样写法的信息和记录里的比。</summary>
    public static string EscapeMessage(string message)
    {
        return message.Replace("\\", "\\\\", StringComparison.Ordinal).Replace("\n", "\\n", StringComparison.Ordinal).Replace("\r", "\\r", StringComparison.Ordinal);
    }

    public static string EndReasonName(EndReason reason)
    {
        return reason switch
        {
            EndReason.Victory => "victory",
            EndReason.Death => "death",
            EndReason.StepLimit => "step_limit",
            _ => throw new ArgumentOutOfRangeException(nameof(reason), reason, "这一局还没有结局。"),
        };
    }

    private void Append(string line)
    {
        if (_expected != null && (_lines < _expected.Length || !_expectedEndsEarly))
        {
            if (_lines >= _expected.Length)
            {
                throw new HostFailure(ExitCode.ReplayMismatch, $"原记录只有 {_expected.Length} 行，重走多出一行：{line}");
            }
            if (!string.Equals(_expected[_lines], line, StringComparison.Ordinal))
            {
                throw new HostFailure(ExitCode.ReplayMismatch, $"第 {_lines + 1} 行不同。\n  原记录：{_expected[_lines]}\n  重走：  {line}");
            }
        }
        _text.Append(line).Append('\n');
        _lines++;
    }
}

/// <summary>半截对局记录最后一行记的故障：退出码和转义成一行的错误信息。</summary>
internal sealed record RecordedFailure(int ExitCode, string Message)
{
    public override string ToString() => string.Create(CultureInfo.InvariantCulture, $"recorded_exit_code={ExitCode} recorded_message={Message}");
}

/// <summary>
/// 读回来的对局记录：开局参数、两个上限、每一步选的下标，和原样的各行。
/// 半截对局记录（宿主在一局当中出错停下时写的）没有结局行，最后一行是 <see cref="RunRecord.FailureKey" />：它不算在 <see cref="Lines" /> 里，放在 <see cref="Failure" />。
/// </summary>
internal sealed class RecordedRun
{
    private RecordedRun(string[] lines, Dictionary<string, string> header, List<int> choices, RecordedFailure? failure)
    {
        Lines = lines;
        Seed = Required(header, "seed");
        Ascension = Int(header, "ascension");
        Character = Required(header, "character");
        StepLimit = Int(header, "step_limit");
        EntityLimit = Int(header, "entity_limit");
        CandidateLimit = Int(header, "candidate_limit");
        Choices = choices;
        Failure = failure;
    }

    /// <summary>要逐行核对的各行（半截记录不含最后那一行故障）。</summary>
    public string[] Lines { get; }

    public string Seed { get; }

    public int Ascension { get; }

    public string Character { get; }

    public int StepLimit { get; }

    public int EntityLimit { get; }

    public int CandidateLimit { get; }

    /// <summary>第 i 步选的是截断前候选动作列表里的第几个。</summary>
    public IReadOnlyList<int> Choices { get; }

    /// <summary>半截记录记下的故障；完整的记录是 null。</summary>
    public RecordedFailure? Failure { get; }

    public static RecordedRun Parse(byte[] bytes)
    {
        string text = Encoding.UTF8.GetString(bytes);
        if (!text.EndsWith('\n'))
        {
            throw new HostFailure(ExitCode.ReplayMismatch, "对局记录不完整：最后一行没有换行。");
        }
        string[] lines = text[..^1].Split('\n');
        if (lines[0] != RunRecord.FirstLine)
        {
            throw new HostFailure(ExitCode.ReplayMismatch, $"不是这个版本的对局记录：第一行是 {lines[0]}，应为 {RunRecord.FirstLine}。");
        }
        RecordedFailure? failure = null;
        if (lines[^1].StartsWith(RunRecord.FailureKey + " ", StringComparison.Ordinal))
        {
            string[] parts = lines[^1].Split(' ', 3);
            if (parts.Length < 3 || !int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out int code))
            {
                throw new HostFailure(ExitCode.ReplayMismatch, $"半截对局记录最后一行读不懂：{lines[^1]}");
            }
            failure = new RecordedFailure(code, parts[2]);
            lines = lines[..^1];
        }
        else if (!lines[^1].StartsWith("outcome ", StringComparison.Ordinal))
        {
            // 写到一半就断了的记录可能正好截在某一行的换行处：没有结局行也没有故障行就不是一份写完了的记录。
            throw new HostFailure(ExitCode.ReplayMismatch, $"对局记录不完整：最后一行既不是结局（outcome）也不是故障（{RunRecord.FailureKey}）：{lines[^1]}");
        }
        Dictionary<string, string> header = new(StringComparer.Ordinal);
        List<int> choices = [];
        foreach (string line in lines.AsSpan(1))
        {
            string[] parts = line.Split(' ', 6);
            if (parts[0] == "step")
            {
                if (parts.Length < 6 || !int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out int step) || step != choices.Count
                    || !int.TryParse(parts[4], NumberStyles.None, CultureInfo.InvariantCulture, out int chosen))
                {
                    throw new HostFailure(ExitCode.ReplayMismatch, $"对局记录里这一行读不懂：{line}");
                }
                choices.Add(chosen);
            }
            else if (parts.Length >= 2)
            {
                header[parts[0]] = line[(parts[0].Length + 1)..];
            }
        }
        return new RecordedRun(lines, header, choices, failure);
    }

    private static string Required(Dictionary<string, string> header, string key)
    {
        return header.TryGetValue(key, out string? value) ? value : throw new HostFailure(ExitCode.ReplayMismatch, $"对局记录缺 {key} 这一行。");
    }

    private static int Int(Dictionary<string, string> header, string key)
    {
        return int.TryParse(Required(header, key), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out int value)
            ? value
            : throw new HostFailure(ExitCode.ReplayMismatch, $"对局记录里 {key} 不是整数。");
    }
}
