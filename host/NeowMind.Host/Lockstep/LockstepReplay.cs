using System.Globalization;
using MegaCrit.Sts2.Core.Models;
using NeowMind.Host.Game;
using NeowMind.Host.Observation;
using NeowMind.Host.Session;
using NeowMind.Protocol;

namespace NeowMind.Host.Lockstep;

/// <summary>对拍重走一局怎么停下的：原因（<c>record_end</c>、或结局的名字），以及记录里还没走的第一个输入。</summary>
internal sealed record LockstepEnd(string Reason, RecordedInput? Next)
{
    public string NextSeq => Next?.Seq.ToString(CultureInfo.InvariantCulture) ?? "-";
}

/// <summary>
/// 对拍重走一局：照对拍记录里玩家的每一个输入走，在记录 mod 采集的同样时点采宿主一侧的状态，开头写 <c>host_lockstep</c>、
/// 结尾写 <c>host_end</c>。<c>lockstep</c> 命令用它；对拍的核对场景（<see cref="ScenarioChecks" />）也用它，另带布置。
/// </summary>
internal static class LockstepReplay
{
    /// <param name="cardLevels">进程启动时建好的各级牌面（见 <see cref="CardLevels" />）。</param>
    /// <param name="capture">给了就把宿主一侧的比对输入写到这里；不给就不采。</param>
    /// <param name="frames">给了就把每一步的帧哈希写到这里。</param>
    /// <param name="arrange">只给核对场景：开局之后、第一个决策点之前布置局面。<c>lockstep</c> 命令不给。</param>
    /// <exception cref="HostFailure">宿主没能照记录走下去：<c>host_end</c> 已经写好（原因 <c>failure</c>）。</exception>
    public static LockstepEnd Run(GameRuntime runtime, Vocabulary vocabulary, CardLevels cardLevels, LockstepRecord record, long untilSeq, FileStream? capture, FileStream? frames, Action<RunSession>? arrange = null)
    {
        CharacterModel character = ModelDb.AllCharacters.FirstOrDefault(candidate => candidate.Id.ToString() == record.Character)
            ?? throw new HostFailure(ExitCode.LockstepRecord, $"对拍记录里的角色 {record.Character} 不是一个可选的角色。");
        RunSession session = new(runtime, vocabulary, cardLevels, Wire.DefaultEntityLimit, Wire.DefaultCandidateLimit);

        using CaptureLog? log = capture == null ? null : new CaptureLog(capture);
        LockstepInputs inputs = new(record)
        {
            ApplyQueued = session.ApplyQueued,
            SelectRefusedReward = session.SelectRefusedReward,
            PurchaseRefused = session.PurchaseRefused,
        };
        LockstepHooks hooks = LockstepHooks.Install(log, inputs.OnAnchor);
        inputs.Hooks = hooks;
        try
        {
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
            RunHeader header = Commands.Header(vocabulary, Wire.DefaultEntityLimit, Wire.DefaultCandidateLimit, record.Seed, record.Ascension, character, int.MaxValue) with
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
                // 实机上自然通关的记录里，打赢最终 Boss 之后还有终结奖励和最后那个事件里玩家的输入：照记录走到游戏宣布通关。
                RunResult result = session.Play(header, character, runId: 0, inputs, expectedRecord: null, lockstep: false, arrange: arrange, finishRun: true);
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
                Finish(hooks, inputs, frames, "failure", failure.Message, steps);
                throw;
            }
            Finish(hooks, inputs, frames, reason, message, steps);
            return new LockstepEnd(reason, inputs.Next);
        }
        finally
        {
            hooks.Remove();
        }
    }

    private static void Finish(LockstepHooks hooks, LockstepInputs inputs, FileStream? frames, string reason, string? message, int steps)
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
        if (frames != null)
        {
            frames.Write(System.Text.Encoding.UTF8.GetBytes(inputs.Frames));
            frames.Flush();
        }
    }
}
