using System.Reflection;
using System.Reflection.Emit;
using HarmonyLib;
using MegaCrit.Sts2.Core.Audio.Debug;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Vfx.Utilities;

namespace NeowMind.Host.Game;

/// <summary>
/// 几个事件选项在原版里直接调界面单例上的表现方法（音效、震屏），不判空，也不在测试开关的分支里；
/// 宿主没有界面，这些单例是 null，选项执行到一半就抛空引用。作者确认的做法：只在列出的方法上，
/// 把对这几个表现方法的调用指令换成这里的静态方法——接收者是 null 时什么也不做，否则照原样调。方法里别的指令一条不动。
/// 清单见 <see cref="Applied" />，设计文档里逐条列着。
/// </summary>
internal static class NullUiCalls
{
    // 要改的方法：第一幕的三个事件选项（异步方法，改的是它的状态机）。
    private static readonly (Type Type, string Method)[] Targets =
    [
        (typeof(DenseVegetation), "Rest"),
        (typeof(JungleMazeAdventure), "SafetyInNumbers"),
        (typeof(PunchOff), "Nab"),
    ];

    // 表现方法 → 判空的静态替身。
    private static readonly Dictionary<MethodInfo, MethodInfo> Replacements = new()
    {
        [AccessTools.Method(typeof(NDebugAudioManager), nameof(NDebugAudioManager.Play))] = AccessTools.Method(typeof(NullUiCalls), nameof(Play)),
        [AccessTools.Method(typeof(NDebugAudioManager), nameof(NDebugAudioManager.Stop))] = AccessTools.Method(typeof(NullUiCalls), nameof(Stop)),
        [AccessTools.Method(typeof(NGame), nameof(NGame.ScreenShakeTrauma))] = AccessTools.Method(typeof(NullUiCalls), nameof(ScreenShakeTrauma)),
        [AccessTools.Method(typeof(NGame), nameof(NGame.ScreenRumble))] = AccessTools.Method(typeof(NullUiCalls), nameof(ScreenRumble)),
    };

    private static readonly List<string> AppliedList = [];

    private static int _replaced;

    public static IReadOnlyList<string> Applied => AppliedList;

    public static void Install()
    {
        Harmony harmony = new("neowmind.host.null-ui-calls");
        foreach ((Type type, string name) in Targets)
        {
            MethodInfo method = AccessTools.Method(type, name)
                ?? throw new InvalidOperationException($"找不到要改表现调用的方法：{type.Name}.{name}");
            _replaced = 0;
            harmony.Patch(AccessTools.AsyncMoveNext(method), transpiler: new HarmonyMethod(typeof(NullUiCalls), nameof(Transpile)));
            if (_replaced == 0)
            {
                throw new InvalidOperationException($"{type.Name}.{name} 里没有找到要换的表现调用：游戏版本变了？");
            }
            AppliedList.Add($"{type.Name}.{name}：{_replaced} 处音效、震屏调用换成判空的调用（接收者是 null 时不做）");
        }
    }

    private static IEnumerable<CodeInstruction> Transpile(IEnumerable<CodeInstruction> instructions)
    {
        foreach (CodeInstruction instruction in instructions)
        {
            if ((instruction.opcode == OpCodes.Callvirt || instruction.opcode == OpCodes.Call)
                && instruction.operand is MethodInfo called
                && Replacements.TryGetValue(called, out MethodInfo? replacement))
            {
                instruction.opcode = OpCodes.Call;
                instruction.operand = replacement;
                _replaced++;
            }
            yield return instruction;
        }
    }

    private static int Play(NDebugAudioManager? audio, string streamName, float volume, PitchVariance variance)
    {
        return audio?.Play(streamName, volume, variance) ?? 0;
    }

    private static void Stop(NDebugAudioManager? audio, int id, float fadeTime)
    {
        audio?.Stop(id, fadeTime);
    }

    private static void ScreenShakeTrauma(NGame? game, ShakeStrength strength)
    {
        game?.ScreenShakeTrauma(strength);
    }

    private static void ScreenRumble(NGame? game, ShakeStrength strength, ShakeDuration duration, RumbleStyle style)
    {
        game?.ScreenRumble(strength, duration, style);
    }
}
