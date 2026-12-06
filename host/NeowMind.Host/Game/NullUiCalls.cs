using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Audio.Debug;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Models.Monsters;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Audio;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.Capstones;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Vfx.Utilities;
using MegaCrit.Sts2.Core.Runs;

namespace NeowMind.Host.Game;

/// <summary>
/// 几处规则代码在原版里直接调界面单例上的表现方法（音效、震屏、生物节点的动画、换贴图、关掉界面），不判空，也不在测试开关的分支里；
/// 宿主没有界面，这些单例是 null，执行到一半就抛空引用。作者确认的做法：只在列出的方法上，
/// 把对这几个表现方法的调用指令换成这里的静态方法——接收者是 null 时什么也不做（要返回值的给 null），否则照原样调。
/// 方法里别的指令一条不动。清单见 <see cref="Applied" />，设计文档里逐条列着。
/// </summary>
/// <remarks>
/// 两种不是"接收者判空"的：只给界面换的贴图（<see cref="LoadTexture" />）没有界面时不加载；
/// Trial 事件里只为摆界面才问"是不是本地玩家"的两处（<see cref="IsMeWithEventRoom" />），没有事件房间的界面时答不是——这两处判断里面只有界面表现。
/// </remarks>
internal static class NullUiCalls
{
    // 表现方法 → 判空的静态替身。
    private static readonly Dictionary<MethodInfo, MethodInfo> Replacements = new()
    {
        [AccessTools.Method(typeof(NDebugAudioManager), nameof(NDebugAudioManager.Play))] = AccessTools.Method(typeof(NullUiCalls), nameof(Play)),
        [AccessTools.Method(typeof(NDebugAudioManager), nameof(NDebugAudioManager.Stop))] = AccessTools.Method(typeof(NullUiCalls), nameof(Stop)),
        [AccessTools.Method(typeof(NGame), nameof(NGame.ScreenShakeTrauma))] = AccessTools.Method(typeof(NullUiCalls), nameof(ScreenShakeTrauma)),
        [AccessTools.Method(typeof(NGame), nameof(NGame.ScreenRumble))] = AccessTools.Method(typeof(NullUiCalls), nameof(ScreenRumble)),
        [AccessTools.Method(typeof(NAudioManager), nameof(NAudioManager.PlayOneShot), [typeof(string), typeof(float)])] = AccessTools.Method(typeof(NullUiCalls), nameof(PlayOneShot)),
        [AccessTools.Method(typeof(NCombatRoom), nameof(NCombatRoom.GetCreatureNode))] = AccessTools.Method(typeof(NullUiCalls), nameof(GetCreatureNode)),
        [AccessTools.Method(typeof(NCapstoneContainer), nameof(NCapstoneContainer.Close))] = AccessTools.Method(typeof(NullUiCalls), nameof(CloseCapstone)),
        [AccessTools.Method(typeof(NMapScreen), nameof(NMapScreen.Close))] = AccessTools.Method(typeof(NullUiCalls), nameof(CloseMap)),
        [typeof(ResourceLoader).GetMethods().Single(static method => method is { Name: nameof(ResourceLoader.Load), IsGenericMethodDefinition: true }).MakeGenericMethod(typeof(Texture2D))] =
            AccessTools.Method(typeof(NullUiCalls), nameof(LoadTexture)),
    };

    // Trial 里"是不是本地玩家"只用来决定摆不摆界面的那两个方法另用这一张：别的方法里这个判断管着规则上的事，不换。
    private static readonly Dictionary<MethodInfo, MethodInfo> TrialReplacements = new()
    {
        [AccessTools.Method(typeof(LocalContext), nameof(LocalContext.IsMe), [typeof(Player)])] = AccessTools.Method(typeof(NullUiCalls), nameof(IsMeWithEventRoom)),
    };

    // 要改的方法（有同名重载时给参数类型）和用哪一张替换表。异步方法改的是它的状态机。
    private static readonly (Type Type, string Method, Type[]? Parameters, Dictionary<MethodInfo, MethodInfo> Replacements)[] Targets =
    [
        (typeof(DenseVegetation), "Rest", null, Replacements),
        (typeof(JungleMazeAdventure), "SafetyInNumbers", null, Replacements),
        (typeof(PunchOff), "Nab", null, Replacements),
        (typeof(Amalgamator), "CombineStrikes", null, Replacements),
        (typeof(Amalgamator), "CombineDefends", null, Replacements),
        (typeof(Trial), "Accept", null, TrialReplacements),
        (typeof(Trial), "AddVfxAnchoredToPortrait", null, TrialReplacements),
        (typeof(Rocket), nameof(Rocket.BeforeDeath), [typeof(Creature)], Replacements),
        (typeof(Crusher), nameof(Crusher.BeforeDeath), [typeof(Creature)], Replacements),
        (typeof(SoulNexus), "AfterDeath", [typeof(Creature)], Replacements),
        (typeof(DecimillipedeSegment), "ReattachMove", null, Replacements),
        (typeof(RunManager), "AbandonInternal", null, Replacements),
    ];

    private static Dictionary<MethodInfo, MethodInfo> _active = Replacements;

    private static readonly List<string> AppliedList = [];

    private static int _replaced;

    public static IReadOnlyList<string> Applied => AppliedList;

    public static void Install()
    {
        Harmony harmony = new("neowmind.host.null-ui-calls");
        foreach ((Type type, string name, Type[]? parameters, Dictionary<MethodInfo, MethodInfo> replacements) in Targets)
        {
            MethodInfo method = AccessTools.DeclaredMethod(type, name, parameters)
                ?? throw new InvalidOperationException($"找不到要改表现调用的方法：{type.Name}.{name}");
            MethodBase patched = method.GetCustomAttribute<AsyncStateMachineAttribute>() == null ? method : AccessTools.AsyncMoveNext(method);
            _active = replacements;
            _replaced = 0;
            harmony.Patch(patched, transpiler: new HarmonyMethod(typeof(NullUiCalls), nameof(Transpile)));
            if (_replaced == 0)
            {
                throw new InvalidOperationException($"{type.Name}.{name} 里没有找到要换的表现调用：游戏版本变了？");
            }
            AppliedList.Add(replacements == TrialReplacements
                ? $"{type.Name}.{name}：{_replaced} 处只管摆界面的\"是不是本地玩家\"换成\"是本地玩家并且有事件房间的界面\""
                : $"{type.Name}.{name}：{_replaced} 处界面表现调用换成判空的调用（接收者是 null 时不做）");
        }
    }

    private static IEnumerable<CodeInstruction> Transpile(IEnumerable<CodeInstruction> instructions)
    {
        foreach (CodeInstruction instruction in instructions)
        {
            if ((instruction.opcode == OpCodes.Callvirt || instruction.opcode == OpCodes.Call)
                && instruction.operand is MethodInfo called
                && _active.TryGetValue(called, out MethodInfo? replacement))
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

    private static void PlayOneShot(NAudioManager? audio, string path, float volume)
    {
        audio?.PlayOneShot(path, volume);
    }

    private static NCreature? GetCreatureNode(NCombatRoom? room, Creature? creature)
    {
        return room?.GetCreatureNode(creature);
    }

    private static void CloseCapstone(NCapstoneContainer? container)
    {
        container?.Close();
    }

    private static void CloseMap(NMapScreen? map, bool animateOut)
    {
        map?.Close(animateOut);
    }

    // 只给界面上的生物换贴图：没有界面（没有 NGame）时不经引擎加载，给 null；拿到贴图的那一步找不到生物节点，什么也不做。
    private static Texture2D? LoadTexture(string path, string? typeHint, ResourceLoader.CacheMode cacheMode)
    {
        return NGame.Instance == null ? null : ResourceLoader.Load<Texture2D>(path, typeHint, cacheMode);
    }

    private static bool IsMeWithEventRoom(Player? player)
    {
        return NEventRoom.Instance != null && LocalContext.IsMe(player);
    }
}
