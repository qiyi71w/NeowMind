using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;

namespace NeowMind.Host.Game;

/// <summary>
/// 动作执行器在测试开关下走的那一支和实机那一支，只在一个动作执行出错时分开：实机记一条错误日志，接着执行下一个动作；
/// 测试开关下异常从执行器里抛出去，执行器停下，之后再没有动作执行。这一支换不回实机那一支（那一支逐帧等引擎）。
/// </summary>
/// <remarks>
/// 已知会走到出错的只有一种情形：一个动作完成的那一刻（设置完成结果时），等它完成的回合流程就地接着跑并结束了战斗；
/// 战斗结束时游戏把队列里不在执行状态的战斗动作逐个取消并移出队列，这个已经完成的动作也在其中。
/// 动作回到自己的收尾里从队列弹出自己时，队列里已经没有它，游戏抛出。
/// 这里在弹出之前判断：要弹的动作已经被取消，就直接返回。游戏每处取消队列里的动作都随即把它移出队列，所以它此刻不在任何队列里，
/// 原方法只会抛出。实机上这个异常跳过的收尾，战斗结束时已经做过（队列变动的通知、"队列空了"的检查）；
/// 动作的状态已是取消，两支的执行器都不为它发"动作执行完"。
/// </remarks>
internal static class CanceledActionPop
{
    public const string Description =
        "ActionQueueSet.PopAction：要弹的动作已被取消（随即移出了队列）时直接返回（原方法抛出；实机执行器记日志后照常往下走，测试开关下的执行器因此停下）";

    public static void Install()
    {
        Harmony harmony = new("neowmind.host.canceled-action-pop");
        harmony.Patch(
            AccessTools.Method(typeof(ActionQueueSet), "PopAction", [typeof(GameAction)])
                ?? throw new HostFailure(ExitCode.Unexpected, "找不到 ActionQueueSet.PopAction。"),
            prefix: new HarmonyMethod(typeof(CanceledActionPop), nameof(PopUnlessCanceled)));
    }

    private static bool PopUnlessCanceled(GameAction action)
    {
        return action.State != GameActionState.Canceled;
    }
}
