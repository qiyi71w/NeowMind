using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;

namespace NeowMind.Host.Game;

/// <summary>换回实机分支后游戏会打开的界面，玩家在上面做什么由这里回答。</summary>
internal interface IPlayerAtScreens
{
    /// <summary>
    /// 奖励界面打开了。实机上游戏不等这块界面：交出奖励就去等这组奖励领完。
    /// 玩家点一项奖励是 <c>RewardsSetSynchronizer.SelectLocalReward</c>；离开一组不终结的奖励是 <c>SkipLocalRewardsSet</c>；
    /// 终结的一组（游戏只对战斗房间的奖励这样标）点"继续"是 <c>RunManager.ProceedFromTerminalRewardsScreen</c>，没领的留到离开房间时由游戏记为跳过。
    /// </summary>
    void RewardsShown(RewardsSet set, bool isTerminal);

    /// <summary>整包选牌：玩家选了第几包。</summary>
    Task<int> ChooseBundle(IReadOnlyList<IReadOnlyList<CardModel>> bundles);

    /// <summary>
    /// Crystal Sphere 小游戏的界面打开了。实机上玩家在界面上选工具（<c>SetTool</c>）、点格子（<c>CellClicked</c>），
    /// 占卜次数用完时小游戏自己结束、发奖励；游戏不等这块界面，等的是小游戏结束。
    /// </summary>
    void CrystalSphereShown(CrystalSphereMinigame game);
}

/// <summary>
/// 宿主没有界面节点。换回实机分支以后游戏会打开的几块界面，这里把打开它们的入口换成宿主的替身：
/// 玩家在这块界面上要做的选择交给 <see cref="Current" />。界面的画法、动画和输入一概没有；
/// 界面自己的代码在规则上另做的事（奖励界面进场时记见过）替身不重写，见设计文档"已知差异"。
/// </summary>
internal static class ScreenStandIns
{
    private static readonly AccessTools.FieldRef<NChooseABundleSelectionScreen, IReadOnlyList<IReadOnlyList<CardModel>>> Bundles =
        AccessTools.FieldRefAccess<NChooseABundleSelectionScreen, IReadOnlyList<IReadOnlyList<CardModel>>>("_bundles");

    private static readonly List<string> AppliedList = [];

    /// <summary>此刻替玩家回答的一方：一局里是那一局，核对时是核对的脚本。没有时游戏打开界面就是宿主出错。</summary>
    public static IPlayerAtScreens? Current { get; set; }

    public static IReadOnlyList<string> Applied => AppliedList;

    public static void Install()
    {
        Harmony harmony = new("neowmind.host.screens");
        Replace(harmony, AccessTools.Method(typeof(NRewardsScreen), nameof(NRewardsScreen.ShowScreen)), nameof(ShowRewards),
            "NRewardsScreen.ShowScreen：把这组奖励交给玩家一项项领或离开；返回值游戏不用。实机上界面进场时还把每一项记为见过，替身不记");
        Replace(harmony, AccessTools.Method(typeof(NChooseABundleSelectionScreen), nameof(NChooseABundleSelectionScreen.ShowScreen)), nameof(ShowBundles),
            "NChooseABundleSelectionScreen.ShowScreen：只记下这几包，给游戏一个不带引擎对象的替身");
        Replace(harmony, AccessTools.Method(typeof(NChooseABundleSelectionScreen), nameof(NChooseABundleSelectionScreen.CardsSelected)), nameof(BundleSelected),
            "NChooseABundleSelectionScreen.CardsSelected：玩家选的那一包");
        Replace(harmony, AccessTools.Method(typeof(NCrystalSphereScreen), nameof(NCrystalSphereScreen.ShowScreen)), nameof(ShowCrystalSphere),
            "NCrystalSphereScreen.ShowScreen：玩家一格格点到占卜次数用完（训练和评测里由写死的规则代打，对拍时照记录里的点击）；返回值游戏不用");
        Replace(harmony, AccessTools.Method(typeof(Trial), "DoubleDown"), nameof(ConfirmAbandon),
            "Trial.DoubleDown：原版弹出确认放弃这一局的弹窗；替身照弹窗上点\"确认\"走（RunManager.Abandon，玩家死亡）。点\"取消\"回到同一页，等于没选这一项");
    }

    private static void Replace(Harmony harmony, System.Reflection.MethodBase? original, string replacement, string description)
    {
        if (original == null)
        {
            throw new InvalidOperationException($"找不到要换成替身的界面入口：{description}");
        }
        harmony.Patch(original, prefix: new HarmonyMethod(typeof(ScreenStandIns), replacement));
        AppliedList.Add(description);
    }

    private static IPlayerAtScreens Player(string screen)
    {
        return Current ?? throw new HostFailure(ExitCode.Unexpected, $"游戏打开了{screen}，宿主这时没有替玩家回答的一方。");
    }

    // 实机上界面进场时还把每一项奖励记为见过（档案里的"已发现"）。那一步写在界面自己的代码里，替身不重写它，不记。
    private static bool ShowRewards(RewardsSet set, bool isTerminal, ref NRewardsScreen? __result)
    {
        Player("奖励界面").RewardsShown(set, isTerminal);
        __result = null;
        return false;
    }

    // 替身只装着这几包，不建引擎对象，也不让终结器拿它去释放引擎资源。
    private static bool ShowBundles(IReadOnlyList<IReadOnlyList<CardModel>> bundles, ref NChooseABundleSelectionScreen __result)
    {
        NChooseABundleSelectionScreen screen = (NChooseABundleSelectionScreen)RuntimeHelpers.GetUninitializedObject(typeof(NChooseABundleSelectionScreen));
        GC.SuppressFinalize(screen);
        Bundles(screen) = bundles;
        __result = screen;
        return false;
    }

    private static bool ShowCrystalSphere(CrystalSphereMinigame grid, ref NCrystalSphereScreen? __result)
    {
        Player("Crystal Sphere 小游戏的界面").CrystalSphereShown(grid);
        __result = null;
        return false;
    }

    // 选了这一项，就是在确认弹窗上点了"确认"：走弹窗"确认"按钮调的同一个入口（单人局里放弃这一局，杀死玩家）。
    private static bool ConfirmAbandon(ref Task __result)
    {
        RunManager.Instance.Abandon();
        __result = Task.CompletedTask;
        return false;
    }

    private static bool BundleSelected(NChooseABundleSelectionScreen __instance, ref Task<IEnumerable<IReadOnlyList<CardModel>>> __result)
    {
        __result = SelectedBundle(Bundles(__instance));
        return false;
    }

    private static async Task<IEnumerable<IReadOnlyList<CardModel>>> SelectedBundle(IReadOnlyList<IReadOnlyList<CardModel>> bundles)
    {
        int index = await Player("整包选牌的界面").ChooseBundle(bundles);
        return [bundles[index]];
    }
}
