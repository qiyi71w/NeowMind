using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.TestSupport;

namespace NeowMind.Host.Game;

/// <summary>
/// 把测试开关换掉的规则分支换回实机那一支。宿主开着游戏的测试开关（见 <see cref="GameRuntime" />），
/// 这里在逐个点名的方法里，把读开关的那几处调用换成开关关着时读到的值：
/// <c>TestMode.IsOn</c> 读成 false，<c>TestMode.IsOff</c> 读成 true，<c>NonInteractiveMode.IsActive</c> 读成 false
/// （实机上开关关着，也不开 AutoSlay）；调 <c>TestMode.AssertOn()</c> 的改调它自己的一份拷贝，拷贝里读开关的那一处同样读成"关"。
/// 方法里别的指令一条不动。
/// </summary>
/// <remarks>
/// 每个方法里有几处读开关是写死的，换下来的处数对不上就不启动：游戏版本由主程序集的哈希钉死，对不上只能是这张清单错了。
/// 这里点名的方法就是设计文档"换回实机分支"一节清单里处理为"换回"的各行（一个方法一条）和表后另换回的那一处，
/// <c>neowmind-host list-interventions</c> 一并打印。
/// </remarks>
internal static class RealBranches
{
    private static readonly MethodInfo IsOn = AccessTools.PropertyGetter(typeof(TestMode), nameof(TestMode.IsOn));
    private static readonly MethodInfo IsOff = AccessTools.PropertyGetter(typeof(TestMode), nameof(TestMode.IsOff));
    private static readonly MethodInfo AssertOn = AccessTools.Method(typeof(TestMode), nameof(TestMode.AssertOn));
    private static readonly MethodInfo NonInteractive = AccessTools.PropertyGetter(typeof(NonInteractiveMode), nameof(NonInteractiveMode.IsActive));
    private static readonly MethodInfo AssertOnWhenOff = AccessTools.Method(typeof(RealBranches), nameof(AssertOnAsWhenOff));

    private static readonly List<string> AppliedList = [];
    private static int _readsReplaced;

    public static IReadOnlyList<string> Applied => AppliedList;

    public static void Apply()
    {
        Harmony harmony = new("neowmind.host.real-branches");

        // 先把 TestMode.AssertOn 拷进 AssertOnAsWhenOff，拷的时候把它读开关的那一处读成"关"。
        _readsReplaced = 0;
        Harmony.ReversePatch(AssertOn, new HarmonyMethod(AssertOnWhenOff), AccessTools.Method(typeof(RealBranches), nameof(ReadSwitchAsOff)));
        if (_readsReplaced != 1)
        {
            throw new InvalidOperationException($"TestMode.AssertOn 里读测试开关的应当是 1 处，实际换了 {_readsReplaced} 处。");
        }

        // 界面节点上的三处：前两处的真实分支要打开一块界面等玩家，界面那一头由 ScreenStandIns 替玩家回答。
        Flip(harmony, AccessTools.Method(typeof(CardSelectCmd), nameof(CardSelectCmd.FromChooseABundleScreen)), 1,
            "CardSelectCmd.FromChooseABundleScreen：打开整包选牌的界面等玩家选一包，选的是第几包同步出去（测试分支直接取第一包）");
        Flip(harmony, AccessTools.Method(typeof(RewardsSet), nameof(RewardsSet.Offer)), 1,
            "RewardsSet.Offer：把这组奖励交给奖励界面，等玩家领或离开（测试分支改问测试用的选择器，或者按顺序全领）");
        Flip(harmony, AccessTools.Method(typeof(LordsParasol), "PurchaseEverything"), 1,
            "LordsParasol.PurchaseEverything：先关掉地图和牌组按钮、等一帧、锁住商店界面，再买下全部商品（测试分支直接买）");

        // 随机数和生成。
        Flip(harmony, AccessTools.Method(typeof(MerchantPotionEntry), nameof(MerchantPotionEntry.CalcCost)), 1,
            "MerchantPotionEntry.CalcCost：药水价格乘上商店随机流抽的系数（测试分支只用稀有度的基础价，少抽一次）");
        Flip(harmony, AccessTools.Method(typeof(Cauldron), "GenerateRewards"), 1,
            "Cauldron.GenerateRewards：随机生成的药水奖励（测试分支是固定的几瓶）");
        Flip(harmony, AccessTools.Method(typeof(CallingBell), "GenerateRewards"), 1,
            "CallingBell.GenerateRewards：从遗物池按普通、罕见、稀有各抽一件（测试分支是固定的三件）");
        Flip(harmony, AccessTools.Method(typeof(ActModel), nameof(ActModel.GetRandomList)), 1,
            "ActModel.GetRandomList：单人时已解锁、但档案里还没发现过的另一幕直接选中（测试分支每一幕都抽）");
        Flip(harmony, AccessTools.Method(typeof(RunManager), nameof(RunManager.ShouldApplyTutorialModifications)), 1,
            "RunManager.ShouldApplyTutorialModifications：标准模式下按档案的发现顺序改 Boss 和房间（测试分支不改）");
        Flip(harmony, AccessTools.Method(typeof(RunManager), "TryGetRoomTypeForTutorial"), 1,
            "RunManager.TryGetRoomTypeForTutorial：新档第一局的第一个未指定地图点定为事件（测试分支不定）");
        Flip(harmony, AccessTools.Method(typeof(RestSiteOption), nameof(RestSiteOption.Generate)), 1,
            "RestSiteOption.Generate：休息点选项照常生成，不看测试用的生成钩子");

        // 簿记。
        Flip(harmony, AccessTools.Method(typeof(MerchantRoom), nameof(MerchantRoom.Exit)), 1,
            "MerchantRoom.Exit：离开商店时把各玩家的商店库存写进地图点历史（测试分支直接返回）");
        Flip(harmony, AccessTools.Method(typeof(RunManager), "UpdatePlayerStatsInMapPointHistory"), 1,
            "RunManager.UpdatePlayerStatsInMapPointHistory：离开地图点时把金币和生命写进地图点历史（测试分支直接返回）");
        Flip(harmony, AccessTools.Method(typeof(CardSelectCmd), nameof(CardSelectCmd.Reset)), 1,
            "CardSelectCmd.Reset：收尾时清掉上一局漏下的自动选牌器（测试分支留着，下一局的选牌会被它接管）");

        // 只给测试用的设定：实机上设置就抛出。
        Flip(harmony, AccessTools.PropertySetter(typeof(Slither), nameof(Slither.TestEnergyCostOverride)), 1,
            "Slither.TestEnergyCostOverride 的设置：抛出（测试分支允许设置，设了就绕过费用的随机抽取）");
        Flip(harmony, AccessTools.PropertySetter(typeof(SneckoOil), nameof(SneckoOil.TestEnergyCostOverride)), 1,
            "SneckoOil.TestEnergyCostOverride 的设置：同上");
        Flip(harmony, AccessTools.PropertySetter(typeof(ConfusedPower), nameof(ConfusedPower.TestEnergyCostOverride)), 1,
            "ConfusedPower.TestEnergyCostOverride 的设置：同上");
        Flip(harmony, AccessTools.Method(typeof(SneckoEye), nameof(SneckoEye.SetTestEnergyCostOverride)), 1,
            "SneckoEye.SetTestEnergyCostOverride：同上");
        Flip(harmony, AccessTools.Method(typeof(FakeSneckoEye), nameof(FakeSneckoEye.SetTestEnergyCostOverride)), 1,
            "FakeSneckoEye.SetTestEnergyCostOverride：同上");

        // 只对测试角色 Deprived 有区别。
        Flip(harmony, AccessTools.Method(typeof(LargeCapsule), "GetStrikeForCharacter"), 1,
            "LargeCapsule.GetStrikeForCharacter：从角色自己的卡池取打击（测试分支给测试角色换成 Ironclad 的）");
        Flip(harmony, AccessTools.Method(typeof(LargeCapsule), "GetDefendForCharacter"), 1,
            "LargeCapsule.GetDefendForCharacter：从角色自己的卡池取防御（同上）");
        Flip(harmony, AccessTools.Method(typeof(ScrollBoxes), "GetCardPool"), 1,
            "ScrollBoxes.GetCardPool：角色自己的卡池（同上）");

        // 出错时怎么停。LocManager.SmartFormat 的那一处换不了：它在带异常筛选的 catch 里，Harmony 生成不出这个方法的替身。
        Flip(harmony, AccessTools.Method(typeof(GameAction), nameof(GameAction.Execute)), 1,
            "GameAction.Execute：动作结束时状态不对，记错误日志后继续（测试分支抛出）");
    }

    // 异步方法的开关读在编译器生成的状态机里。
    private static void Flip(Harmony harmony, MethodBase? method, int reads, string description)
    {
        if (method == null)
        {
            throw new InvalidOperationException($"找不到要换回实机分支的方法：{description}");
        }
        MethodBase target = method.GetCustomAttribute<AsyncStateMachineAttribute>() != null
            ? AccessTools.AsyncMoveNext(method) ?? throw new InvalidOperationException($"找不到异步方法的状态机：{description}")
            : method;
        _readsReplaced = 0;
        harmony.Patch(target, transpiler: new HarmonyMethod(typeof(RealBranches), nameof(ReadSwitchAsOff)));
        if (_readsReplaced != reads)
        {
            throw new InvalidOperationException($"{method.DeclaringType?.Name}.{method.Name} 里读测试开关的应当是 {reads} 处，实际换了 {_readsReplaced} 处：{description}");
        }
        AppliedList.Add(description);
    }

    private static IEnumerable<CodeInstruction> ReadSwitchAsOff(IEnumerable<CodeInstruction> instructions)
    {
        foreach (CodeInstruction instruction in instructions)
        {
            CodeInstruction? replacement =
                instruction.Calls(IsOn) || instruction.Calls(NonInteractive) ? new CodeInstruction(OpCodes.Ldc_I4_0)
                : instruction.Calls(IsOff) ? new CodeInstruction(OpCodes.Ldc_I4_1)
                : instruction.Calls(AssertOn) ? new CodeInstruction(OpCodes.Call, AssertOnWhenOff)
                : null;
            if (replacement == null)
            {
                yield return instruction;
                continue;
            }
            _readsReplaced++;
            yield return replacement.MoveLabelsFrom(instruction).MoveBlocksFrom(instruction);
        }
    }

    // 启动时由 Harmony 换成 TestMode.AssertOn 的拷贝（见 Apply）。换上之前调到它就是宿主自己的错。
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void AssertOnAsWhenOff()
    {
        throw new InvalidOperationException("TestMode.AssertOn 的拷贝还没装上。");
    }
}
