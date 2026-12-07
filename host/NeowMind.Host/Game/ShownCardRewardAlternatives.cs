using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Rewards;

namespace NeowMind.Host.Game;

/// <summary>
/// 选牌奖励界面此刻摆出的替代选项（跳过、重抽等）。游戏点开选牌奖励时生成一份，交给界面，同一次领取里一直把这一份交给选择器；
/// 重抽（Driftwood）时游戏在 <c>CardReward.Populate</c> 里又生成一份，只交给界面的 <c>RefreshOptions</c>，没有界面时这一份被丢掉。
/// 这里在 <c>CardRewardAlternative.Generate</c> 返回时记下每一份，按它所属奖励的那份牌（游戏问选择器时给的同一个列表）存着，最近的一份就是界面此刻摆出的。
/// 只读返回值，不改它，也不另调游戏生成替代选项的代码。
/// </summary>
internal static class ShownCardRewardAlternatives
{
    private static readonly AccessTools.FieldRef<CardReward, List<CardCreationResult>> Cards =
        AccessTools.FieldRefAccess<CardReward, List<CardCreationResult>>("_cards");

    private static readonly ConditionalWeakTable<object, IReadOnlyList<CardRewardAlternative>> Latest = new();

    public static void Install()
    {
        Harmony harmony = new("neowmind.host.card-reward-alternatives");
        harmony.Patch(
            AccessTools.Method(typeof(CardRewardAlternative), nameof(CardRewardAlternative.Generate)),
            postfix: new HarmonyMethod(typeof(ShownCardRewardAlternatives), nameof(Record)));
    }

    /// <summary>游戏问选择器时给的这份牌所属的选牌奖励，界面此刻摆出的替代选项。</summary>
    public static IReadOnlyList<CardRewardAlternative> For(IReadOnlyList<CardCreationResult> cards)
    {
        return Latest.TryGetValue(cards, out IReadOnlyList<CardRewardAlternative>? shown)
            ? shown
            : throw new HostFailure(ExitCode.Unexpected, "游戏问选牌奖励之前没有为这份牌生成过替代选项。");
    }

    private static void Record(CardReward cardReward, IReadOnlyList<CardRewardAlternative> __result)
    {
        Latest.AddOrUpdate(Cards(cardReward), __result);
    }
}
