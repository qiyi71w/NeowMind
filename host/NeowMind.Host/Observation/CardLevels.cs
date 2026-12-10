using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;
using NeowMind.Protocol;

namespace NeowMind.Host.Observation;

/// <summary>
/// 每张卡各升级级数的牌面：第 k 级是从游戏里这张卡的规范实例复制出来、照游戏的升级入口升了 k 次的实例（第 0 级不升）。
/// 内容表按它写每张卡各级的行；编码器拿一张牌此刻牌面上的数值变量和它同一张卡、同一升级级数的那一级比，两边用的是同一份。
/// 启动时建一次，之后只读。
///
/// 各级都用复制品，不读规范实例本身的数值变量：规范实例上的数值变量是头一次读时才建的，读了就改了规范实例的状态，
/// 而游戏会把规范实例原样放进可序列化的状态里（商店卡池），宿主要和实机的状态一致。复制只读规范实例的字段，
/// 复制品的数值变量、关键词、费用等都在复制品自己身上新建（<c>CardModel.DeepCloneFields</c>），升级也只动复制品。
/// </summary>
internal sealed class CardLevels
{
    private readonly Dictionary<ModelId, CardModel[]> _levels;

    private CardLevels(Dictionary<ModelId, CardModel[]> levels)
    {
        _levels = levels;
    }

    public static CardLevels Build()
    {
        Dictionary<ModelId, CardModel[]> levels = [];
        foreach (CardModel card in ModelDb.All.OfType<CardModel>())
        {
            CardModel[] byLevel = new CardModel[card.MaxUpgradeLevel + 1];
            for (int level = 0; level <= card.MaxUpgradeLevel; level++)
            {
                CardModel upgraded = card.ToMutable();
                for (int step = 0; step < level; step++)
                {
                    upgraded.UpgradeInternal();
                    upgraded.FinalizeUpgradeInternal();
                }
                byLevel[level] = upgraded;
            }
            levels[card.Id] = byLevel;
        }
        return new CardLevels(levels);
    }

    /// <summary>这张卡各级的牌面，从未升级起。</summary>
    public IReadOnlyList<CardModel> Of(CardModel card) => _levels[card.Id];

    /// <summary>
    /// 一张牌牌面上的数值变量相对同一张卡、同一升级级数（超过最高一级时按最高一级）的差：伤害变量、格挡变量各合一个数，其余的合一个数。
    /// 那一级没有的变量按 0 比。写进带牌记录的 <see cref="EntityValue.CardDamageChange" /> 起的三格。
    /// </summary>
    public void WriteChanges(CardModel card, Span<int> values)
    {
        CardModel[] byLevel = _levels[card.Id];
        DynamicVarSet reference = byLevel[Math.Min(card.CurrentUpgradeLevel, byLevel.Length - 1)].DynamicVars;
        decimal damage = 0;
        decimal block = 0;
        decimal other = 0;
        foreach (DynamicVar variable in card.DynamicVars.Values)
        {
            decimal change = variable.BaseValue - (reference.TryGetValue(variable.Name, out DynamicVar? level) ? level.BaseValue : 0m);
            switch (variable)
            {
                case DamageVar or CalculatedDamageVar or OstyDamageVar:
                    damage += change;
                    break;
                case BlockVar or CalculatedBlockVar:
                    block += change;
                    break;
                default:
                    other += change;
                    break;
            }
        }
        values[EntityValue.CardDamageChange] = (int)damage;
        values[EntityValue.CardBlockChange] = (int)block;
        values[EntityValue.CardOtherChange] = (int)other;
    }
}
