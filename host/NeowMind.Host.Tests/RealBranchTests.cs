using System.Text.Json.Nodes;
using NeowMind.Protocol;
using Xunit;

namespace NeowMind.Host.Tests;

/// <summary>
/// 换回实机分支的各处：在布置好的局面里走到那一处，看到的是只有实机分支才有的结果。
/// 局面由 <c>neowmind-host check-branch</c> 布置，清单见设计文档"换回实机分支"一节。
/// </summary>
public class RealBranchTests
{
    private const string Ironclad = "model:CHARACTER.IRONCLAD";

    private static JsonObject Check(string site)
    {
        HostRun run = HostRun.Execute(["check-branch", "--site", site]);
        Assert.True(run.ExitCode == 0, run.Error);
        return JsonNode.Parse(run.Output.Trim().Split('\n')[^1])!.AsObject();
    }

    private static string[] Strings(JsonNode? node) => node!.AsArray().Select(static item => item!.GetValue<string>()).ToArray();

    private static int[] Ints(JsonNode? node) => node!.AsArray().Select(static item => item!.GetValue<int>()).ToArray();

    // ---------- 界面节点上的几处 ----------

    [Fact]
    public void 整包选牌_选第二包时牌组里加进来的恰好是第二包的那几张()
    {
        JsonObject facts = Check("bundle");

        JsonArray bundles = facts["bundles"]!.AsArray();
        Assert.Equal(2, bundles.Count);
        Assert.NotEqual(Strings(bundles[0]), Strings(bundles[1]));
        Assert.Equal(Strings(bundles[1]), Strings(facts["added_to_deck"]));
        Assert.True(facts["added_are_chosen_instances"]!.GetValue<bool>());
    }

    [Fact]
    public void 整包选牌经协议问客户端_每包一个选项一个候选动作_包里的牌是这个选项的成员()
    {
        using TemporaryDirectory work = new();
        using HostSession session = HostSession.Start(work.Path, []);
        List<string[]> bundles = [];

        // 这个种子在进阶 10 上的 Neow 选项里有 SCROLL_BOXES。
        session.Play("QT0UHE6L1110", 10, Ironclad, stepLimit: 3, runId: 1, frame =>
        {
            int occasion = frame.Globals[GlobalField.Occasion];
            if (occasion == (int)Occasion.EventOption && bundles.Count == 0)
            {
                return frame.Entities(EntityKind.Option).FindIndex(option => session.Names[option[EntityField.VocabularyId]].EndsWith(".SCROLL_BOXES", StringComparison.Ordinal));
            }
            if (occasion != (int)Occasion.Bundle)
            {
                return 0;
            }
            Assert.Equal(Wire.UnknownId, frame.Globals[GlobalField.SelectionSource]);
            Assert.Equal((int)SelectionPurpose.Obtain, frame.Globals[GlobalField.SelectionPurpose]);
            Assert.Equal((1, 1), (frame.Globals[GlobalField.SelectionMin], frame.Globals[GlobalField.SelectionMax]));
            int[][] entities = Enumerable.Range(0, frame.Globals[GlobalField.EntityCount]).Select(frame.Entity).ToArray();
            foreach (int[] candidate in frame.Candidates())
            {
                Assert.Equal((int)CandidateCategory.PickOption, candidate[CandidateField.Category]);
                int option = candidate[CandidateField.FirstPointer];
                Assert.Equal((int)EntityKind.Option, entities[option][EntityField.Kind]);
                bundles.Add(entities
                    .Where(entity => entity[EntityField.Kind] == (int)EntityKind.OptionMember && entity[EntityField.Owner] == option)
                    .SelectMany(entity => Enumerable.Repeat(session.Names[entity[EntityField.VocabularyId]], entity[EntityField.FirstValue + EntityValue.MemberCount]))
                    .ToArray());
            }
            return 1;
        });
        session.Close();

        // 与 check-branch 布置出来的两包相同（同一个种子的奖励随机流）。
        Assert.Equal(2, bundles.Count);
        Assert.Equal(["model:CARD.PERFECTED_STRIKE", "model:CARD.SHRUG_IT_OFF", "model:CARD.VICIOUS"], bundles[0].Order(StringComparer.Ordinal));
        Assert.Equal(["model:CARD.INFERNO", "model:CARD.MOLTEN_FIST", "model:CARD.TREMBLE"], bundles[1].Order(StringComparer.Ordinal));
    }

    [Fact]
    public void 奖励界面打开后_玩家可以不领就离开()
    {
        JsonObject facts = Check("rewards");

        Assert.Equal(1, facts["screens_shown"]!.GetValue<int>());
        Assert.False(facts["taken"]!.GetValue<bool>());
    }

    [Fact]
    public void LordsParasol走实机分支_买之前先有两段等待_再买下全部商品并删一张牌()
    {
        JsonObject facts = Check("lords-parasol");

        // 每买一件等 0.25 秒是两支都有的；买之前的 0.75 秒和 1 秒只有实机分支有（宿主里都不真等）。
        float[] waits = facts["waits"]!.AsArray().Select(static wait => wait!.GetValue<float>()).ToArray();
        int purchases = facts["card_entries"]!.GetValue<int>() + facts["relic_entries"]!.GetValue<int>() + facts["potion_entries"]!.GetValue<int>();
        Assert.Equal([0.75f, 1f, .. Enumerable.Repeat(0.25f, purchases)], waits);
        Assert.Equal(0, facts["stocked_left"]!.GetValue<int>());
        Assert.Equal(0, facts["gold_change"]!.GetValue<int>());
        Assert.Equal(facts["card_entries"]!.GetValue<int>() - 1, facts["deck_change"]!.GetValue<int>());
        Assert.Equal(facts["potion_entries"]!.GetValue<int>(), facts["potions"]!.GetValue<int>());
    }

    // ---------- 随机数和生成 ----------

    [Fact]
    public void 药水价格由商店随机流抽系数()
    {
        JsonObject facts = Check("merchant-potion");

        Assert.Equal(1, facts["shops_draws_for_one_price"]!.GetValue<int>());
        JsonArray prices = facts["prices"]!.AsArray();
        foreach (JsonNode? price in prices)
        {
            int basePrice = price!["base"]!.GetValue<int>();
            Assert.InRange(price["cost"]!.GetValue<int>(), (int)Math.Floor(basePrice * 0.95), (int)Math.Ceiling(basePrice * 1.05));
        }
        Assert.Contains(prices, static price => price!["cost"]!.GetValue<int>() != price["base"]!.GetValue<int>());
    }

    [Fact]
    public void Cauldron的药水奖励由奖励随机流现抽()
    {
        JsonObject facts = Check("cauldron");

        Assert.True(facts["rewards_draws"]!.GetValue<int>() > 0);
        Assert.NotEqual(Strings(facts["test_potions"]), Strings(facts["offered"]));
    }

    [Fact]
    public void CallingBell从遗物池按普通罕见稀有各抽一件()
    {
        JsonObject facts = Check("calling-bell");

        Assert.Equal(["Common", "Uncommon", "Rare"], Strings(facts["rarities"]));
        Assert.NotEqual(["RELIC.ANCHOR", "RELIC.GREMLIN_HORN", "RELIC.MUMMIFIED_HAND"], Strings(facts["offered"]));
    }

    [Fact]
    public void 档案里没发现过的另一个第一幕_每个种子都直接选中()
    {
        JsonObject facts = Check("act-list");

        Assert.All(Strings(facts["without_underdocks_discovered"]), static act => Assert.Equal("ACT.UNDERDOCKS", act));
        Assert.Contains("ACT.OVERGROWTH", Strings(facts["fixed_profile"]));
    }

    [Fact]
    public void 第一幕排在发现顺序最后的Boss没见过时_Boss定成它()
    {
        JsonObject facts = Check("discovery-order");

        string[] fixedProfile = Strings(facts["fixed_profile"]);
        string[] arranged = Strings(facts["last_bosses_unseen"]);
        for (int i = 0; i < arranged.Length; i++)
        {
            string act = fixedProfile[i].Split(' ')[0];
            Assert.Equal(act == "ACT.OVERGROWTH" ? "ACT.OVERGROWTH ENCOUNTER.THE_KIN_BOSS" : fixedProfile[i], arranged[i]);
        }
        Assert.Contains(fixedProfile, static actAndBoss => actAndBoss.StartsWith("ACT.OVERGROWTH ", StringComparison.Ordinal) && !actAndBoss.EndsWith(" ENCOUNTER.THE_KIN_BOSS", StringComparison.Ordinal));
    }

    [Fact]
    public void 一局都没打过时_未指定的地图点定为事件()
    {
        JsonObject facts = Check("tutorial-room");

        Assert.Equal("0", facts["no_runs_yet_number_of_runs"]!.GetValue<string>());
        Assert.Equal("Event", facts["no_runs_yet"]!.GetValue<string>());
        Assert.Equal("Unassigned", facts["fixed_profile"]!.GetValue<string>());
    }

    // ---------- 簿记 ----------

    [Fact]
    public void 离开商店时没买的商品写进地图点历史()
    {
        JsonObject facts = Check("merchant-exit");

        Assert.True(facts["stocked_cards"]!.GetValue<int>() > 0);
        Assert.Equal(facts["stocked_cards"]!.GetValue<int>(), facts["history_card_choices"]!.GetValue<int>());
        Assert.Equal(facts["stocked_relics"]!.GetValue<int>(), facts["history_relic_choices"]!.GetValue<int>());
        Assert.Equal(facts["stocked_potions"]!.GetValue<int>(), facts["history_potion_choices"]!.GetValue<int>());
    }

    [Fact]
    public void 离开Neow时_那个地图点的历史写上金币和生命()
    {
        JsonObject facts = Check("map-point-stats");

        Assert.Equal([0, 0, 0], Ints(facts["neow_entry_before"]));
        Assert.Equal(Ints(facts["player"]), Ints(facts["neow_entry_after"]));
    }

    [Fact]
    public void 收尾时清掉漏下的自动选牌器()
    {
        JsonObject facts = Check("selector-reset");

        Assert.True(facts["selector_before_cleanup"]!.GetValue<bool>());
        Assert.False(facts["selector_after_cleanup"]!.GetValue<bool>());
    }

    // ---------- 只给测试用的钩子 ----------

    [Fact]
    public void 休息点不看测试用的生成钩子()
    {
        JsonObject facts = Check("rest-site");

        Assert.Equal(["HealRestSiteOption", "SmithRestSiteOption"], Strings(facts["options"]));
    }

    [Fact]
    public void 只给测试用的费用覆盖_设置就抛出()
    {
        JsonObject facts = Check("energy-override");

        Assert.Equal("threw InvalidOperationException", facts["Slither"]!.GetValue<string>());
        foreach (string member in new[] { "SneckoOil", "ConfusedPower", "SneckoEye", "FakeSneckoEye" })
        {
            Assert.Equal("threw TestModeOffException", facts[member]!.GetValue<string>());
        }
    }

    [Fact]
    public void 测试角色Deprived在它自己的卡池里找()
    {
        JsonObject facts = Check("deprived");

        // 它的卡池里没有基础打击和防御：找不到就抛出，而不是换成 Ironclad 的。
        Assert.Equal("threw InvalidOperationException", facts["strike"]!.GetValue<string>());
        Assert.Equal("threw InvalidOperationException", facts["defend"]!.GetValue<string>());
        Assert.Equal("CARD_POOL.DEPRIVED_CARD_POOL", facts["scroll_boxes_pool"]!.GetValue<string>());
    }

    [Fact]
    public void 随机数注入钩子_游戏每次问都没有答案()
    {
        JsonObject facts = Check("rng-injector");

        Assert.Equal(["ConsumeRelicOverride", "GetRelicRarityOverride", "ConsumeInitialShuffleOverride", "ConsumeCombatCardGenerationOverride"], facts.Select(static hook => hook.Key).ToArray());
        Assert.All(facts, static hook =>
        {
            Assert.True(hook.Value!["asked"]!.GetValue<int>() > 0, hook.Key);
            Assert.Equal(0, hook.Value["answered"]!.GetValue<int>());
        });
    }

    // ---------- 出错时怎么停 ----------

    [Fact]
    public void 动作结束时状态不对_记一条错误日志不抛出()
    {
        JsonObject facts = Check("game-action");

        Assert.Equal("ok", facts["thrown"]!.GetValue<string>());
        Assert.Equal(1, facts["errors_logged"]!.GetValue<int>());
    }
}
