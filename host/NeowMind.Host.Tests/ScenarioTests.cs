using System.Text.Json.Nodes;
using NeowMind.Protocol;
using Xunit;

namespace NeowMind.Host.Tests;

/// <summary>
/// 第一幕里随机打不到的房间、场合和选项，以及动作表示的验收（选牌按实例绑定、整包选、容量截断）：在布置好的局面里经和 serve 同一个会话打，
/// 看到的事实由 <c>neowmind-host check-scenario</c> 打印。布置清单见设计文档"第一幕的覆盖"一节。
/// </summary>
public class ScenarioTests
{
    private static JsonObject Check(string scenario)
    {
        HostRun run = HostRun.Execute(["check-scenario", "--scenario", scenario]);
        Assert.True(run.ExitCode == 0, run.Error);
        return JsonNode.Parse(run.Output.Trim().Split('\n')[^1])!.AsObject();
    }

    private static string[] Strings(JsonNode? node) => node!.AsArray().Select(static item => item!.GetValue<string>()).ToArray();

    private static int Int(JsonNode? node) => node!.GetValue<int>();

    private static bool Bool(JsonNode? node) => node!.GetValue<bool>();

    // ---------- 第一幕的房间和场合 ----------

    [Fact]
    public void 打得过一切时从精英战打到Boss_精英战记进结局_打赢Boss是覆盖终点()
    {
        JsonObject facts = Check("act");

        Assert.Equal("coverage_end", facts["end_reason"]!.GetValue<string>());
        Assert.True(Int(facts["elites_fought"]) >= 1);
        Assert.Equal(Int(facts["elites_fought"]), Int(facts["elites_won"]));
        Assert.Equal(1, Int(facts["defeated_boss_facts"]));
        Assert.True(Bool(facts["boss_is_act_boss"]));
        JsonObject occasions = facts["occasions"]!.AsObject();
        Assert.All(["Combat", "Map", "Rewards", "CardReward"], occasion => Assert.True(occasions.ContainsKey(occasion), occasion));
    }

    [Fact]
    public void 宝箱先开箱再拿一件遗物或者跳过_之后去地图_额度用完时箱子不开()
    {
        JsonObject facts = Check("treasure");

        foreach (string label in (string[])["take", "skip"])
        {
            // 开箱是一步：箱子打开之前只能开箱（没有药水时由宿主自己走，照样记进对局记录）。
            Assert.Equal(["open_chest"], Strings(facts[label]!["before_opening"]));
            string[] offered = Strings(facts[label]!["treasure_labels"]);
            Assert.Equal(2, offered.Length);
            Assert.StartsWith("take_relic RELIC.", offered[0], StringComparison.Ordinal);
            Assert.Equal("skip_relic", offered[1]);
            Assert.Equal("Map", facts[label]!["next_occasion"]!.GetValue<string>());
        }
        Assert.Equal(1, Int(facts["take"]!["relics_gained"]));
        Assert.Equal(0, Int(facts["skip"]!["relics_gained"]));
        JsonObject limited = facts["limit"]!.AsObject();
        Assert.Equal("step_limit", limited["end_reason"]!.GetValue<string>());
        Assert.Equal((0, 0, 0), (Int(limited["frames"]), Int(limited["gold_change"]), Int(limited["relics_gained"])));
    }

    [Fact]
    public void 商店买牌遗物药水各一件再删一张牌_删过之后删牌服务不再出现()
    {
        JsonObject facts = Check("shop");

        string[] chosen = Strings(facts["chosen"]);
        string[] prefixes = ["buy_card ", "buy_relic ", "buy_potion ", "remove_card ", "pick ", "confirm", "leave_shop"];
        for (int i = 0; i < prefixes.Length; i++)
        {
            Assert.StartsWith(prefixes[i], chosen[i], StringComparison.Ordinal);
        }
        Assert.False(Bool(facts["removal_offered_after_removing"]));
        // 买一张、删一张。
        Assert.Equal(0, Int(facts["deck_change"]));
        Assert.True(Int(facts["relics_gained"]) >= 1);
    }

    [Fact]
    public void 休息点的每个选项都出现在候选动作里并且游戏报做成了()
    {
        JsonObject facts = Check("rest-site");

        // 种类从本机生成的词表里取（联机才有的除外）：原版的两种之外，还有靠遗物和牌带出来的。
        Assert.True(facts.Count > 2, facts.ToJsonString());
        foreach ((string kind, JsonNode? option) in facts)
        {
            string chosen = option!["chosen"]!.GetValue<string>();
            Assert.Equal(kind, option["chosen_kind"]?.GetValue<string>());
            Assert.Contains(chosen, Strings(option["offered"]));
            Assert.StartsWith("rest_option ", chosen, StringComparison.Ordinal);
            Assert.Contains(chosen["rest_option ".Length..], Strings(option["succeeded"]));
        }
        // 锻造要选一张牌。
        Assert.StartsWith("CardSelection pick ", Strings(facts["SmithRestSiteOption"]!["then"])[0], StringComparison.Ordinal);
    }

    [Fact]
    public void 药水栏满时奖励里的药水拿不了_丢一瓶再拿_战斗内外都能用药水()
    {
        JsonObject facts = Check("potions");

        JsonArray frames = facts["replace_frames"]!.AsArray();
        Assert.DoesNotContain(Strings(frames[0]), static label => label.StartsWith("take_reward", StringComparison.Ordinal));
        Assert.Contains(Strings(frames[0]), static label => label.StartsWith("discard_potion", StringComparison.Ordinal));
        Assert.Contains("take_reward model:POTION.FIRE_POTION", Strings(frames[1]));
        string[] chosen = Strings(facts["replace_chosen"]);
        Assert.StartsWith("Rewards discard_potion POTION.BLOOD_POTION", chosen[0], StringComparison.Ordinal);
        Assert.Equal("Rewards take_reward model:POTION.FIRE_POTION", chosen[1]);
        Assert.StartsWith("EventOption use_potion POTION.BLOOD_POTION", chosen[2], StringComparison.Ordinal);
        // 满栏丢一瓶、拿一瓶、用一瓶：少一瓶，拿到的那瓶在栏里。
        string[] after = Strings(facts["replace_potions_after"]);
        Assert.Equal(Int(facts["potion_slots"]) - 1, after.Length);
        Assert.Contains("POTION.FIRE_POTION", after);
        Assert.StartsWith("Combat use_potion POTION.FIRE_POTION", Strings(facts["combat_chosen"])[0], StringComparison.Ordinal);
        Assert.Contains(" > MONSTER.", Strings(facts["combat_chosen"])[0], StringComparison.Ordinal);
        Assert.Equal(Int(facts["combat_potions_before"]) - 1, Int(facts["combat_potions_after"]));
    }

    // ---------- 动作表示的验收 ----------

    [Fact]
    public void 第一行_弃牌堆里两张同名牌费用不同_各绑自己的实例_只换隐藏抽牌顺序时帧不变()
    {
        JsonObject facts = Check("discard-costs");

        Assert.Equal(2, Int(facts["candidate_count"]));
        JsonArray candidates = facts["candidates"]!.AsArray();
        Assert.Equal([1, 2], candidates.Select(static candidate => Int(candidate!["public_cost"])).Order().ToArray());
        foreach (JsonNode? candidate in candidates)
        {
            string expected = Int(candidate!["public_cost"]) == 1 ? "cost_1_instance" : "cost_2_instance";
            Assert.Equal(expected, candidate["binds"]!.GetValue<string>());
        }
        // 选了哪张，抽牌堆顶就是哪张；从同一起点照对局记录重走，记录逐字节相同，堆顶还是那一张。
        foreach (string branch in (string[])["cheap", "dear"])
        {
            (string Instance, int Cost) expected = branch == "cheap" ? ("cost_1_instance", 1) : ("cost_2_instance", 2);
            foreach (string run in (string[])[$"{branch}_top_of_draw", $"{branch}_replay_top_of_draw"])
            {
                Assert.Equal(expected, (facts[run]!["instance"]!.GetValue<string>(), Int(facts[run]!["cost"])));
            }
            Assert.True(Bool(facts[$"{branch}_replay_identical"]));
        }
        Assert.True(Bool(facts["permuted_draw_order_differs"]));
        Assert.True(Bool(facts["permuted_frame_identical"]));
        Assert.True(Bool(facts["permuted_candidate_order_identical"]));
    }

    [Fact]
    public void 第一行_抽牌堆里两张同样的牌只对调隐藏的先后_帧和候选动作顺序不变_每个候选动作绑的还是同一张()
    {
        JsonObject facts = Check("draw-pile-twins");

        JsonNode firstOnTop = facts["first_on_top"]!;
        JsonNode secondOnTop = facts["second_on_top"]!;
        Assert.Equal(("first", "second"), (firstOnTop["on_top"]!.GetValue<string>(), secondOnTop["on_top"]!.GetValue<string>()));
        Assert.True(Bool(facts["frame_identical"]));
        Assert.True(Bool(facts["candidate_order_identical"]));
        foreach (JsonNode run in (JsonNode[])[firstOnTop, secondOnTop])
        {
            // 两张并在一条牌堆记录里，各有一个候选动作；选的那个绑的哪张，进手牌的就是哪张。
            Assert.Equal(1, Int(run["records"]));
            Assert.Equal(["first", "second"], Strings(run["bound"]).Order().ToArray());
            Assert.Equal(run["chosen"]!.GetValue<string>(), run["in_hand"]!.GetValue<string>());
        }
        // 第几个候选动作绑哪一张不随堆里的先后变：两局都选第一个，拿到的是同一张。
        Assert.Equal(Strings(firstOnTop["bound"]), Strings(secondOnTop["bound"]));
        Assert.Equal(firstOnTop["chosen"]!.GetValue<string>(), secondOnTop["chosen"]!.GetValue<string>());
    }

    [Fact]
    public void 第二行_同样六张牌分两种包_帧里分得清_选哪包恰好得到哪三张并只记一个选包动作()
    {
        JsonObject facts = Check("bundle-groups");

        string[][] first = facts["ABC/DEF"]!["frame_groups"]!.AsArray().Select(Strings).ToArray();
        string[][] second = facts["ABD/CEF"]!["frame_groups"]!.AsArray().Select(Strings).ToArray();
        Assert.Equal(2, first.Length);
        Assert.Equal(2, second.Length);
        Assert.All(first.Concat(second), static group => Assert.Equal(3, group.Length));
        Assert.Equal(first.SelectMany(static group => group).Order(), second.SelectMany(static group => group).Order());
        Assert.NotEqual(first.Select(static group => string.Join(",", group)).Order(), second.Select(static group => string.Join(",", group)).Order());
        foreach (string grouping in (string[])["ABC/DEF", "ABD/CEF"])
        {
            JsonArray picks = facts[grouping]!["picks"]!.AsArray();
            Assert.Equal(2, picks.Count);
            foreach (JsonNode? pick in picks)
            {
                Assert.True(Bool(pick!["picked_is_bundle"]));
                Assert.True(Bool(pick["added_to_deck_is_bundle"]));
                // 被选的候选动作在帧里所指的那一包，就是牌组里多出来的三张。
                Assert.True(Bool(pick["frame_members_are_received"]));
                Assert.Equal(1, Int(pick["bundle_steps_recorded"]));
                Assert.True(Bool(pick["replay_identical"]));
                Assert.True(Bool(pick["replay_added_to_deck_is_bundle"]));
            }
        }
    }

    [Fact]
    public void 第三行_第193条是休息点能升级的牌_舍掉无引用的记录后那张牌仍可选()
    {
        JsonObject facts = Check("capacity-fits");

        Assert.Equal(Wire.DefaultEntityLimit, Int(facts["card_index_before_truncation"]));
        JsonObject truncation = facts["truncation"]!.AsObject();
        Assert.Equal(1, Int(truncation["overflow"]));
        Assert.True(Int(truncation["entities_before"]) > Wire.DefaultEntityLimit);
        Assert.Equal(Wire.DefaultEntityLimit, Int(truncation["entities_kept"]));
        Assert.Equal(Int(truncation["candidates_before"]), Int(truncation["candidates_kept"]));
        Assert.True(Bool(facts["card_selectable"]));
        Assert.True(Bool(facts["card_pointer_in_range"]));
        Assert.True(Bool(facts["card_record_is_card"]));
        Assert.Equal(1, Int(facts["card_upgraded_after"]));
        Assert.True(Int(facts["outcome_overflow_frames"]) >= 1);
        Assert.True(Int(facts["outcome_max_entities"]) > Wire.DefaultEntityLimit);
    }

    [Fact]
    public void 第三行_候选动作比上限多时只舍候选动作_留下的引用都在范围内_多选不自走()
    {
        JsonObject facts = Check("capacity-truncates");

        Assert.Equal([2, 2], facts["selection_min_max"]!.AsArray().Select(static value => value!.GetValue<int>()).ToArray());
        JsonObject truncation = facts["truncation"]!.AsObject();
        Assert.Equal(1, Int(truncation["overflow"]));
        Assert.True(Int(truncation["candidates_before"]) > Wire.DefaultCandidateLimit);
        Assert.Equal(Wire.DefaultCandidateLimit, Int(truncation["candidates_kept"]));
        Assert.True(Bool(facts["kept_references_valid"]));
        Assert.False(Bool(facts["first_selection_auto"]));
        Assert.True(Int(facts["selection_steps"]) >= 2);
        Assert.True(Int(facts["outcome_max_candidates"]) > Wire.DefaultCandidateLimit);
    }

    [Fact]
    public void 第三行_唯一的候选动作或两个完整候选动作装不下时_拒发帧报格式容量不足_不执行动作()
    {
        JsonObject facts = Check("capacity-refuses");

        foreach (string label in (string[])["sole", "two"])
        {
            JsonObject refused = facts[label]!.AsObject();
            Assert.Equal(8, Int(refused["exit_code"]));
            Assert.Contains("格式容量不足", refused["message"]!.GetValue<string>(), StringComparison.Ordinal);
            Assert.Contains("截断前", refused["message"]!.GetValue<string>(), StringComparison.Ordinal);
            Assert.Equal(0, Int(refused["frames_sent"]));
            Assert.False(Bool(refused["selection_answered"]));
            Assert.Equal(0, Int(refused["bundle_cards_in_deck"]));
        }
    }

    [Fact]
    public void 走向文件只在写结局那一行时写不进去_这一局按宿主出错报出来_不报结局()
    {
        JsonObject facts = Check("trace-end-fails");

        Assert.False(Bool(facts["outcome_reported"]));
        // 宿主内部错误的退出码，不是协议故障的 7。
        Assert.Equal(1, Int(facts["exit_code"]));
        Assert.Contains("走向文件", facts["message"]!.GetValue<string>(), StringComparison.Ordinal);
    }
}
