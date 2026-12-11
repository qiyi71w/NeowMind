using System.Text.Json.Nodes;
using NeowMind.Protocol;
using Xunit;

namespace NeowMind.Host.Tests;

/// <summary>
/// 随机打不到的地方（后两幕、换幕、各幕 Boss 和通关、Crystal Sphere、第一幕里少见的房间、场合和选项），以及动作表示的验收（选牌按实例绑定、整包选、容量截断）：
/// 在布置好的局面里经和 serve 同一个会话打，看到的事实由 <c>neowmind-host check-scenario</c> 打印。布置清单见设计文档"覆盖"一节。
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

    private static int[] Ints(JsonNode? node) => node!.AsArray().Select(static item => item!.GetValue<int>()).ToArray();

    // ---------- 整局 ----------

    [Fact]
    public void 进阶0打得过一切时打完三幕_打赢最后一幕的Boss时同时报这个Boss和通关()
    {
        AssertWholeRun(Check("whole-run"), bossesInLastAct: 1);
    }

    [Fact]
    public void 进阶10最后一幕打赢第一个Boss只报这个Boss_接着打赢第二个才通关()
    {
        JsonObject facts = Check("whole-run-a10");

        AssertWholeRun(facts, bossesInLastAct: 2);
        // 第一个 Boss 的事实在之后的一帧里报出，不是结局；这一局又走了好些步，到第二个 Boss 打赢才结束。
        JsonNode first = facts["defeated_bosses"]!.AsArray()[^2]!;
        Assert.True(Int(first["step"]) >= 0);
        Assert.True(Int(facts["last_step_seen"]) > Int(first["step"]));
    }

    [Fact]
    public void 对拍重走的打法打赢最终Boss之后接着走终结奖励和最后那个事件_到游戏宣布通关才以通关结束()
    {
        JsonObject facts = Check("whole-run-ending");

        Assert.Equal("victory", facts["end_reason"]!.GetValue<string>());
        Assert.Equal(2, Int(facts["act_index"]));
        Assert.True(Bool(facts["reached_final_boss"]));
        // 最终 Boss 的事实不在结局里，在打赢之后的下一帧里报出；之后是那场战斗的终结奖励，再是最后那个事件的对白，最后一步是它的"继续"。
        Assert.True(Int(facts["final_boss_fact_step"]) >= 0);
        Assert.Equal(0, Int(facts["outcome_boss_facts"]));
        Assert.Equal(["Rewards", "EventOption"], Strings(facts["occasions_after_final_boss"]));
        Assert.Equal("option PROCEED", facts["last_frame_chosen"]!.GetValue<string>());
        // 游戏宣布通关时这一局在最后那个房间里，宣布之后游戏让玩家死去：结局仍是通关。
        Assert.True(Bool(facts["ended_in_victory_room"]));
        Assert.True(Bool(facts["player_dead"]));
        Assert.Equal(Int(facts["last_step_seen"]) + 1, Int(facts["steps"]));
    }

    [Fact]
    public void 对拍的核对场景给了套接字或走向目录时_在建目录和连接之前以用法错误拒绝()
    {
        using TemporaryDirectory work = new();
        string trace = Path.Combine(work.Path, "trace");
        string lockstep = Path.Combine(work.Path, "lockstep");
        string socket = Path.Combine(work.Path, "nobody.sock");

        foreach (string[] extra in (string[][])[["--trace-dir", trace], ["--socket", socket]])
        {
            HostRun run = HostRun.Execute(["check-scenario", "--scenario", "lockstep-shop", "--lockstep-out", lockstep, .. extra]);

            Assert.True(run.ExitCode == 2, $"{extra[0]}：退出码 {run.ExitCode}\n{run.Error}");
            Assert.Empty(Directory.EnumerateFileSystemEntries(work.Path));
        }
    }

    private static void AssertWholeRun(JsonObject facts, int bossesInLastAct)
    {
        Assert.Equal("victory", facts["end_reason"]!.GetValue<string>());
        Assert.Equal(2, Int(facts["act_index"]));
        Assert.True(Bool(facts["entered_second_act"]));
        Assert.True(Bool(facts["entered_third_act"]));
        Assert.True(Bool(facts["reached_final_boss"]));
        // 打赢的 Boss 依次是各幕定好的 Boss，每幕一个，最后一幕有第二个时接着是它；最后一个随通关在结局里报出。
        JsonArray bosses = facts["defeated_bosses"]!.AsArray();
        Assert.Equal(Strings(facts["expected_bosses"]), bosses.Select(static boss => boss!["encounter"]!.GetValue<string>()).ToArray());
        int[] expectedActs = [0, 1, .. Enumerable.Repeat(2, bossesInLastAct)];
        Assert.Equal(expectedActs, bosses.Select(static boss => Int(boss!["act"])).ToArray());
        Assert.Equal(-1, Int(bosses[^1]!["step"]));
        Assert.Equal(1, Int(facts["outcome_boss_facts"]));
        // 从一场精英战开始，打得过一切：各幕打过的精英都打赢了。
        Assert.True(Ints(facts["elites_fought"])[0] >= 1);
        Assert.Equal(Ints(facts["elites_fought"]), Ints(facts["elites_won"]));
        JsonObject occasions = facts["occasions"]!.AsObject();
        Assert.All(["Combat", "Map", "Rewards", "CardReward"], occasion => Assert.True(occasions.ContainsKey(occasion), occasion));
    }

    [Fact]
    public void CrystalSphere由写死的规则点完_每次点击计一步_遇到次数和揭开的诅咒记进结局_照记录重走相同_额度用完时触顶()
    {
        JsonObject facts = Check("crystal-sphere");

        foreach ((string label, int divinations) in (ReadOnlySpan<(string, int)>)[("uncover", 3), ("payment", 6), ("curse", 6)])
        {
            JsonObject run = facts[label]!.AsObject();
            Assert.Equal(1, Int(run["encounters"]));
            string[] clicks = Strings(run["clicks"]);
            Assert.Equal(divinations, clicks.Length);
            Assert.All(clicks, static click => Assert.StartsWith("crystal_sphere Big ", click, StringComparison.Ordinal));
            Assert.Equal(clicks.Length, clicks.Distinct().Count());
            Assert.Equal(Int(run["doubts_gained"]), Int(run["curses"]));
            Assert.True(Bool(run["replay_identical"]));
        }
        // 规则只看哪些格子遮着：同一个种子里占卜次数少的那一局是多的那一局的开头；换一个种子（藏的东西不同，这一局揭开了诅咒），点的格子也完全一样。
        Assert.Equal(Strings(facts["payment"]!["clicks"])[..3], Strings(facts["uncover"]!["clicks"]));
        Assert.Equal(Strings(facts["payment"]!["clicks"]), Strings(facts["curse"]!["clicks"]));
        Assert.Equal(1, Int(facts["curse"]!["curses"]));
        JsonObject limited = facts["limit"]!.AsObject();
        Assert.Equal("step_limit", limited["end_reason"]!.GetValue<string>());
        Assert.Equal(Int(limited["step_limit"]), Int(limited["steps"]));
        Assert.Equal(2, Int(limited["clicks"]));
    }

    // ---------- 第一幕的房间和场合 ----------

    [Fact]
    public void 开战时的效果打死了全部敌人_不等玩家的回合直接到战斗奖励()
    {
        JsonObject facts = Check("won-before-first-turn");

        Assert.Equal("Rewards", facts["first_occasion"]!.GetValue<string>());
        Assert.Equal(0, Int(facts["combat_frames"]));
        Assert.Equal("step_limit", facts["end_reason"]!.GetValue<string>());
    }

    [Fact]
    public void 钩子里自动打出的牌打到一半玩家死了_游戏为没弹的选择栈记的那条错误不算故障_这一局以死亡结束()
    {
        JsonObject facts = Check("autoplay-owner-dies");

        foreach ((string label, string chosen) in ((string, string)[])[("turn_start", "end_turn"), ("card_draw", "play CARD.BATTLE_TRANCE")])
        {
            JsonObject run = facts[label]!.AsObject();
            Assert.StartsWith(chosen, run["chosen"]!.GetValue<string>());
            Assert.Equal(1, Int(run["tolerated_errors_logged"]));
            Assert.Equal(0, Int(run["errors_logged"]));
            Assert.Equal("death", run["end_reason"]!.GetValue<string>());
            Assert.Equal(0, Int(run["hp"]));
        }
    }

    [Fact]
    public void 荆棘先打死玩家_同一下的致命效果又加回生命_游戏记为战败_这一局照原版以死亡结束()
    {
        JsonObject facts = Check("fatal-after-death");

        Assert.StartsWith("play CARD.FEED", facts["chosen"]!.GetValue<string>());
        Assert.Equal("death", facts["end_reason"]!.GetValue<string>());
        // 致命时加的 3 点最大生命也回了 3 点生命：玩家活着，这一局照样是死亡。
        Assert.Equal(3, Int(facts["hp"]));
        Assert.Equal(1, Int(facts["steps"]));
        Assert.Equal(0, Int(facts["errors_logged"]));
    }

    [Fact]
    public void 游戏取消一个动作时投递的延迟调用由有返回值的委托建成_宿主在下一次抽队列时执行它_进程不退出()
    {
        JsonObject facts = Check("cancel-game-action");

        Assert.False(Bool(facts["canceled_before_settle"]));
        Assert.True(Bool(facts["canceled_after_settle"]));
        Assert.Equal("step_limit", facts["end_reason"]!.GetValue<string>());
    }

    [Fact]
    public void 回合结束时自动打出的牌选完就分出胜负_刚完成的钩子动作已被战斗结束移出队列_这一局照常到战斗奖励()
    {
        JsonObject facts = Check("autoplay-choice-ends-combat");

        string[] chosen = Strings(facts["chosen"]);
        Assert.Equal(3, chosen.Length);
        Assert.StartsWith("Combat end_turn", chosen[0]);
        Assert.StartsWith("CardSelection pick ", chosen[1]);
        Assert.StartsWith("Rewards ", chosen[2]);
        Assert.Equal(0, Int(facts["errors_logged"]));
        Assert.Equal("step_limit", facts["end_reason"]!.GetValue<string>());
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
    public void 带Driftwood的选牌奖励一次领取只重抽一次_重抽之后只剩选牌和跳过_选牌跳过照常生效()
    {
        JsonObject facts = Check("driftwood-reroll");

        foreach (string label in (string[])["pick", "skip"])
        {
            JsonArray frames = facts[label]!["card_reward_frames"]!.AsArray();
            Assert.Equal(2, frames.Count);
            // 重抽之前：三张牌、跳过、重抽。重抽之后界面上只剩三张新牌和跳过。
            string[] before = Strings(frames[0]);
            Assert.Equal(3, before.Count(static offered => offered.StartsWith("reward_card ", StringComparison.Ordinal)));
            Assert.Equal(["reward_alternative Skip", "reward_alternative REROLL"], before[3..]);
            string[] after = Strings(frames[1]);
            Assert.Equal(3, after.Count(static offered => offered.StartsWith("reward_card ", StringComparison.Ordinal)));
            Assert.Equal(["reward_alternative Skip"], after[3..]);
            Assert.Equal("CardReward reward_alternative REROLL", Strings(facts[label]!["chosen"])[1]);
        }
        // 选的那张进了牌组；跳过不加牌，回到的那组奖励里选牌奖励还在。
        string picked = Strings(facts["pick"]!["chosen"])[2];
        Assert.StartsWith("CardReward reward_card ", picked, StringComparison.Ordinal);
        Assert.Equal([picked["CardReward reward_card ".Length..].Split('+')[0]], Strings(facts["pick"]!["deck_added"]));
        Assert.Equal("CardReward reward_alternative Skip", Strings(facts["skip"]!["chosen"])[2]);
        Assert.Empty(Strings(facts["skip"]!["deck_added"]));
        Assert.Equal("Rewards", facts["skip"]!["next_occasion"]!.GetValue<string>());
        Assert.Contains(Strings(facts["skip"]!["next_labels"]), static offered => offered.StartsWith("take_reward", StringComparison.Ordinal));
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

    [Fact]
    public void 普通商店里FoulPotion能扔向商人换100金币_扔一次是一步_别的房间不能用只能丢()
    {
        JsonObject facts = Check("shop-foul-potion");

        Assert.Contains(Strings(facts["shop_labels"]), static label => label.StartsWith("use_potion POTION.FOUL_POTION", StringComparison.Ordinal));
        Assert.StartsWith("use_potion POTION.FOUL_POTION", facts["chosen"]!.GetValue<string>(), StringComparison.Ordinal);
        Assert.Equal(100, Int(facts["gold_change"]));
        // 上限一步：扔完就触顶，扔出去的那瓶不在栏里了。
        Assert.Equal(1, Int(facts["steps"]));
        Assert.Equal("step_limit", facts["end_reason"]!.GetValue<string>());
        Assert.DoesNotContain("POTION.FOUL_POTION", Strings(facts["potions_after"]));
        foreach ((string room, string occasion) in (ReadOnlySpan<(string, string)>)[("neow", "EventOption"), ("rest_site", "RestSite")])
        {
            JsonNode elsewhere = facts["elsewhere"]![room]!;
            Assert.Equal(occasion, elsewhere["occasion"]!.GetValue<string>());
            string[] labels = Strings(elsewhere["labels"]);
            Assert.DoesNotContain(labels, static label => label.StartsWith("use_potion POTION.FOUL_POTION", StringComparison.Ordinal));
            Assert.Contains(labels, static label => label.StartsWith("discard_potion POTION.FOUL_POTION", StringComparison.Ordinal));
        }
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
    public void 第一行_弃牌堆里两张Rampage牌面伤害15和10_两个候选动作所指的记录只在伤害变化那一格不同()
    {
        JsonObject facts = Check("discard-rampage");

        JsonArray candidates = facts["candidates"]!.AsArray();
        Assert.Equal(2, candidates.Count);
        Assert.All(candidates, static candidate => Assert.Equal("CARD.RAMPAGE", candidate!["card"]!.GetValue<string>()));
        // 两张都没升级：伤害变化是牌面伤害减内容表第 0 级的 10。
        Assert.Equal([(10, 0), (15, 5)], candidates.Select(static candidate => (Int(candidate!["damage"]), Int(candidate["damage_change"]))).Order().ToArray());
        Assert.All(candidates, static candidate => Assert.Equal((0, 0), (Int(candidate!["block_change"]), Int(candidate["other_change"]))));
        // 协议规定的绝对下标：数值从第 5 格起，牌面伤害的变化是数值第 12 个。不用宿主的常量，宿主把伤害和格挡两列对调时这里就不过。
        Assert.Equal([17], Ints(facts["differing_fields"]));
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
