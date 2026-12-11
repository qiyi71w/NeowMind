using System.Buffers.Binary;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.ValueProps;
using NeowMind.Host.Engine;
using NeowMind.Host.Game;
using NeowMind.Host.Lockstep;
using NeowMind.Host.Observation;
using NeowMind.Protocol;
using NeowMind.Recorder.Capture;

namespace NeowMind.Host.Session;

/// <summary>
/// 核对用（<c>neowmind-host check-scenario --scenario 名字 [--trace-dir 目录] [--socket 路径] [--lockstep-out 目录]</c>）：开局、布置局面，
/// 经和 <c>serve</c> 同一个 <see cref="RunSession" /> 打，动作按写好的偏好选、其余用固定随机数随机选；
/// 打印走到之后看得到的事实（一行 JSON），由测试判断。随机打第一幕走不到的房间、场合和选项，以及动作表示的验收（选牌按实例绑定、整包选、容量截断），靠这里补到。
/// 给了 <c>--socket</c> 就像 <c>serve</c> 那样连上客户端、握手，不照对局记录重走的每一局都把帧发给客户端、照它回的动作走，
/// 一局打完发结局，本该被拒绝的那一局发故障消息：动作表示的验收由此接到训练程序的网络输入上。
/// 对拍的核对场景（<c>lockstep-shop</c>）在布置好的局面里替记录 mod 存一份对拍记录，再经对拍重走照它走，两边的事件写到 <c>--lockstep-out</c>。
/// 布置的办法（改生命和金币、取得遗物和药水、经游戏自己的调试入口进房间、直接改牌组和牌堆、直接调选牌命令）只在这个子命令里，
/// <c>serve</c>、<c>replay</c>、<c>lockstep</c> 走不到。
/// </summary>
internal static class ScenarioChecks
{
    /// <summary>游戏种子（规范写法）。各项核对的结果只由种子和档案决定，逐次相同。</summary>
    private const string Seed = "QT0UHE6L1110";

    /// <summary>选 PAYMENT_PLAN 后写死的规则在小游戏里揭开了诅咒的一个种子。</summary>
    private const string CrystalSphereCurseSeed = "U47VQXLTP6NB";

    /// <summary>对拍的核对场景：两边的事件写到 --lockstep-out，不发帧、不写走向文件。</summary>
    private const string LockstepShopName = "lockstep-shop";

    /// <summary>不布置的那份对拍记录从开局走几步（之后退到主菜单）。</summary>
    private const int OpeningSteps = 2;

    private const int EntityBase = Wire.GlobalFieldCount + Wire.FactSlotCount * Wire.FactFieldCount;

    private static readonly Dictionary<string, Func<Scenario, JsonObject>> Scenarios = new(StringComparer.Ordinal)
    {
        ["whole-run"] = scenario => WholeRun(scenario, ascension: 0),
        ["whole-run-a10"] = scenario => WholeRun(scenario, ascension: 10),
        ["whole-run-ending"] = WholeRunEnding,
        ["crystal-sphere"] = CrystalSphereRuns,
        ["won-before-first-turn"] = WonBeforeFirstTurn,
        ["treasure"] = Treasure,
        ["shop"] = Shop,
        [LockstepShopName] = LockstepShop,
        ["rest-site"] = RestSiteOptions,
        ["potions"] = Potions,
        ["driftwood-reroll"] = DriftwoodReroll,
        ["discard-costs"] = DiscardCosts,
        ["draw-pile-twins"] = DrawPileTwins,
        ["bundle-groups"] = BundleGroups,
        ["capacity-fits"] = CapacityFits,
        ["capacity-truncates"] = CapacityTruncates,
        ["capacity-refuses"] = CapacityRefuses,
        ["trace-end-fails"] = TraceEndFails,
        ["autoplay-owner-dies"] = AutoplayOwnerDies,
        ["fatal-after-death"] = FatalAfterDeath,
        ["cancel-game-action"] = CancelGameAction,
        ["autoplay-choice-ends-combat"] = AutoplayChoiceEndsCombat,
        ["discard-rampage"] = DiscardRampage,
        ["shop-foul-potion"] = ShopFoulPotion,
    };

    public static int Run(string gameDir, string name, string? traceDir, string? socketPath, string? lockstepDir)
    {
        if (!Scenarios.TryGetValue(name, out Func<Scenario, JsonObject>? check))
        {
            throw new HostFailure(ExitCode.Usage, $"没有叫 {name} 的布置，有：{string.Join("、", Scenarios.Keys)}。");
        }
        // 不支持的组合在启动游戏、握手、建目录之前就拒绝。
        if (name == LockstepShopName)
        {
            if (socketPath != null || traceDir != null)
            {
                throw new HostFailure(ExitCode.Usage, $"{name} 不发帧、不写走向文件：不接受 --socket 和 --trace-dir。");
            }
            if (lockstepDir == null)
            {
                throw new HostFailure(ExitCode.Usage, $"{name} 要给 --lockstep-out <目录>，两边的事件写在那里。");
            }
        }
        GameRuntime runtime = GameRuntime.Start(gameDir, languageOverride: null);
        Vocabulary vocabulary = Vocabulary.Build(runtime.Pack);
        CardLevels cardLevels = CardLevels.Build();
        SelectionProbe.Install();
        if (traceDir != null)
        {
            Directory.CreateDirectory(traceDir);
        }
        using Channel? client = socketPath == null ? null : Commands.Connect(socketPath);
        if (client != null)
        {
            Commands.SendHello(client, runtime, vocabulary, ContentTable.Build(vocabulary, cardLevels), Wire.DefaultEntityLimit, Wire.DefaultCandidateLimit);
        }
        Console.WriteLine(check(new Scenario(runtime, vocabulary, cardLevels, name, traceDir, client, lockstepDir)).ToJsonString());
        return 0;
    }

    // ---------- 整局 ----------

    // 打得过一切的玩家（每场战斗敌人的生命压到 1）从一场精英战开始，随机打完整局：三幕、换幕、每幕的 Boss，打赢最后一个 Boss 是通关。
    // finishRun 时照对拍重走的打法，打赢最终 Boss 之后接着走到游戏宣布通关。
    private static SubRun PlayWholeRun(Scenario scenario, int ascension, bool finishRun = false)
    {
        return scenario.Play($"a{ascension}", static (s, _) =>
        {
            Mighty(s);
            Enter(s, RoomType.Elite);
        }, [], stepLimit: 30000, weakEnemies: true, ascension: ascension, finishRun: finishRun);
    }

    // 进阶 10 最后一幕有两个 Boss：打赢第一个只报那一个 Boss，这一局接着走到第二个，打赢它才通关。
    private static JsonObject WholeRun(Scenario scenario, int ascension)
    {
        SubRun run = PlayWholeRun(scenario, ascension);
        Outcome outcome = run.Outcome!;
        JsonArray bosses = [];
        foreach ((int step, Fact fact) in ReportedFacts(run))
        {
            if (fact.Kind == FactKind.DefeatedBoss)
            {
                bosses.Add(new JsonObject { ["step"] = step, ["encounter"] = scenario.Vocabulary.Name(fact.Value1), ["act"] = fact.Value2 });
            }
        }
        JsonArray expected = [];
        for (int act = 0; act < run.Run.Acts.Count; act++)
        {
            expected.Add(scenario.Vocabulary.Name(scenario.Vocabulary.Model(run.Run.Acts[act].BossEncounter.Id)));
            if (run.Run.Acts[act].SecondBossEncounter is { } second)
            {
                expected.Add(scenario.Vocabulary.Name(scenario.Vocabulary.Model(second.Id)));
            }
        }
        return new JsonObject
        {
            ["end_reason"] = RunRecord.EndReasonName(outcome.EndReason),
            ["act_index"] = outcome.ActIndex,
            ["entered_second_act"] = outcome.EnteredSecondAct,
            ["entered_third_act"] = outcome.EnteredThirdAct,
            ["reached_final_boss"] = outcome.ReachedFinalBoss,
            ["elites_fought"] = new JsonArray(outcome.ElitesFought.Select(static count => (JsonNode)count).ToArray()),
            ["elites_won"] = new JsonArray(outcome.ElitesWon.Select(static count => (JsonNode)count).ToArray()),
            ["expected_bosses"] = expected,
            ["defeated_bosses"] = bosses,
            ["outcome_boss_facts"] = outcome.Facts.Count(static fact => fact.Kind == FactKind.DefeatedBoss),
            ["steps"] = outcome.Steps,
            ["last_step_seen"] = run.Frames[^1].Step,
            ["occasions"] = Occasions(run),
        };
    }

    // 对拍重走的打法：打赢最终 Boss 之后照原版接着走那场战斗的终结奖励和最后那个事件，到游戏宣布通关才结束。
    // 只打开这一个开关（只有 lockstep 命令打开它），布置同 whole-run。
    private static JsonObject WholeRunEnding(Scenario scenario)
    {
        SubRun run = PlayWholeRun(scenario, ascension: 0, finishRun: true);
        Outcome outcome = run.Outcome!;
        // 最终 Boss 的事实不再随结局报出，而在打赢之后的下一帧里。
        int finalBoss = ReportedFacts(run).Last(static reported => reported.Fact.Kind == FactKind.DefeatedBoss).Step;
        JsonArray after = [];
        foreach (SeenFrame frame in run.Frames.Where(frame => frame.Step >= finalBoss))
        {
            string occasion = frame.Occasion.ToString();
            if (after.Count == 0 || after[^1]!.GetValue<string>() != occasion)
            {
                after.Add(occasion);
            }
        }
        return new JsonObject
        {
            ["end_reason"] = RunRecord.EndReasonName(outcome.EndReason),
            ["act_index"] = outcome.ActIndex,
            ["reached_final_boss"] = outcome.ReachedFinalBoss,
            ["final_boss_fact_step"] = finalBoss,
            ["outcome_boss_facts"] = outcome.Facts.Count(static fact => fact.Kind == FactKind.DefeatedBoss),
            ["occasions_after_final_boss"] = after,
            ["last_frame_chosen"] = run.Frames[^1].Bindings[run.Frames[^1].Chosen].Label,
            ["ended_in_victory_room"] = run.Run.CurrentRoom?.IsVictoryRoom ?? false,
            ["player_dead"] = run.Me.Creature.IsDead,
            ["steps"] = outcome.Steps,
            ["last_step_seen"] = run.Frames[^1].Step,
        };
    }

    // Crystal Sphere：进这个事件（金币够），两个选项各一局，再拿一个规则点得到诅咒的种子打一局。小游戏里每次点击是一个模拟步，由写死的规则点；
    // 遇到次数、揭开诅咒加进牌组的次数记进结局。每局再照对局记录重走一遍，记录逐行相同。最后把步数上限卡在小游戏中间：以触顶结束，点过的那几下都算在步数里。
    private static JsonObject CrystalSphereRuns(Scenario scenario)
    {
        JsonObject facts = [];
        int firstClick = -1;
        foreach ((string label, string option, string seed) in (ReadOnlySpan<(string, string, string)>)[
            ("uncover", "UNCOVER_FUTURE", Seed), ("payment", "PAYMENT_PLAN", Seed), ("curse", "PAYMENT_PLAN", CrystalSphereCurseSeed)])
        {
            int doubtsBefore = 0;
            Action<RunSession, SubRun> arrange = (s, _) =>
            {
                EnterCrystalSphere(s);
                doubtsBefore = Doubts(s.Me);
            };
            Func<Binding, bool>[] wanted = [Label($"option CRYSTAL_SPHERE.pages.INITIAL.options.{option}")];
            SubRun run = scenario.Play(label, arrange, wanted, stepLimit: 30, seed: seed);
            string[] clicks = MinigameLines(run.Record!);
            firstClick = int.Parse(clicks[0].Split(' ')[1], System.Globalization.CultureInfo.InvariantCulture);
            SubRun replay = scenario.Play($"{label}-replay", arrange, [], stepLimit: 30, replayOf: run.Record, seed: seed);
            facts[label] = new JsonObject
            {
                ["encounters"] = run.Outcome!.CrystalSphereEncounters,
                ["curses"] = run.Outcome.CrystalSphereCurses,
                ["doubts_gained"] = Doubts(run.Me) - doubtsBefore,
                ["clicks"] = new JsonArray(clicks.Select(static line => (JsonNode)line.Split(' ', 7)[6]).ToArray()),
                ["first_click_step"] = firstClick,
                ["replay_identical"] = replay.Record!.AsSpan().SequenceEqual(run.Record),
            };
        }
        SubRun limited = scenario.Play("limit", static (s, _) => EnterCrystalSphere(s), [Label("option CRYSTAL_SPHERE.pages.INITIAL.options.PAYMENT_PLAN")], stepLimit: firstClick + 2);
        facts["limit"] = new JsonObject
        {
            ["end_reason"] = RunRecord.EndReasonName(limited.Outcome!.EndReason),
            ["steps"] = limited.Outcome.Steps,
            ["clicks"] = MinigameLines(limited.Record!).Length,
            ["step_limit"] = firstClick + 2,
        };
        return facts;
    }

    // 金币加到两个选项都付得起，经游戏的调试入口进这个事件。
    private static void EnterCrystalSphere(RunSession s)
    {
        s.RunGame(PlayerCmd.GainGold(200, s.Me), "加金币");
        s.RunGame(RunManager.Instance.EnterRoomDebug(RoomType.Event, MapPointType.Unknown, ModelDb.Event<MegaCrit.Sts2.Core.Models.Events.CrystalSphere>()), "进 Crystal Sphere");
    }

    private static int Doubts(Player me) => me.Deck.Cards.Count(static card => card is Doubt);

    private static string[] MinigameLines(byte[] record)
    {
        return Encoding.UTF8.GetString(record).Split('\n').Where(static line => line.StartsWith("step ", StringComparison.Ordinal) && line.Split(' ')[2] == "minigame").ToArray();
    }

    // 宿主报出来的公开奖励事实，各带报出它的那一步（结局里带出来的记作 -1）。事实攒到客户端做决策的那一帧，所以只读这些帧和结局。
    private static List<(int Step, Fact Fact)> ReportedFacts(SubRun run)
    {
        List<(int, Fact)> facts = [];
        foreach (SeenFrame frame in run.Frames.Where(static frame => !frame.Auto))
        {
            for (int i = 0; i < Global(frame, GlobalField.FactCount); i++)
            {
                int at = Wire.GlobalFieldCount + i * Wire.FactFieldCount;
                facts.Add((frame.Step, new Fact((FactKind)Int(frame.Frame, at), Int(frame.Frame, at + 1), Int(frame.Frame, at + 2))));
            }
        }
        facts.AddRange(run.Outcome!.Facts.Select(static fact => (-1, fact)));
        return facts;
    }

    // 开战时的效果打死了全部敌人：拿着 FestivePopper（第一回合开始时对全部敌人造成伤害）进普通战斗，敌人的生命压到 1。
    // 战斗在玩家第一次能出牌之前就打赢了，也在游戏发进房间的通知之前；宿主不等玩家的回合，直接到战斗奖励。
    private static JsonObject WonBeforeFirstTurn(Scenario scenario)
    {
        SubRun run = scenario.Play("popper", static (s, _) =>
        {
            Obtain<FestivePopper>(s);
            Enter(s, RoomType.Monster);
        }, [], stepLimit: 3, weakEnemies: true);
        return new JsonObject
        {
            ["end_reason"] = RunRecord.EndReasonName(run.Outcome!.EndReason),
            ["first_occasion"] = run.Frames[0].Occasion.ToString(),
            ["combat_frames"] = run.Frames.Count(static frame => frame.Occasion == Occasion.Combat),
        };
    }

    // 钩子里自动打出的牌打到一半玩家死了：玩家带 Hellraiser（抽到打击就自动打出）、只剩 1 点生命，敌人带荆棘，抽牌堆顶一张打击。
    // 一局结束回合（带够挡住敌人这一回合攻击的格挡），下一回合开始抽到它；一局打出 Battle Trance 抽到它。
    // 游戏这时记一条"要弹的模型不在栈顶"的错误日志，宿主不把它当故障：这一局以死亡结束。
    private static JsonObject AutoplayOwnerDies(Scenario scenario)
    {
        JsonObject One(string label, Func<Binding, bool> play, bool block)
        {
            int errors = Interventions.GameErrors;
            int tolerated = Interventions.ToleratedGameErrors;
            SubRun run = scenario.Play(label, (s, _) =>
            {
                Enter(s, RoomType.Monster);
                s.Settle();
                CombatState combat = CombatManager.Instance.DebugOnlyGetState()!;
                Creature me = s.Me.Creature;
                s.RunGame(PowerCmd.Apply<HellraiserPower>(new ThrowingPlayerChoiceContext(), me, 1m, me, null), "给玩家 Hellraiser");
                foreach (Creature enemy in combat.Enemies.ToList())
                {
                    s.RunGame(PowerCmd.Apply<ThornsPower>(new ThrowingPlayerChoiceContext(), enemy, 99m, enemy, null), "给敌人荆棘");
                }
                s.RunGame(CardPileCmd.Add(combat.CreateCard<BattleTrance>(s.Me), PileType.Hand), "手里放一张 Battle Trance");
                s.RunGame(CardPileCmd.Add(combat.CreateCard<StrikeIronclad>(s.Me), PileType.Draw, CardPilePosition.Top), "抽牌堆顶放一张打击");
                s.RunGame(CreatureCmd.SetCurrentHp(me, 1), "生命压到 1");
                if (block)
                {
                    s.RunGame(CreatureCmd.GainBlock(me, 999m, ValueProp.Unpowered, null), "给玩家格挡");
                }
            }, [play], stepLimit: 1);
            return new JsonObject
            {
                ["chosen"] = run.Frames[0].Bindings[run.Frames[0].Chosen].Label,
                ["end_reason"] = RunRecord.EndReasonName(run.Outcome!.EndReason),
                ["hp"] = run.Me.Creature.CurrentHp,
                ["errors_logged"] = Interventions.GameErrors - errors,
                ["tolerated_errors_logged"] = Interventions.ToleratedGameErrors - tolerated,
            };
        }

        return new JsonObject
        {
            ["turn_start"] = One("turn-start", Label("end_turn"), block: true),
            ["card_draw"] = One("card-draw", static binding => binding.Kind == BindingKind.PlayCard && binding.Card is BattleTrance, block: false),
        };
    }

    // 同一下里玩家先死、又回了血：只留一个敌人，生命压到 1、带 5 层荆棘（受伤之前先打攻击者）；玩家只剩 1 点生命、没有格挡，打出 Feed。
    // 荆棘先打死玩家，游戏记下战败；Feed 的伤害照样结算、打死敌人，致命时加最大生命也回同样多的生命，玩家活了过来，游戏只发"战斗结束"。
    // 原版在全体玩家死亡的那一刻就结束这一局；宿主也以死亡结束，不当故障。训练里遇到的是 Spiny Toad 的荆棘。
    private static JsonObject FatalAfterDeath(Scenario scenario)
    {
        int errors = Interventions.GameErrors;
        SubRun run = scenario.Play("thorns-feed", (s, _) =>
        {
            Enter(s, RoomType.Monster);
            s.Settle();
            CombatState combat = CombatManager.Instance.DebugOnlyGetState()!;
            Creature me = s.Me.Creature;
            List<Creature> enemies = combat.Enemies.ToList();
            s.RunGame(CreatureCmd.Kill(enemies.Skip(1).ToList()), "只留一个敌人");
            s.RunGame(CreatureCmd.SetCurrentHp(enemies[0], 1), "敌人生命压到 1");
            s.RunGame(PowerCmd.Apply<ThornsPower>(new ThrowingPlayerChoiceContext(), enemies[0], 5m, enemies[0], null), "给敌人荆棘");
            s.RunGame(CardPileCmd.Add(combat.CreateCard<Feed>(s.Me), PileType.Hand), "手里放一张 Feed");
            s.RunGame(CreatureCmd.SetCurrentHp(me, 1), "生命压到 1");
        }, [static binding => binding.Kind == BindingKind.PlayCard && binding.Card is Feed], stepLimit: 2);
        return new JsonObject
        {
            ["chosen"] = run.Frames[0].Bindings[run.Frames[0].Chosen].Label,
            ["end_reason"] = RunRecord.EndReasonName(run.Outcome!.EndReason),
            ["hp"] = run.Me.Creature.CurrentHp,
            ["steps"] = run.Outcome.Steps,
            ["errors_logged"] = Interventions.GameErrors - errors,
        };
    }

    // 游戏取消一个还没执行的动作：战斗结束时游戏对队列里还没开始的战斗动作逐个这样做。取消的最后一步投递一个延迟调用，
    // 它由有返回值的委托建成（把动作的完成任务置成已取消）；宿主在下一次抽队列时执行它，进程不因此退出。
    // 布置时建一个不进队列的钩子动作直接取消，不靠凑出"回合结束时分出胜负、队列里还排着动作"那个局面。
    private static JsonObject CancelGameAction(Scenario scenario)
    {
        bool canceledBeforeSettle = true;
        bool canceledAfterSettle = false;
        SubRun run = scenario.Play("hook-action", (s, _) =>
        {
            Enter(s, RoomType.Monster);
            s.Settle();
            GenericHookGameAction action = new(hookId: 0, s.Me.NetId, GameActionType.Combat);
            action.Cancel();
            canceledBeforeSettle = action.CompletionTask.IsCanceled;
            s.Settle();
            canceledAfterSettle = action.CompletionTask.IsCanceled;
        }, [Label("end_turn")], stepLimit: 1);
        return new JsonObject
        {
            ["canceled_before_settle"] = canceledBeforeSettle,
            ["canceled_after_settle"] = canceledAfterSettle,
            ["end_reason"] = RunRecord.EndReasonName(run.Outcome!.EndReason),
        };
    }

    // 回合结束时钩子里自动打出的牌要玩家选择，选完之后回合结束的流程分出胜负：玩家带 Stampede（回合结束时从手里随机自动打出一张攻击牌）
    // 和只剩 1 回合的 The Bomb（回合结束前炸所有敌人 40 点），手里只有一张 Headbutt，原来的手牌放进弃牌堆，唯一的敌人剩 20 点生命。
    // 结束回合：Headbutt 打不死敌人，接着让玩家从弃牌堆选一张放回抽牌堆顶。选完钩子动作完成；等它完成的回合结束流程就在这一刻接着跑，
    // 炸弹炸死敌人、战斗结束，游戏把这个已经完成的动作当成没开始的取消并移出队列，动作回来弹自己时队列里已经没有它。
    // 训练里遇到的是 Stone Calendar 在第 7 回合结束时打死 Boss。这一局接着到战斗奖励，游戏不记错误日志。
    private static JsonObject AutoplayChoiceEndsCombat(Scenario scenario)
    {
        int errors = Interventions.GameErrors;
        SubRun run = scenario.Play("stampede-headbutt", (s, _) =>
        {
            Enter(s, RoomType.Monster);
            s.Settle();
            CombatState combat = CombatManager.Instance.DebugOnlyGetState()!;
            Creature me = s.Me.Creature;
            s.RunGame(PowerCmd.Apply<StampedePower>(new ThrowingPlayerChoiceContext(), me, 1m, me, null), "给玩家 Stampede");
            s.RunGame(PowerCmd.Apply<TheBombPower>(new ThrowingPlayerChoiceContext(), me, 1m, me, null), "给玩家这回合结束就炸的 The Bomb");
            foreach (CardModel card in PileType.Hand.GetPile(s.Me).Cards.ToList())
            {
                s.RunGame(CardPileCmd.Add(card, PileType.Discard), "手牌放进弃牌堆");
            }
            s.RunGame(CardPileCmd.Add(combat.CreateCard<Headbutt>(s.Me), PileType.Hand), "手里放一张 Headbutt");
            List<Creature> enemies = combat.Enemies.ToList();
            s.RunGame(CreatureCmd.Kill(enemies.Skip(1).ToList()), "只留一个敌人");
            s.RunGame(CreatureCmd.SetCurrentHp(enemies[0], 20), "敌人生命压到 Headbutt 打不死、炸弹炸得死");
        }, [Label("end_turn"), Label("pick ")], stepLimit: 3);
        return new JsonObject
        {
            ["chosen"] = new JsonArray(run.Frames.Select(static frame => (JsonNode)$"{frame.Occasion} {frame.Bindings[frame.Chosen].Label}").ToArray()),
            ["end_reason"] = RunRecord.EndReasonName(run.Outcome!.EndReason),
            ["errors_logged"] = Interventions.GameErrors - errors,
        };
    }

    // 宝箱：一局拿箱里的遗物，一局跳过；再一局进房时步数额度已经用完，箱子不该被打开。
    private static JsonObject Treasure(Scenario scenario)
    {
        JsonObject facts = [];
        foreach ((string label, string wanted) in (ReadOnlySpan<(string, string)>)[("take", "take_relic"), ("skip", "skip_relic")])
        {
            int relicsBefore = 0;
            SubRun run = scenario.Play(label, (s, _) =>
            {
                relicsBefore = s.Me.Relics.Count;
                Enter(s, RoomType.Treasure);
            }, [Label("open_chest"), Label(wanted)], stepLimit: 3);
            SeenFrame frame = run.Frames.First(static frame => frame.Bindings.Any(static binding => binding.Kind == BindingKind.PickTreasureRelic));
            facts[label] = new JsonObject
            {
                ["before_opening"] = Labels(run.Frames[0]),
                ["treasure_labels"] = Labels(frame),
                ["chosen"] = frame.Bindings[frame.Chosen].Label,
                ["relics_gained"] = run.Me.Relics.Count - relicsBefore,
                ["next_occasion"] = run.Frames.SkipWhile(static frame => frame.Occasion == Occasion.Treasure).First().Occasion.ToString(),
            };
        }
        int goldBefore = 0;
        int relicsBeforeLimit = 0;
        SubRun limited = scenario.Play("limit", (s, _) =>
        {
            Enter(s, RoomType.Treasure);
            goldBefore = s.Me.Gold;
            relicsBeforeLimit = s.Me.Relics.Count;
        }, [], stepLimit: 0);
        facts["limit"] = new JsonObject
        {
            ["end_reason"] = RunRecord.EndReasonName(limited.Outcome!.EndReason),
            ["frames"] = limited.Frames.Count,
            ["gold_change"] = limited.Me.Gold - goldBefore,
            ["relics_gained"] = limited.Me.Relics.Count - relicsBeforeLimit,
        };
        return facts;
    }

    // 商店：买牌、遗物、药水各一件，删一张牌，离开。删过一次之后删牌服务不再出现。
    private static JsonObject Shop(Scenario scenario)
    {
        int deckBefore = 0;
        int relicsBefore = 0;
        SubRun run = scenario.Play("shop", (s, _) =>
        {
            s.RunGame(PlayerCmd.GainGold(9999, s.Me), "给金币");
            deckBefore = s.Me.Deck.Cards.Count;
            relicsBefore = s.Me.Relics.Count;
            Enter(s, RoomType.Shop);
        }, [Label("buy_card"), Label("buy_relic"), Label("buy_potion"), Label("remove_card"), Label("pick "), Label("confirm"), Label("leave_shop")], stepLimit: 12);
        List<SeenFrame> shopFrames = run.Frames.Where(static frame => frame.Occasion == Occasion.Shop).ToList();
        int removal = shopFrames.FindIndex(static frame => frame.Bindings[frame.Chosen].Label.StartsWith("remove_card", StringComparison.Ordinal));
        return new JsonObject
        {
            ["chosen"] = new JsonArray(run.Frames.Select(static frame => (JsonNode)frame.Bindings[frame.Chosen].Label).ToArray()),
            ["removal_offered_after_removing"] = removal >= 0 && shopFrames.Skip(removal + 1).Any(static frame => frame.Bindings.Any(static binding => binding.Label.StartsWith("remove_card", StringComparison.Ordinal))),
            ["deck_change"] = run.Me.Deck.Cards.Count - deckBefore,
            ["relics_gained"] = run.Me.Relics.Count - relicsBefore,
            ["potions_held"] = run.Me.Potions.Count(),
        };
    }

    // ---------- 对拍重走 ----------

    // 对拍重走商店里的三种点法，每种各存一份对拍记录和宿主照它重走的比对输入（见 RecordAndReplay），由比对程序比：
    // 带着 LordsParasol 进店，遗物替玩家买空货架、再让玩家选一张牌删；金币比货架上最贵的一件少 1 时点它，再买一张牌；
    // 药水栏满、金币够时点一瓶药水，再买一张牌。前两种重走照记录走完，最后一种宿主在那瓶药水上停下。
    // 另存一份不布置、从开局走两步的记录，给独立的 lockstep 命令照着重走（它不做布置）。
    private static JsonObject LockstepShop(Scenario scenario)
    {
        string root = scenario.LockstepDir!;
        JsonObject facts = [];

        facts["lords_parasol"] = RecordAndReplay(scenario, Path.Combine(root, "lords-parasol"), static (s, shop) =>
        {
            Obtain<LordsParasol>(s);
            shop.DeckAtEntry = [.. s.Me.Deck.Cards];
            Enter(s, RoomType.Shop);
            shop.Inventory = ((MerchantRoom)s.CurrentRun.CurrentRoom!).GetLocalInventory();
        }, click: null, wanted: [], stopAtShop: 1);

        facts["gold_short"] = RecordAndReplay(scenario, Path.Combine(root, "gold-short"), static (s, shop) =>
        {
            Enter(s, RoomType.Shop);
            MerchantInventory inventory = ((MerchantRoom)s.CurrentRun.CurrentRoom!).GetLocalInventory();
            shop.Target = inventory.AllEntries.Where(static entry => entry.IsStocked).MaxBy(static entry => entry.Cost)!;
            s.RunGame(PlayerCmd.SetGold(shop.Target.Cost - 1, s.Me), "金币比最贵的一件少 1");
        }, click: static shop => shop.Target!, wanted: [Label("buy_card")], stopAtShop: 2);

        facts["potion_slots_full"] = RecordAndReplay(scenario, Path.Combine(root, "potion-slots-full"), static (s, shop) =>
        {
            FillPotions<BloodPotion>(s);
            s.RunGame(PlayerCmd.GainGold(9999, s.Me), "给金币");
            Enter(s, RoomType.Shop);
            shop.Target = ((MerchantRoom)s.CurrentRun.CurrentRoom!).GetLocalInventory().PotionEntries.First(static entry => entry.IsStocked);
        }, click: static shop => shop.Target!, wanted: [Label("buy_card")], stopAtShop: 2);

        facts["opening"] = RecordAndReplay(scenario, Path.Combine(root, "opening"), static (_, _) => { }, click: null, wanted: [], stopAtShop: int.MaxValue, stopAtStep: OpeningSteps);
        return facts;
    }

    /// <summary>
    /// 同一个布置打两遍。第一遍替记录 mod：宿主照写好的打法打，对拍的挂钩写记录一侧的事件，另记选牌界面摆出的牌和选牌结果
    /// （记录 mod 自己记的那两种）；给了 <paramref name="click" /> 就在第一次停在商店时像玩家那样点那件商品（调它的购买入口，不经候选动作）；
    /// 第 <paramref name="stopAtShop" /> 次停在商店时、或者走到第 <paramref name="stopAtStep" /> 步时就此退到主菜单。这一遍存成一份对拍记录（开局档案是固定档案）。
    /// 第二遍经对拍重走（<see cref="LockstepReplay" />）照这份记录走，写宿主一侧的比对输入。两边的布置相同。
    /// </summary>
    private static JsonObject RecordAndReplay(Scenario scenario, string dir, Action<RunSession, ArrangedShop> arrange, Func<ArrangedShop, MerchantEntry>? click, Func<Binding, bool>[] wanted, int stopAtShop, int stopAtStep = int.MaxValue)
    {
        string recordDir = Path.Combine(dir, "record");
        Directory.CreateDirectory(recordDir);
        CharacterModel character = ModelDb.Character<Ironclad>();
        ArrangedShop recorded = new();
        string sideEvents = Path.Combine(dir, "record-side.jsonl");
        using (CaptureLog log = new(File.Create(sideEvents)))
        {
            LockstepHooks hooks = LockstepHooks.Install(log, static _ => { });
            RunSession session = new(scenario.Runtime, scenario.Vocabulary, scenario.CardLevels, Wire.DefaultEntityLimit, Wire.DefaultCandidateLimit);
            RecorderStandIn source = new(new ScriptedSource(wanted, null, null, null), hooks, log, () => recorded.Me, stopAtShop, stopAtStep, point =>
            {
                if (click == null)
                {
                    return;
                }
                MerchantEntry entry = click(recorded);
                recorded.TargetOffered = point.Bindings.Any(binding => ReferenceEquals(binding.ShopEntry, entry));
                recorded.GoldBeforeClick = session.Me.Gold;
                Task<bool> bought = entry.OnTryPurchaseWrapper(((MerchantRoom)session.CurrentRun.CurrentRoom!).GetLocalInventory());
                session.RunGame(bought, "像玩家那样点一件商品");
                recorded.ClickBought = bought.Result;
                recorded.GoldAfterClick = session.Me.Gold;
            });
            RunHeader header = Commands.Header(scenario.Vocabulary, Wire.DefaultEntityLimit, Wire.DefaultCandidateLimit, Seed, 0, character, int.MaxValue);
            try
            {
                session.Play(header, character, runId: 0, source, expectedRecord: null, lockstep: false, arrange: s =>
                {
                    recorded.Me = s.Me;
                    arrange(s, recorded);
                });
                throw new HostFailure(ExitCode.Unexpected, "记录一侧没有走到要退到主菜单的那次商店。");
            }
            catch (HostFailure failure) when (ReferenceEquals(failure, source.MainMenu))
            {
                // 记录一侧在这里退到主菜单。
            }
            finally
            {
                hooks.Remove();
            }
        }
        long untilSeq = WriteLockstepRecord(scenario, recordDir, sideEvents, character);
        File.Delete(sideEvents);

        LockstepRecord record = LockstepRecord.Load(recordDir, untilSeq);
        ArrangedShop replayed = new();
        JsonObject facts = new()
        {
            ["until_seq"] = untilSeq,
            ["record_inputs"] = new JsonArray(record.Inputs.Select(static input => (JsonNode)input.EventKind).ToArray()),
            ["record_gold_at_end"] = recorded.Me.Gold,
            ["target_offered"] = recorded.TargetOffered,
            ["click_bought"] = recorded.ClickBought,
            ["gold_before_click"] = recorded.GoldBeforeClick,
            ["gold_after_click"] = recorded.GoldAfterClick,
        };
        try
        {
            using FileStream capture = File.Create(Path.Combine(dir, "host.jsonl"));
            LockstepEnd end = LockstepReplay.Run(scenario.Runtime, scenario.Vocabulary, scenario.CardLevels, record, untilSeq, capture, frames: null, arrange: s =>
            {
                replayed.Me = s.Me;
                arrange(s, replayed);
            });
            facts["end_reason"] = end.Reason;
            facts["next_record_seq"] = end.Next?.Seq;
            facts["failure"] = null;
        }
        catch (HostFailure failure)
        {
            facts["end_reason"] = "failure";
            facts["failure"] = failure.Message;
        }
        facts["host_gold_at_end"] = replayed.Me.Gold;
        facts["target_stocked"] = new JsonArray(recorded.Target?.IsStocked, replayed.Target?.IsStocked);
        if (recorded.Inventory != null)
        {
            facts["shelf"] = new JsonArray(Shelf(recorded.Inventory), Shelf(replayed.Inventory!));
            facts["removed_deck_indexes"] = new JsonArray(RemovedDeckIndexes(recorded), RemovedDeckIndexes(replayed));
        }
        return facts;
    }

    // 游戏自己的货架，一格一项（不经对拍的挂钩）：种类、价格、这一遍走完后还在不在卖。
    private static JsonArray Shelf(MerchantInventory inventory)
    {
        List<MerchantEntry> entries = [.. inventory.CharacterCardEntries, .. inventory.ColorlessCardEntries, .. inventory.RelicEntries, .. inventory.PotionEntries];
        if (inventory.CardRemovalEntry is { } removal)
        {
            entries.Add(removal);
        }
        return new JsonArray(entries.Select(static entry => (JsonNode)new JsonObject
        {
            ["type"] = entry.GetType().Name,
            ["cost"] = entry.Cost,
            ["stocked"] = entry.IsStocked,
        }).ToArray());
    }

    // 进店前的牌组里，这一遍走完后不在牌组里的那几张实例的下标（按实例比，同名的牌分得清）。
    private static JsonArray RemovedDeckIndexes(ArrangedShop shop)
    {
        IReadOnlyList<CardModel> before = shop.DeckAtEntry!;
        return new JsonArray(Enumerable.Range(0, before.Count).Where(i => !shop.Me.Deck.Cards.Contains(before[i])).Select(static i => (JsonNode)i).ToArray());
    }

    // 记录一侧的事件存成记录 mod 的格式：开头是启动（游戏身份、开局档案的副本），挂钩记下的开局换成记录 mod 的开局事件，
    // 每个事件标上第 0 局，最后退到主菜单。返回退到主菜单那一号（有效范围到它之前）。
    private static long WriteLockstepRecord(Scenario scenario, string recordDir, string sideEvents, CharacterModel character)
    {
        JsonArray copies = [];
        foreach ((string relative, string content) in scenario.Runtime.ProfileFiles.OrderBy(static file => file.Key, StringComparer.Ordinal))
        {
            byte[] bytes = Encoding.UTF8.GetBytes(content);
            string copy = Path.Combine(recordDir, LockstepRecord.ProfileCopyDir, "default", "1", relative);
            Directory.CreateDirectory(Path.GetDirectoryName(copy)!);
            File.WriteAllBytes(copy, bytes);
            copies.Add(new JsonObject { ["path"] = $"default/1/{relative}", ["sha256"] = Convert.ToHexStringLower(SHA256.HashData(bytes)) });
        }
        List<JsonObject> events =
        [
            new JsonObject
            {
                ["kind"] = "launch",
                ["run"] = -1,
                ["game"] = new JsonObject { ["version"] = GameIdentity.Version, ["main_assembly_sha256"] = GameIdentity.MainAssemblySha256 },
                ["profile_copy"] = copies,
                ["patches"] = new JsonArray(),
            },
        ];
        foreach (string line in File.ReadLines(sideEvents))
        {
            JsonObject e = JsonNode.Parse(line)!.AsObject();
            if (e["kind"]!.GetValue<string>() == "host_run_started")
            {
                e = new JsonObject
                {
                    ["kind"] = "run_started",
                    ["from_save"] = false,
                    ["loaded_mods"] = new JsonArray("NeowMindRecorder"),
                    ["seed"] = Seed,
                    ["character"] = character.Id.ToString(),
                    ["ascension"] = 0,
                    ["players"] = new JsonArray(new JsonObject { ["net_id"] = e["local_net_id"]!.GetValue<ulong>() }),
                };
            }
            e["run"] = 0;
            events.Add(e);
        }
        events.Add(new JsonObject { ["kind"] = "main_menu", ["run"] = 0 });
        using FileStream file = File.Create(Path.Combine(recordDir, LockstepRecord.EventsFile));
        using GZipStream gzip = new(file, CompressionLevel.Optimal);
        for (int seq = 0; seq < events.Count; seq++)
        {
            JsonObject numbered = new() { ["seq"] = seq };
            foreach ((string key, JsonNode? value) in events[seq].ToList())
            {
                if (key == "seq")
                {
                    continue;
                }
                events[seq].Remove(key);
                numbered[key] = value;
            }
            gzip.Write(Encoding.UTF8.GetBytes(numbered.ToJsonString() + "\n"));
        }
        return events.Count - 1;
    }

    // 休息点的各种选项：种类从本机生成的词表里取（联机才有的修补除外），每种一局。原版就有的休息、升级不用布置，
    // 其余的靠遗物或牌带出来，布置写在下面；词表里多出一种没有布置的，它不会出现，核对就会失败。
    private static JsonObject RestSiteOptions(Scenario scenario)
    {
        Dictionary<string, Action<RunSession>> setups = new(StringComparer.Ordinal)
        {
            [nameof(LiftRestSiteOption)] = static s => Obtain<Girya>(s),
            [nameof(CookRestSiteOption)] = static s => Obtain<MeatCleaver>(s),
            [nameof(DigRestSiteOption)] = static s => Obtain<Shovel>(s),
            [nameof(KindleRestSiteOption)] = static s => Obtain<PumpkinCandle>(s),
            [nameof(CloneRestSiteOption)] = static s => Obtain<PaelsGrowth>(s),
            [nameof(HatchRestSiteOption)] = static s => s.RunGame(CardPileCmd.Add(s.CurrentRun.CreateCard<ByrdonisEgg>(s.Me), PileType.Deck), "牌组里放一张拜多尼斯蛋"),
        };
        JsonObject facts = [];
        foreach (string kind in scenario.Vocabulary.SubclassNames<RestSiteOption>())
        {
            if (kind == nameof(MendRestSiteOption))
            {
                continue;
            }
            Action<RunSession> setup = setups.GetValueOrDefault(kind, static _ => { });
            // 游戏自己报出每次点选项的结果：做成了没有。
            List<string> succeeded = [];
            void Note(RestSiteOption chosen, bool success, ulong player)
            {
                if (success)
                {
                    succeeded.Add(chosen.OptionId.ToString());
                }
            }
            RestSiteSynchronizer? synchronizer = null;
            SubRun run = scenario.Play(kind, (s, _) =>
            {
                setup(s);
                synchronizer = RunManager.Instance.RestSiteSynchronizer;
                synchronizer.AfterPlayerOptionChosen += Note;
                Enter(s, RoomType.RestSite);
            }, [binding => binding.RestOption?.GetType().Name == kind], stepLimit: 8, avoid: Label("cancel"));
            synchronizer!.AfterPlayerOptionChosen -= Note;
            SeenFrame frame = run.Frames.First(static frame => frame.Occasion == Occasion.RestSite);
            Binding chosen = frame.Bindings[frame.Chosen];
            facts[kind] = new JsonObject
            {
                ["offered"] = Labels(frame),
                ["chosen"] = chosen.Label,
                ["chosen_kind"] = chosen.RestOption?.GetType().Name,
                ["succeeded"] = new JsonArray(succeeded.Select(static id => (JsonNode)id).ToArray()),
                ["then"] = new JsonArray(run.Frames.SkipWhile(f => f != frame).Skip(1).Select(static f => (JsonNode)$"{f.Occasion} {f.Bindings[f.Chosen].Label}").ToArray()),
            };
        }
        return facts;
    }

    // 药水：栏满时奖励里的药水拿不了，丢掉一瓶再拿（替换）；战斗外用一瓶；战斗里对敌人用一瓶。
    private static JsonObject Potions(Scenario scenario)
    {
        SubRun replace = scenario.Play("replace", static (s, _) =>
        {
            FillPotions<BloodPotion>(s);
            s.RunGame(RewardsCmd.OfferCustom(s.Me, [new PotionReward(ModelDb.Potion<FirePotion>().ToMutable(), s.Me)]), "给一组带药水的奖励");
        }, [Label("discard_potion"), Label("take_reward model:POTION.FIRE_POTION"), Label("use_potion POTION.BLOOD_POTION")], stepLimit: 3);
        List<SeenFrame> rewards = replace.Frames.Where(static frame => frame.Occasion == Occasion.Rewards).ToList();
        int combatBefore = 0;
        SubRun combat = scenario.Play("combat", (s, _) =>
        {
            FillPotions<FirePotion>(s);
            combatBefore = s.Me.Potions.Count();
            Enter(s, RoomType.Monster);
        }, [Label("use_potion POTION.FIRE_POTION")], stepLimit: 1);
        return new JsonObject
        {
            ["potion_slots"] = replace.Me.MaxPotionCount,
            ["replace_frames"] = new JsonArray(rewards.Select(static frame => (JsonNode)Labels(frame)).ToArray()),
            ["replace_chosen"] = new JsonArray(replace.Frames.Select(static frame => (JsonNode)$"{frame.Occasion} {frame.Bindings[frame.Chosen].Label}").ToArray()),
            ["replace_potions_after"] = new JsonArray(replace.Me.Potions.Select(static potion => (JsonNode)potion.Id.ToString()).ToArray()),
            ["combat_chosen"] = new JsonArray(combat.Frames.Select(static frame => (JsonNode)$"{frame.Occasion} {frame.Bindings[frame.Chosen].Label}").ToArray()),
            ["combat_potions_before"] = combatBefore,
            ["combat_potions_after"] = combat.Me.Potions.Count(),
        };
    }

    // 拿着 Driftwood 领一个选牌奖励：先重抽，一局接着选一张牌，选完就停；一局接着跳过，再看一眼回到的那组奖励。
    private static JsonObject DriftwoodReroll(Scenario scenario)
    {
        JsonObject facts = [];
        foreach ((string label, Func<Binding, bool> then, int stepLimit) in (ReadOnlySpan<(string, Func<Binding, bool>, int)>)[("pick", static binding => binding.Kind == BindingKind.PickRewardCard, 3), ("skip", Label("reward_alternative Skip"), 4)])
        {
            List<string> deckBefore = [];
            SubRun run = scenario.Play(label, (s, _) =>
            {
                Obtain<Driftwood>(s);
                deckBefore = s.Me.Deck.Cards.Select(static card => card.Id.ToString()).ToList();
                s.RunGame(RewardsCmd.OfferCustom(s.Me, [new CardReward(CardCreationOptions.ForRoom(s.Me, RoomType.Monster), 3, s.Me)]), "给一组只有选牌奖励的奖励");
            }, [Label("take_reward"), Label("reward_alternative REROLL"), then, Label("leave_rewards")], stepLimit);
            List<string> added = run.Me.Deck.Cards.Select(static card => card.Id.ToString()).ToList();
            foreach (string id in deckBefore)
            {
                added.Remove(id);
            }
            SeenFrame? next = run.Frames.SkipWhile(static frame => frame.Occasion != Occasion.CardReward).SkipWhile(static frame => frame.Occasion == Occasion.CardReward).FirstOrDefault();
            facts[label] = new JsonObject
            {
                ["card_reward_frames"] = new JsonArray(run.Frames.Where(static frame => frame.Occasion == Occasion.CardReward).Select(static frame => (JsonNode)Labels(frame)).ToArray()),
                ["chosen"] = new JsonArray(run.Frames.Select(static frame => (JsonNode)$"{frame.Occasion} {frame.Bindings[frame.Chosen].Label}").ToArray()),
                ["deck_added"] = new JsonArray(added.Select(static id => (JsonNode)id).ToArray()),
                ["next_occasion"] = next?.Occasion.ToString(),
                ["next_labels"] = next == null ? null : Labels(next),
            };
        }
        return facts;
    }

    // ---------- 动作表示的验收：选牌按实例绑定、整包选、容量截断 ----------

    // 第一行：弃牌堆里两张编号、升级、附魔相同的牌，本场一张 1 费、一张 2 费；用头槌从弃牌堆选一张放到抽牌堆顶。
    // 两张各选一次，再从同一起点用写下的对局记录各重走一次。
    private static JsonObject DiscardCosts(Scenario scenario)
    {
        (SubRun Run, DiscardPair Pair) Pick(string label, bool cheap, bool permute, byte[]? replayOf = null)
        {
            DiscardPair pair = new();
            SubRun run = scenario.Play(label, (s, _) =>
            {
                Enter(s, RoomType.Monster);
                s.Settle();
                CombatState combat = CombatManager.Instance.DebugOnlyGetState()!;
                s.RunGame(CardPileCmd.Add(combat.CreateCard<Headbutt>(s.Me), PileType.Hand), "手里放一张头槌");
                pair.Cheap = combat.CreateCard<PerfectedStrike>(s.Me);
                pair.Cheap.EnergyCost.SetThisCombat(1);
                pair.Dear = combat.CreateCard<PerfectedStrike>(s.Me);
                s.RunGame(CardPileCmd.Add(pair.Cheap, PileType.Discard), "弃牌堆放一张本场 1 费的");
                s.RunGame(CardPileCmd.Add(pair.Dear, PileType.Discard), "弃牌堆放一张 2 费的");
                CardPile draw = s.Me.PlayerCombatState!.DrawPile;
                pair.DrawOrder = draw.Cards.Select(static card => card.Id.ToString()).ToList();
                if (permute)
                {
                    // 只倒转隐藏的抽牌顺序：堆里的牌不变。
                    foreach (CardModel card in draw.Cards.ToList())
                    {
                        draw.MoveToTopInternal(card);
                    }
                    pair.DrawOrder = draw.Cards.Select(static card => card.Id.ToString()).ToList();
                }
            }, [static binding => binding.Kind == BindingKind.PlayCard && binding.Card is Headbutt, binding => binding.Kind == BindingKind.PickCard && binding.Card == (cheap ? pair.Cheap : pair.Dear)], stepLimit: 2, replayOf: replayOf);
            return (run, pair);
        }

        (SubRun cheap, DiscardPair cheapPair) = Pick("cheap", cheap: true, permute: false);
        (SubRun dear, DiscardPair dearPair) = Pick("dear", cheap: false, permute: false);
        (SubRun cheapReplay, DiscardPair cheapReplayPair) = Pick("cheap-replay", cheap: true, permute: false, cheap.Record);
        (SubRun dearReplay, DiscardPair dearReplayPair) = Pick("dear-replay", cheap: false, permute: false, dear.Record);
        (SubRun permuted, DiscardPair permutedPair) = Pick("cheap-permuted", cheap: true, permute: true);

        SeenFrame selection = cheap.Frames.Single(static frame => frame.Occasion == Occasion.CardSelection);
        SeenFrame permutedSelection = permuted.Frames.Single(static frame => frame.Occasion == Occasion.CardSelection);
        JsonArray candidates = [];
        for (int i = 0; i < selection.Kept.Length; i++)
        {
            Binding binding = selection.Bindings[selection.Kept[i]];
            int pointer = CandidateInt(selection, i, CandidateField.FirstPointer);
            candidates.Add(new JsonObject
            {
                ["label"] = binding.Label,
                ["public_cost"] = EntityInt(selection.Frame, pointer, EntityField.FirstValue + EntityValue.CardCost),
                ["binds"] = binding.Card == cheapPair.Cheap ? "cost_1_instance" : binding.Card == cheapPair.Dear ? "cost_2_instance" : "other",
            });
        }
        return new JsonObject
        {
            ["candidate_count"] = Global(selection, GlobalField.CandidateCount),
            ["candidates"] = candidates,
            ["cheap_top_of_draw"] = TopOfDraw(cheap, cheapPair),
            ["dear_top_of_draw"] = TopOfDraw(dear, dearPair),
            ["cheap_replay_top_of_draw"] = TopOfDraw(cheapReplay, cheapReplayPair),
            ["dear_replay_top_of_draw"] = TopOfDraw(dearReplay, dearReplayPair),
            ["cheap_replay_identical"] = cheapReplay.Record!.AsSpan().SequenceEqual(cheap.Record),
            ["dear_replay_identical"] = dearReplay.Record!.AsSpan().SequenceEqual(dear.Record),
            ["permuted_draw_order_differs"] = !cheapPair.DrawOrder.SequenceEqual(permutedPair.DrawOrder),
            ["permuted_frame_identical"] = selection.Frame.AsSpan().SequenceEqual(permutedSelection.Frame),
            ["permuted_candidate_order_identical"] = selection.Kept.Select(k => selection.Bindings[k].Label).SequenceEqual(permutedSelection.Kept.Select(k => permutedSelection.Bindings[k].Label)),
        };
    }

    // 弃牌堆里两张未升级的 Rampage，其中一张照它打出后的规则多了 5 点牌面伤害（15 对 10）；用头槌从弃牌堆选一张时，
    // 两个候选动作所指的两条记录按各自的牌面分得清：只差在"伤害变量相对内容表同一级的差"那一格。
    private static JsonObject DiscardRampage(Scenario scenario)
    {
        CardModel? plain = null;
        CardModel? grown = null;
        SubRun run = scenario.Play("rampage", (s, _) =>
        {
            Enter(s, RoomType.Monster);
            s.Settle();
            CombatState combat = CombatManager.Instance.DebugOnlyGetState()!;
            s.RunGame(CardPileCmd.Add(combat.CreateCard<Headbutt>(s.Me), PileType.Hand), "手里放一张头槌");
            plain = combat.CreateCard<Rampage>(s.Me);
            grown = combat.CreateCard<Rampage>(s.Me);
            grown.DynamicVars.Damage.BaseValue += grown.DynamicVars["Increase"].BaseValue;
            s.RunGame(CardPileCmd.Add(plain, PileType.Discard), "弃牌堆放一张 10 伤的");
            s.RunGame(CardPileCmd.Add(grown, PileType.Discard), "弃牌堆放一张 15 伤的");
        }, [static binding => binding.Kind == BindingKind.PlayCard && binding.Card is Headbutt, binding => binding.Kind == BindingKind.PickCard && binding.Card == grown], stepLimit: 2);
        SeenFrame selection = run.Frames.Single(static frame => frame.Occasion == Occasion.CardSelection);
        JsonArray candidates = [];
        List<int[]> rows = [];
        for (int i = 0; i < selection.Kept.Length; i++)
        {
            Binding binding = selection.Bindings[selection.Kept[i]];
            int pointer = CandidateInt(selection, i, CandidateField.FirstPointer);
            int[] row = Enumerable.Range(0, Wire.EntityFieldCount).Select(field => EntityInt(selection.Frame, pointer, field)).ToArray();
            rows.Add(row);
            candidates.Add(new JsonObject
            {
                ["card"] = binding.Card!.Id.ToString(),
                ["damage"] = (int)binding.Card.DynamicVars.Damage.BaseValue,
                ["damage_change"] = row[EntityField.FirstValue + EntityValue.CardDamageChange],
                ["block_change"] = row[EntityField.FirstValue + EntityValue.CardBlockChange],
                ["other_change"] = row[EntityField.FirstValue + EntityValue.CardOtherChange],
            });
        }
        return new JsonObject
        {
            ["candidates"] = candidates,
            // 两条记录逐字段比，不同的字段下标（实体记录里从 0 起）。
            ["differing_fields"] = rows.Count != 2
                ? null
                : new JsonArray(Enumerable.Range(0, Wire.EntityFieldCount).Where(field => rows[0][field] != rows[1][field]).Select(static field => (JsonNode)field).ToArray()),
        };
    }

    // 带一瓶 Foul Potion 进普通商店：原版在货架界面没打开时能把它扔向商人，换 100 金币，这是一个模拟步。
    // 反例：同一瓶药水在开局的 Neow 事件和休息点里不出使用的候选动作（照样能丢）。
    private static JsonObject ShopFoulPotion(Scenario scenario)
    {
        static void Procure(RunSession s) => s.RunGame(PotionCmd.TryToProcure(ModelDb.Potion<FoulPotion>().ToMutable(), s.Me), "装一瓶 FoulPotion");

        int goldBefore = 0;
        SubRun shop = scenario.Play("shop-foul", (s, _) =>
        {
            Procure(s);
            goldBefore = s.Me.Gold;
            Enter(s, RoomType.Shop);
        }, [Label("use_potion POTION.FOUL_POTION")], stepLimit: 1);
        SeenFrame shopFrame = shop.Frames.First(static frame => frame.Occasion == Occasion.Shop);
        JsonObject elsewhere = [];
        foreach ((string label, RoomType? room) in ((string, RoomType?)[])[("neow", null), ("rest_site", RoomType.RestSite)])
        {
            SubRun run = scenario.Play($"foul-{label}", (s, _) =>
            {
                Procure(s);
                if (room is { } entered)
                {
                    Enter(s, entered);
                }
            }, [], stepLimit: 1);
            SeenFrame first = run.Frames[0];
            elsewhere[label] = new JsonObject { ["occasion"] = first.Occasion.ToString(), ["labels"] = Labels(first) };
        }
        return new JsonObject
        {
            ["shop_labels"] = Labels(shopFrame),
            ["chosen"] = shopFrame.Bindings[shopFrame.Chosen].Label,
            ["gold_change"] = shop.Me.Gold - goldBefore,
            ["steps"] = shop.Outcome!.Steps,
            ["end_reason"] = RunRecord.EndReasonName(shop.Outcome.EndReason),
            ["potions_after"] = new JsonArray(shop.Me.PotionSlots.OfType<PotionModel>().Select(static potion => (JsonNode)potion.Id.ToString()).ToArray()),
            ["elsewhere"] = elsewhere,
        };
    }

    // 第一行的抽牌堆一侧：抽牌堆里两张同样的牌（同一张卡，本场都没改过），手里放一张从抽牌堆选一张攻击牌进手牌的牌，打出它，
    // 选第一个指向这两张的候选动作。两局只对调这两张在隐藏的抽牌顺序里的先后。
    private static JsonObject DrawPileTwins(Scenario scenario)
    {
        (SubRun Run, Twins Twins) Pick(string label, bool firstOnTop)
        {
            Twins twins = new();
            SubRun run = scenario.Play(label, (s, _) =>
            {
                Enter(s, RoomType.Monster);
                s.Settle();
                CombatState combat = CombatManager.Instance.DebugOnlyGetState()!;
                s.RunGame(CardPileCmd.Add(combat.CreateCard<SecretWeapon>(s.Me), PileType.Hand), "手里放一张秘密武器");
                twins.First = combat.CreateCard<PerfectedStrike>(s.Me);
                twins.Second = combat.CreateCard<PerfectedStrike>(s.Me);
                s.RunGame(CardPileCmd.Add(twins.First, PileType.Draw), "抽牌堆底放一张");
                s.RunGame(CardPileCmd.Add(twins.Second, PileType.Draw), "抽牌堆底再放一张同样的");
                // 两张都挪到堆顶，后挪的在最上面：两局只有这两张的先后不同，堆里别的牌和它们的顺序都一样。
                CardPile draw = s.Me.PlayerCombatState!.DrawPile;
                draw.MoveToTopInternal(firstOnTop ? twins.Second : twins.First);
                draw.MoveToTopInternal(firstOnTop ? twins.First : twins.Second);
                twins.OnTop = twins.Name(draw.Cards[0]);
            }, [static binding => binding.Kind == BindingKind.PlayCard && binding.Card is SecretWeapon, binding => binding.Kind == BindingKind.PickCard && twins.Name(binding.Card) != null], stepLimit: 2);
            return (run, twins);
        }

        (SubRun firstRun, Twins firstTwins) = Pick("first-on-top", firstOnTop: true);
        (SubRun secondRun, Twins secondTwins) = Pick("second-on-top", firstOnTop: false);
        SeenFrame firstSelection = firstRun.Frames.Single(static frame => frame.Occasion == Occasion.CardSelection);
        SeenFrame secondSelection = secondRun.Frames.Single(static frame => frame.Occasion == Occasion.CardSelection);
        return new JsonObject
        {
            ["first_on_top"] = TwinFacts(firstRun, firstTwins, firstSelection),
            ["second_on_top"] = TwinFacts(secondRun, secondTwins, secondSelection),
            ["frame_identical"] = firstSelection.Frame.AsSpan().SequenceEqual(secondSelection.Frame),
            ["candidate_order_identical"] = firstSelection.Kept.Select(k => firstSelection.Bindings[k].Label).SequenceEqual(secondSelection.Kept.Select(k => secondSelection.Bindings[k].Label)),
        };
    }

    // 一局里指向那两张的候选动作：指向几条记录、按候选动作的先后各绑哪一张；选的是哪张，进了手牌的是哪张。
    private static JsonObject TwinFacts(SubRun run, Twins twins, SeenFrame selection)
    {
        int[] kept = selection.Kept.Where(k => twins.Name(selection.Bindings[k].Card) != null).ToArray();
        CardModel? inHand = run.Me.PlayerCombatState!.Hand.Cards.FirstOrDefault(card => twins.Name(card) != null);
        return new JsonObject
        {
            ["on_top"] = twins.OnTop,
            ["records"] = kept.Select(k => selection.Candidates[k].First).Distinct().Count(),
            ["bound"] = new JsonArray(kept.Select(k => (JsonNode)twins.Name(selection.Bindings[k].Card)!).ToArray()),
            ["chosen"] = twins.Name(selection.Bindings[selection.Chosen].Card),
            ["in_hand"] = inHand == null ? null : twins.Name(inHand),
        };
    }

    // 第二行：同样六张可区分的牌分成 ABC/DEF 和 ABD/CEF 两种包，逐个选包，再用写下的对局记录重走。
    private static JsonObject BundleGroups(Scenario scenario)
    {
        (string Name, int[][] Groups)[] groupings = [("ABC/DEF", [[0, 1, 2], [3, 4, 5]]), ("ABD/CEF", [[0, 1, 3], [2, 4, 5]])];
        JsonObject facts = [];
        foreach ((string name, int[][] groups) in groupings)
        {
            JsonArray picks = [];
            JsonNode? frameGroups = null;
            for (int pick = 0; pick < groups.Length; pick++)
            {
                int chosen = pick;
                (SubRun Run, BundleOutcome Outcome) Play(string label, byte[]? replayOf)
                {
                    BundleOutcome outcome = new();
                    SubRun run = scenario.Play(label, (s, _) =>
                    {
                        CardModel[] cards =
                        [
                            s.CurrentRun.CreateCard<Headbutt>(s.Me),
                            s.CurrentRun.CreateCard<PerfectedStrike>(s.Me),
                            s.CurrentRun.CreateCard<Cinder>(s.Me),
                            s.CurrentRun.CreateCard<Flatten>(s.Me),
                            s.CurrentRun.CreateCard<Predator>(s.Me),
                            s.CurrentRun.CreateCard<CelestialMight>(s.Me),
                        ];
                        outcome.Bundles = groups.Select(group => (IReadOnlyList<CardModel>)group.Select(index => cards[index]).ToList()).ToList();
                        List<CardModel> deckBefore = s.Me.Deck.Cards.ToList();
                        Task<IEnumerable<CardModel>> selecting = CardSelectCmd.FromChooseABundleScreen(s.Me, outcome.Bundles);
                        s.RunGame(selecting, "整包选牌");
                        outcome.Picked = selecting.Result.ToList();
                        s.RunGame(CardPileCmd.Add(outcome.Picked, PileType.Deck), "选的那一包放进牌组");
                        outcome.Added = s.Me.Deck.Cards.Except(deckBefore).ToList();
                    }, [binding => binding.Kind == BindingKind.PickBundle && binding.Index == chosen], stepLimit: 1, replayOf: replayOf);
                    return (run, outcome);
                }

                string label = $"{name.Replace('/', '-')}-{pick}";
                (SubRun run, BundleOutcome outcome) = Play(label, replayOf: null);
                (SubRun replay, BundleOutcome replayed) = Play($"{label}-replay", run.Record);
                SeenFrame frame = run.Frames.Single(static frame => frame.Occasion == Occasion.Bundle);
                frameGroups ??= FrameGroups(scenario, frame);
                picks.Add(new JsonObject
                {
                    ["picked_is_bundle"] = SameCards(outcome.Picked, outcome.Bundles[pick]),
                    ["added_to_deck_is_bundle"] = SameCards(outcome.Added, outcome.Bundles[pick]),
                    // 帧里被选的那个候选动作所指的选项，它的成员就是选了之后牌组里多出来的那几张。
                    ["frame_members_are_received"] = ChosenMembers(scenario, frame).SequenceEqual(Names(scenario, outcome.Added)),
                    ["bundle_steps_recorded"] = Encoding.UTF8.GetString(run.Record!).Split('\n').Count(static line => line.Contains(" bundle ", StringComparison.Ordinal)),
                    ["replay_identical"] = replay.Record!.AsSpan().SequenceEqual(run.Record),
                    ["replay_added_to_deck_is_bundle"] = SameCards(replayed.Added, replayed.Bundles[pick]),
                });
            }
            facts[name] = new JsonObject
            {
                ["frame_groups"] = frameGroups,
                ["picks"] = picks,
            };
        }
        return facts;
    }

    private static bool SameCards(IReadOnlyList<CardModel> actual, IReadOnlyList<CardModel> expected)
    {
        return actual.Count == expected.Count && expected.All(actual.Contains);
    }

    // 第三行，情形一：第 193 条实体记录是休息点能升级的那张牌，候选动作和它们的依赖装得下。
    private static JsonObject CapacityFits(Scenario scenario)
    {
        CardModel? upgradable = null;
        int fillerCount = 0;
        SubRun run = scenario.Play("fits", (s, _) =>
        {
            ReplaceDeck(s, []);
            // 牌组记录按词表编号排：其余的都是升过级、不能再升的牌，编号都比那一张小；玩家和初始遗物在前面占两条。
            List<CardModel> canonical = Distinct(scenario);
            CardModel last = canonical.Last(static card => card.IsUpgradable);
            List<CardModel> fillers = [];
            foreach (CardModel card in canonical.TakeWhile(card => card != last))
            {
                CardModel instance = s.CurrentRun.CreateCard(card, s.Me);
                CardCmd.Upgrade(instance);
                if (!instance.IsUpgradable)
                {
                    fillers.Add(instance);
                }
                if (fillers.Count == Wire.DefaultEntityLimit - 2)
                {
                    break;
                }
            }
            fillerCount = fillers.Count;
            upgradable = s.CurrentRun.CreateCard(last, s.Me);
            ReplaceDeck(s, [.. fillers, upgradable]);
            Enter(s, RoomType.RestSite);
        }, [Label("rest_option SMITH"), binding => binding.Kind == BindingKind.PickCard && binding.Card == upgradable, Label("confirm")], stepLimit: 4);
        SeenFrame selection = run.Frames.First(static frame => frame.Occasion == Occasion.CardSelection);
        int keptIndex = Array.FindIndex(selection.Kept, kept => selection.Bindings[kept].Card == upgradable);
        int pointer = keptIndex < 0 ? -1 : CandidateInt(selection, keptIndex, CandidateField.FirstPointer);
        return new JsonObject
        {
            ["fillers"] = fillerCount,
            ["card_index_before_truncation"] = keptIndex < 0 ? -1 : selection.Candidates[selection.Kept[keptIndex]].First,
            ["truncation"] = Truncation(selection),
            ["card_selectable"] = keptIndex >= 0,
            ["card_pointer_in_range"] = pointer >= 0 && pointer < Global(selection, GlobalField.EntityCount),
            ["card_record_is_card"] = pointer >= 0 && EntityInt(selection.Frame, pointer, EntityField.VocabularyId) == scenario.Vocabulary.Model(upgradable!.Id),
            ["card_upgraded_after"] = upgradable!.CurrentUpgradeLevel,
            ["outcome_overflow_frames"] = run.Outcome!.OverflowFrames,
            ["outcome_max_entities"] = run.Outcome.MaxEntitiesBeforeTruncation,
        };
    }

    // 第三行，情形二：选两张的多选，可选的牌比候选动作的上限多，只能舍掉一部分候选动作。
    private static JsonObject CapacityTruncates(Scenario scenario)
    {
        SubRun run = scenario.Play("truncates", (s, _) =>
        {
            ReplaceDeck(s, Distinct(scenario).Where(static card => card.IsRemovable).Take(Wire.DefaultEntityLimit - 1).Select(card => s.CurrentRun.CreateCard(card, s.Me)).ToList());
            s.RunGame(CardSelectCmd.FromDeckForRemoval(s.Me, new CardSelectorPrefs(CardSelectorPrefs.RemoveSelectionPrompt, 2)), "从牌组里选两张删掉");
        }, [], stepLimit: 3);
        SeenFrame selection = run.Frames.First(static frame => frame.Occasion == Occasion.CardSelection);
        int entityCount = Global(selection, GlobalField.EntityCount);
        int candidateCount = Global(selection, GlobalField.CandidateCount);
        bool referencesValid = true;
        for (int i = 0; i < Wire.DefaultCandidateLimit; i++)
        {
            int category = CandidateInt(selection, i, CandidateField.Category);
            if (i >= candidateCount)
            {
                referencesValid &= category == (int)CandidateCategory.Padding;
                continue;
            }
            // 选一张牌指向帧里的一条牌的记录（牌堆记录或选项），没有第二个指针；确认、跳过、取消不指任何记录。
            int first = CandidateInt(selection, i, CandidateField.FirstPointer);
            referencesValid &= category == (int)CandidateCategory.PickCard
                ? first >= 0 && first < entityCount && EntityInt(selection.Frame, first, EntityField.Kind) is (int)EntityKind.PileRecord or (int)EntityKind.Option
                : category is (int)CandidateCategory.Confirm or (int)CandidateCategory.Skip or (int)CandidateCategory.Cancel && first == -1;
            referencesValid &= CandidateInt(selection, i, CandidateField.SecondPointer) == -1;
        }
        return new JsonObject
        {
            ["selection_min_max"] = new JsonArray(Global(selection, GlobalField.SelectionMin), Global(selection, GlobalField.SelectionMax)),
            ["truncation"] = Truncation(selection),
            ["kept_references_valid"] = referencesValid,
            ["first_selection_auto"] = selection.Auto,
            ["selection_steps"] = run.Frames.Count(static frame => frame.Occasion == Occasion.CardSelection),
            ["outcome_overflow_frames"] = run.Outcome!.OverflowFrames,
            ["outcome_max_candidates"] = run.Outcome.MaxCandidatesBeforeTruncation,
        };
    }

    // 第三行，情形三：原版唯一的候选动作装不下（一包两百张），或者两个候选动作里只装得下一个（两包各一百张）。拒发帧、报格式容量不足并停下。
    private static JsonObject CapacityRefuses(Scenario scenario)
    {
        JsonObject facts = [];
        foreach ((string label, int[] sizes) in (ReadOnlySpan<(string, int[])>)[("sole", [200]), ("two", [100, 100])])
        {
            List<CardModel> offered = [];
            Task? selecting = null;
            SubRun run = scenario.Play(label, (s, _) =>
            {
                List<CardModel> cards = Distinct(scenario).Take(sizes.Sum()).Select(card => s.CurrentRun.CreateCard(card, s.Me)).ToList();
                offered = cards;
                List<IReadOnlyList<CardModel>> bundles = [];
                int start = 0;
                foreach (int size in sizes)
                {
                    bundles.Add(cards.GetRange(start, size));
                    start += size;
                }
                selecting = CardSelectCmd.FromChooseABundleScreen(s.Me, bundles);
                s.RunGame(selecting, "整包选牌");
            }, [], stepLimit: 2, expectFailure: true);
            facts[label] = new JsonObject
            {
                ["exit_code"] = run.Failure == null ? 0 : (int)run.Failure.Code,
                ["message"] = run.Failure?.Message,
                ["frames_sent"] = run.Frames.Count,
                ["selection_answered"] = selecting?.IsCompleted ?? false,
                ["bundle_cards_in_deck"] = run.Me.Deck.Cards.Count(offered.Contains),
            };
        }
        return facts;
    }

    // ---------- 走向文件 ----------

    // 走向文件只在写最后一行（结局）时写不进去：这一局要按宿主出错报出来，不能报成正常结局。
    private static JsonObject TraceEndFails(Scenario scenario)
    {
        SubRun run = scenario.Play("trace-end-fails", static (s, _) =>
        {
            Enter(s, RoomType.Monster);
            s.Settle();
            s.RunGame(CreatureCmd.Kill(s.Me.Creature), "玩家阵亡");
        }, [], stepLimit: 10, expectFailure: true, traceWriter: new FailingTraceWriter("end "));
        return new JsonObject
        {
            ["outcome_reported"] = run.Outcome != null,
            ["exit_code"] = run.Failure == null ? 0 : (int)run.Failure.Code,
            ["message"] = run.Failure?.Message,
        };
    }

    // ---------- 布置 ----------

    // 生命加到打不死。置换检查也用它把一批局布置成走得到后两幕。
    internal static void Mighty(RunSession s)
    {
        s.RunGame(CreatureCmd.SetMaxHp(s.Me.Creature, 9999), "加最大生命");
        s.RunGame(CreatureCmd.SetCurrentHp(s.Me.Creature, 9999), "回满生命");
    }

    // 经游戏自己的调试入口进一个房间（只给测试和开发命令用的那个入口）。
    private static void Enter(RunSession s, RoomType room)
    {
        s.RunGame(RunManager.Instance.EnterRoomDebug(room), $"进{room}房间");
    }

    private static void Obtain<T>(RunSession s)
        where T : RelicModel
    {
        s.RunGame(RelicCmd.Obtain(ModelDb.Relic<T>().ToMutable(), s.Me), $"取得 {typeof(T).Name}");
    }

    private static void FillPotions<T>(RunSession s)
        where T : PotionModel
    {
        while (s.Me.HasOpenPotionSlots)
        {
            s.RunGame(PotionCmd.TryToProcure(ModelDb.Potion<T>().ToMutable(), s.Me), $"装一瓶 {typeof(T).Name}");
        }
    }

    // 直接换掉牌组里的牌，不经取得牌的钩子（布置用，不是规则动作）。
    private static void ReplaceDeck(RunSession s, IReadOnlyList<CardModel> cards)
    {
        s.Me.Deck.Clear();
        foreach (CardModel card in cards)
        {
            s.Me.Deck.AddInternal(card);
        }
    }

    // 全部牌按词表编号排好，编号各不相同。
    private static List<CardModel> Distinct(Scenario scenario)
    {
        return ModelDb.AllCards.OrderBy(card => scenario.Vocabulary.Model(card.Id)).ToList();
    }

    // 每场战斗开始时敌人的生命压到 1。置换检查也用它。
    internal static void WeakenEnemies(CombatState state)
    {
        foreach (Creature enemy in state.Enemies)
        {
            TaskHelper.RunSafely(CreatureCmd.SetCurrentHp(enemy, 1));
        }
    }

    // ---------- 读帧 ----------

    private static Func<Binding, bool> Label(string prefix)
    {
        return binding => binding.Label.StartsWith(prefix, StringComparison.Ordinal);
    }

    private static JsonArray Labels(SeenFrame frame)
    {
        return new JsonArray(frame.Kept.Select(kept => (JsonNode)frame.Bindings[kept].Label).ToArray());
    }

    private static JsonObject Occasions(SubRun run)
    {
        JsonObject counts = [];
        foreach (IGrouping<Occasion, SeenFrame> group in run.Frames.GroupBy(static frame => frame.Occasion).OrderBy(static group => group.Key))
        {
            counts[group.Key.ToString()] = group.Count();
        }
        return counts;
    }

    private static JsonObject Truncation(SeenFrame frame)
    {
        return new JsonObject
        {
            ["overflow"] = Global(frame, GlobalField.Overflow),
            ["entities_before"] = Global(frame, GlobalField.EntitiesBeforeTruncation),
            ["entities_kept"] = Global(frame, GlobalField.EntityCount),
            ["candidates_before"] = Global(frame, GlobalField.CandidatesBeforeTruncation),
            ["candidates_kept"] = Global(frame, GlobalField.CandidateCount),
        };
    }

    private static JsonObject TopOfDraw(SubRun run, DiscardPair pair)
    {
        CardModel top = run.Me.PlayerCombatState!.DrawPile.Cards[0];
        return new JsonObject
        {
            ["instance"] = top == pair.Cheap ? "cost_1_instance" : top == pair.Dear ? "cost_2_instance" : "other",
            ["cost"] = top.EnergyCost.GetWithModifiers(CostModifiers.All),
        };
    }

    // 帧里每个选包候选动作所指的选项和它的成员（词表名和张数）：只看帧，看得出两种分组。
    private static JsonArray FrameGroups(Scenario scenario, SeenFrame frame)
    {
        JsonArray groups = [];
        for (int i = 0; i < Global(frame, GlobalField.CandidateCount); i++)
        {
            groups.Add(new JsonArray(Members(scenario, frame, CandidateInt(frame, i, CandidateField.FirstPointer)).Select(static member => (JsonNode)member).ToArray()));
        }
        return groups;
    }

    // 帧里被选的那个候选动作所指的选项的成员。
    private static List<string> ChosenMembers(Scenario scenario, SeenFrame frame)
    {
        int candidate = Array.IndexOf(frame.Kept, frame.Chosen);
        return Members(scenario, frame, CandidateInt(frame, candidate, CandidateField.FirstPointer));
    }

    private static List<string> Members(Scenario scenario, SeenFrame frame, int option)
    {
        List<string> members = [];
        for (int e = 0; e < Global(frame, GlobalField.EntityCount); e++)
        {
            if (EntityInt(frame.Frame, e, EntityField.Kind) == (int)EntityKind.OptionMember && EntityInt(frame.Frame, e, EntityField.Owner) == option)
            {
                members.Add($"{scenario.Vocabulary.Name(EntityInt(frame.Frame, e, EntityField.VocabularyId))}x{EntityInt(frame.Frame, e, EntityField.FirstValue + EntityValue.MemberCount)}");
            }
        }
        members.Sort(StringComparer.Ordinal);
        return members;
    }

    // 一些牌按和成员同样的写法列出：词表名和张数。
    private static List<string> Names(Scenario scenario, IEnumerable<CardModel> cards)
    {
        List<string> names = cards.GroupBy(card => scenario.Vocabulary.Name(scenario.Vocabulary.Model(card.Id))).Select(static group => $"{group.Key}x{group.Count()}").ToList();
        names.Sort(StringComparer.Ordinal);
        return names;
    }

    private static int Global(SeenFrame frame, int field) => Int(frame.Frame, field);

    private static int EntityInt(byte[] frame, int entity, int field) => Int(frame, EntityBase + entity * Wire.EntityFieldCount + field);

    private static int CandidateInt(SeenFrame frame, int candidate, int field)
    {
        return Int(frame.Frame, EntityBase + Wire.DefaultEntityLimit * Wire.EntityFieldCount + candidate * Wire.CandidateFieldCount + field);
    }

    private static int Int(byte[] frame, int index) => BinaryPrimitives.ReadInt32LittleEndian(frame.AsSpan(index * sizeof(int)));

    // ---------- 一局 ----------

    /// <summary>一次布置好的打法：开局、布置、经 <see cref="RunSession" /> 打到结局或停下。</summary>
    private sealed class Scenario(GameRuntime runtime, Vocabulary vocabulary, CardLevels cardLevels, string name, string? traceDir, Channel? client, string? lockstepDir)
    {
        public GameRuntime Runtime => runtime;

        public Vocabulary Vocabulary => vocabulary;

        public CardLevels CardLevels => cardLevels;

        /// <summary>对拍的核对场景把两边的事件写在这里（<c>--lockstep-out</c>）。</summary>
        public string? LockstepDir => lockstepDir;

        /// <param name="wanted">依次想选的动作；轮到的那条在帧里没有就随机选。</param>
        /// <param name="replayOf">给了就不按 <paramref name="wanted" />，照这份对局记录逐步重走，生成的每一行都要和它相同。</param>
        /// <param name="avoid">随机选时不选这种动作（帧里还有别的可选时）。</param>
        /// <param name="expectFailure">这一局本该被宿主拒绝；不是的话宿主出错就让这次核对失败。</param>
        /// <param name="traceWriter">不按 <c>--trace-dir</c> 写走向文件，改写到这里。</param>
        /// <param name="seed">游戏种子；不给就用各项核对共用的那一个。</param>
        /// <param name="finishRun">打赢最终 Boss 之后接着走到游戏宣布通关（对拍重走的打法，见 <see cref="RunSession.Play" />）。</param>
        public SubRun Play(
            string label,
            Action<RunSession, SubRun> arrange,
            Func<Binding, bool>[] wanted,
            int stepLimit,
            bool weakEnemies = false,
            int ascension = 0,
            byte[]? replayOf = null,
            Func<Binding, bool>? avoid = null,
            bool expectFailure = false,
            TextWriter? traceWriter = null,
            string seed = Seed,
            bool finishRun = false)
        {
            RecordedRun? recorded = replayOf == null ? null : RecordedRun.Parse(replayOf);
            // 照对局记录重走的局不问客户端。
            Channel? asked = recorded == null ? client : null;
            ScriptedSource source = new(wanted, avoid, recorded == null ? null : new RecordDecisionSource(recorded), asked == null ? null : new ChannelDecisionSource(asked));
            SubRun sub = new(source);
            RunSession session = new(runtime, vocabulary, cardLevels, Wire.DefaultEntityLimit, Wire.DefaultCandidateLimit);
            CharacterModel character = ModelDb.Character<Ironclad>();
            RunHeader header = Commands.Header(vocabulary, Wire.DefaultEntityLimit, Wire.DefaultCandidateLimit, seed, ascension, character, stepLimit);
            using StreamWriter? trace = traceDir == null
                ? null
                : new StreamWriter(Path.Combine(traceDir, $"{name}-{label}.trace"), append: false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false)) { AutoFlush = true, NewLine = "\n" };
            session.Trace = traceWriter ?? trace;
            if (weakEnemies)
            {
                CombatManager.Instance.CombatSetUp += WeakenEnemies;
            }
            try
            {
                RunResult result = session.Play(header, character, runId: 0, source, expectedRecord: recorded?.Lines, lockstep: false, arrange: s =>
                {
                    sub.Run = s.CurrentRun;
                    sub.Me = s.Me;
                    arrange(s, sub);
                }, finishRun: finishRun);
                sub.Outcome = result.Outcome;
                sub.Record = result.Record;
                if (asked != null)
                {
                    byte[] payload = new byte[Wire.OutcomeBytes];
                    (result.Outcome with { RecordSha256 = SHA256.HashData(result.Record) }).Write(payload);
                    asked.Send(MessageType.Outcome, payload);
                }
            }
            catch (HostFailure failure) when (expectFailure)
            {
                sub.Failure = failure;
                if (asked != null)
                {
                    Commands.SendFault(asked, failure);
                }
            }
            finally
            {
                CombatManager.Instance.CombatSetUp -= WeakenEnemies;
            }
            return sub;
        }
    }

    private sealed class SubRun(ScriptedSource source)
    {
        public List<SeenFrame> Frames => source.Frames;

        public RunState Run { get; set; } = null!;

        public Player Me { get; set; } = null!;

        public Outcome? Outcome { get; set; }

        public byte[]? Record { get; set; }

        public HostFailure? Failure { get; set; }
    }

    /// <summary>一步看到的东西：帧、帧里留下的候选动作在截断前列表里的下标、截断前的候选动作和绑定、选了哪个。</summary>
    private sealed record SeenFrame(int Step, Occasion Occasion, byte[] Frame, int[] Kept, CandidateDraft[] Candidates, Binding[] Bindings, int Chosen, bool Auto);

    /// <summary>对拍的核对场景里一遍布置好的商店：本地玩家，以及要像玩家那样点的那件商品；记录一侧另记下点之前后的事实。</summary>
    private sealed class ArrangedShop
    {
        public Player Me { get; set; } = null!;

        public MerchantEntry? Target { get; set; }

        public bool TargetOffered { get; set; }

        public bool ClickBought { get; set; }

        public int GoldBeforeClick { get; set; }

        public int GoldAfterClick { get; set; }

        /// <summary>进店前的牌组（实例）。遗物替玩家买下的牌接在后面，所以它的下标就是选牌结果里的牌组下标。</summary>
        public List<CardModel>? DeckAtEntry { get; set; }

        /// <summary>进店后游戏的货架。</summary>
        public MerchantInventory? Inventory { get; set; }
    }

    /// <summary>
    /// 对拍的核对场景里替记录 mod 的一方：动作照写好的打法选；每次选牌照记录 mod 记下选牌界面摆出的牌（<c>choice_options</c>）
    /// 和选牌结果（<c>choice_result</c>）；第一次停在商店时先做 <c>atFirstShop</c>（像玩家那样点一件商品）；
    /// 第 <c>stopAtShop</c> 次停在商店时、或者第 <c>stopAtStep</c> 步及以后要玩家选时以 <see cref="MainMenu" /> 停下这一局。
    /// </summary>
    private sealed class RecorderStandIn(IDecisionSource scripted, LockstepHooks hooks, CaptureLog log, Func<Player> me, int stopAtShop, int stopAtStep, Action<DecisionPoint> atFirstShop) : IDecisionSource
    {
        private int _shops;
        private uint _choices;
        private SelectionState? _offered;

        /// <summary>退到主菜单：这一局在这里停下，不再记。</summary>
        public HostFailure MainMenu { get; } = new(ExitCode.Ok, "记录一侧退到主菜单。");

        public int Choose(int step, ReadOnlySpan<byte> frame, IReadOnlyList<int> keptCandidates, DecisionPoint point)
        {
            if ((point.Occasion == Occasion.Shop && ++_shops == stopAtShop) || step >= stopAtStep)
            {
                throw MainMenu;
            }
            if (point.Occasion == Occasion.Shop && _shops == 1)
            {
                atFirstShop(point);
            }
            NoteOffer(point);
            int chosen = scripted.Choose(step, frame, keptCandidates, point);
            NoteResult(point, point.Bindings[chosen]);
            return chosen;
        }

        public void Auto(int step, ReadOnlySpan<byte> frame, DecisionPoint point)
        {
            NoteOffer(point);
            scripted.Auto(step, frame, point);
            NoteResult(point, point.Bindings[0]);
        }

        public void Stopped()
        {
            hooks.Stop();
            scripted.Stopped();
        }

        // 一次选牌第一次问到时，记下选牌界面摆出的牌（实机上界面摆出时记录 mod 记的那一笔）。
        private void NoteOffer(DecisionPoint point)
        {
            if (point.Occasion != Occasion.CardSelection || ReferenceEquals(point.Selection, _offered))
            {
                return;
            }
            SelectionState offered = point.Selection!;
            _offered = offered;
            log.Write("choice_options", w =>
            {
                w.WriteString("method", offered.Request.EntryPoint);
                w.WritePropertyName("args");
                w.WriteStartObject();
                w.WritePropertyName("cards");
                LockstepInputs.WriteOfferedCards(w, offered);
                w.WriteEndObject();
            });
        }

        // 这一步结束了这次选牌时，记下选牌结果：实机上选牌界面交回结果时游戏同步的那一份（宿主登记成本地玩家的选择器，游戏不同步它）。
        // 结束的判断同宿主的选择器：确认、跳过、取消，或者选满了而不要求手动确认。核对场景里只有从牌组里选的。
        private void NoteResult(DecisionPoint point, Binding binding)
        {
            if (point.Occasion != Occasion.CardSelection)
            {
                return;
            }
            SelectionState selection = point.Selection!;
            List<CardModel> picked = [.. selection.Picked];
            if (binding.Kind == BindingKind.PickCard)
            {
                picked.Add(binding.Card!);
                if ((picked.Count < selection.MaxSelect && picked.Count < selection.Options.Count) || selection.Request.RequiresManualConfirmation)
                {
                    return;
                }
            }
            else if (binding.Kind is BindingKind.Skip or BindingKind.Cancel)
            {
                picked.Clear();
            }
            if (!selection.Request.EntryPoint.StartsWith("FromDeck", StringComparison.Ordinal))
            {
                throw new HostFailure(ExitCode.Unexpected, $"核对场景只会记从牌组里选的结果，这次是 {selection.Request.EntryPoint}。");
            }
            NetPlayerChoiceResult result = PlayerChoiceResult.FromMutableDeckCards(picked).ToNetData();
            uint choiceId = _choices++;
            log.Write("choice_result", w =>
            {
                w.WriteNumber("player", me().NetId);
                w.WriteNumber("choice_id", choiceId);
                w.WritePropertyName("result");
                StateDump.Write(w, result);
            });
        }
    }

    /// <summary>
    /// 动作按写好的偏好依次选：轮到的那一条在帧里有符合的候选动作就选它，否则在帧里的候选动作里用固定随机数随机选一个
    /// （给了要避开的就先在其余的里选）。宿主自己走的步要是正好符合轮到的那一条，也算选过了。
    /// 给了对局记录就照记录选；给了客户端就把帧发给它、照它回的选，写好的偏好不用。
    /// </summary>
    private sealed class ScriptedSource(Func<Binding, bool>[] wanted, Func<Binding, bool>? avoid, RecordDecisionSource? replay, ChannelDecisionSource? client) : IDecisionSource
    {
        private readonly Random _random = new(0);
        private int _next;

        public List<SeenFrame> Frames { get; } = [];

        public int Choose(int step, ReadOnlySpan<byte> frame, IReadOnlyList<int> keptCandidates, DecisionPoint point)
        {
            int chosen = replay?.Choose(step, frame, keptCandidates, point) ?? client?.Choose(step, frame, keptCandidates, point) ?? Script(keptCandidates, point);
            Frames.Add(new SeenFrame(step, point.Occasion, frame.ToArray(), [.. keptCandidates], [.. point.Candidates], [.. point.Bindings], chosen, Auto: false));
            return chosen;
        }

        private int Script(IReadOnlyList<int> keptCandidates, DecisionPoint point)
        {
            if (_next < wanted.Length)
            {
                foreach (int kept in keptCandidates)
                {
                    if (wanted[_next](point.Bindings[kept]))
                    {
                        _next++;
                        return kept;
                    }
                }
            }
            List<int> allowed = avoid == null ? [.. keptCandidates] : keptCandidates.Where(kept => !avoid(point.Bindings[kept])).ToList();
            if (allowed.Count == 0)
            {
                allowed = [.. keptCandidates];
            }
            return allowed[_random.Next(allowed.Count)];
        }

        public void Auto(int step, ReadOnlySpan<byte> frame, DecisionPoint point)
        {
            if (_next < wanted.Length && wanted[_next](point.Bindings[0]))
            {
                _next++;
            }
            Frames.Add(new SeenFrame(step, point.Occasion, frame.ToArray(), [0], [.. point.Candidates], [.. point.Bindings], 0, Auto: true));
        }
    }

    // 写到以给定前缀开头的那一行时报写盘错误，其余各行丢掉。
    private sealed class FailingTraceWriter(string failingPrefix) : TextWriter
    {
        public override Encoding Encoding => Encoding.UTF8;

        public override void Write(string? value)
        {
            if (value != null && value.StartsWith(failingPrefix, StringComparison.Ordinal))
            {
                throw new IOException("核对用的写入器：磁盘满了。");
            }
        }
    }

    private sealed class DiscardPair
    {
        public CardModel Cheap { get; set; } = null!;

        public CardModel Dear { get; set; } = null!;

        public List<string> DrawOrder { get; set; } = [];
    }

    private sealed class Twins
    {
        public CardModel First { get; set; } = null!;

        public CardModel Second { get; set; } = null!;

        /// <summary>布置完时抽牌堆顶是哪一张。</summary>
        public string? OnTop { get; set; }

        public string? Name(CardModel? card) => card == null ? null : card == First ? "first" : card == Second ? "second" : null;
    }

    private sealed class BundleOutcome
    {
        public List<IReadOnlyList<CardModel>> Bundles { get; set; } = [];

        public List<CardModel> Picked { get; set; } = [];

        public List<CardModel> Added { get; set; } = [];
    }
}
