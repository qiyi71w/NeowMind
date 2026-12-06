using System.Reflection;
using System.Text.Json.Nodes;
using HarmonyLib;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Runs.History;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.TestSupport;
using NeowMind.Host.Engine;

namespace NeowMind.Host.Game;

/// <summary>
/// 核对用（<c>neowmind-host check-branch --site 名字</c>）：在布置好的局面里走到某一处换回实机分支的地方，
/// 打印走到之后看得到的事实（一行 JSON），由测试判断那是不是只有实机分支才有的结果。
/// 局面靠这里的办法布置：改档案里的几项再载入、直接取得遗物、经游戏自己的调试入口进房间、调游戏的私有方法。
/// 这些办法只在这个子命令里，<c>serve</c>、<c>replay</c>、<c>lockstep</c> 走不到。
/// </summary>
internal static class RealBranchChecks
{
    /// <summary>几个游戏种子（规范写法）。各项核对的结果只由种子和档案决定，逐次相同。</summary>
    private static readonly string[] Seeds = ["QT0UHE6L1110", "YJEEMT76YSMP", "CC42XL1NNTZM", "7A2B9C4D5E6F"];

    private static readonly Dictionary<string, Func<Arrangement, JsonObject>> Sites = new(StringComparer.Ordinal)
    {
        ["bundle"] = Bundle,
        ["rewards"] = Rewards,
        ["lords-parasol"] = LordsParasolPurchases,
        ["merchant-potion"] = MerchantPotion,
        ["merchant-exit"] = MerchantExit,
        ["cauldron"] = CauldronRewards,
        ["calling-bell"] = CallingBellRewards,
        ["act-list"] = ActList,
        ["discovery-order"] = DiscoveryOrder,
        ["tutorial-room"] = TutorialRoom,
        ["map-point-stats"] = MapPointStats,
        ["rest-site"] = RestSite,
        ["selector-reset"] = SelectorReset,
        ["energy-override"] = EnergyOverride,
        ["deprived"] = DeprivedCards,
        ["game-action"] = BrokenGameAction,
        ["rng-injector"] = RngInjector,
    };

    public static int Run(string gameDir, string site)
    {
        if (!Sites.TryGetValue(site, out Func<Arrangement, JsonObject>? check))
        {
            throw new HostFailure(ExitCode.Usage, $"没有叫 {site} 的核对，有：{string.Join("、", Sites.Keys)}。");
        }
        GameRuntime runtime = GameRuntime.Start(gameDir, languageOverride: null);
        Arrangement arrangement = new(runtime);
        ScreenStandIns.Current = arrangement.Player;
        JsonObject facts = check(arrangement);
        Console.WriteLine(facts.ToJsonString());
        return 0;
    }

    // ---------- 界面节点上的几处 ----------

    // 整包选牌：选第二包，牌组里加进来的恰好是第二包的那几张（测试分支总是第一包）。
    private static JsonObject Bundle(Arrangement a)
    {
        Player me = a.Start(Seeds[0]).Me;
        a.Player.BundleChoice = 1;
        List<CardModel> before = me.Deck.Cards.ToList();
        a.Loop.Run(RelicCmd.Obtain(ModelDb.Relic<ScrollBoxes>().ToMutable(), me), "取得 ScrollBoxes");
        IReadOnlyList<IReadOnlyList<CardModel>> bundles = a.Player.BundlesShown.Single();
        List<CardModel> added = me.Deck.Cards.Except(before).ToList();
        return new JsonObject
        {
            ["bundles"] = new JsonArray(bundles.Select(static bundle => (JsonNode)Ids(bundle)).ToArray()),
            ["chosen"] = a.Player.BundleChoice,
            ["added_to_deck"] = Ids(added),
            ["added_are_chosen_instances"] = added.Count == bundles[1].Count && bundles[1].All(added.Contains),
        };
    }

    // 奖励界面：游戏打开奖励界面，玩家不领就离开，奖励留着没拿（测试分支不开界面，按顺序全领）。
    private static JsonObject Rewards(Arrangement a)
    {
        Player me = a.Start(Seeds[0]).Me;
        RelicModel anchor = ModelDb.Relic<Anchor>();
        a.Player.TakeRewards = false;
        a.Loop.Run(RewardsCmd.OfferCustom(me, [new RelicReward(anchor.ToMutable(), me)]), "给一组奖励");
        return new JsonObject
        {
            ["screens_shown"] = a.Player.RewardsShown.Count,
            ["taken"] = me.Relics.Any(relic => relic.Id == anchor.Id),
        };
    }

    // LordsParasol：进商店就把全部商品买下，再删一张牌。买第一件之前实机分支先调两次等待（0.75 秒、1 秒，宿主里不真等），
    // 测试分支没有这两次。实机上先等的那一帧宿主等不到（见设计文档）。
    private static JsonObject LordsParasolPurchases(Arrangement a)
    {
        Player me = a.Start(Seeds[0]).Me;
        a.Loop.Run(RelicCmd.Obtain(ModelDb.Relic<LordsParasol>().ToMutable(), me), "取得 LordsParasol");
        int gold = me.Gold;
        int deck = me.Deck.Cards.Count;
        Probes.Patch(AccessTools.Method(typeof(Cmd), nameof(Cmd.Wait), [typeof(float), typeof(bool)]), prefix: new HarmonyMethod(typeof(RealBranchChecks), nameof(RecordWait)));
        // Cmd.Wait 很短，启动时换回分支、编译 PurchaseEverything 的那一次已经把它内联进去了，探针看不到；
        // 给 PurchaseEverything 加一个什么也不做的前置补丁，它就带着探针重新编译一次。
        Probes.Patch(AccessTools.AsyncMoveNext(AccessTools.Method(typeof(LordsParasol), "PurchaseEverything")), prefix: new HarmonyMethod(typeof(RealBranchChecks), nameof(Recompile)));
        MerchantInventory inventory;
        using (CardSelectCmd.UseSelector(new FirstCards(), localOnly: true))
        {
            inventory = a.EnterShop().GetLocalInventory();
            a.Loop.Drain();
        }
        return new JsonObject
        {
            ["waits"] = new JsonArray(Waits.Select(static seconds => (JsonNode)seconds).ToArray()),
            ["stocked_left"] = Stocked(inventory),
            ["gold_change"] = me.Gold - gold,
            ["card_entries"] = inventory.CharacterCardEntries.Count + inventory.ColorlessCardEntries.Count,
            ["deck_change"] = me.Deck.Cards.Count - deck,
            ["relic_entries"] = inventory.RelicEntries.Count,
            ["potion_entries"] = inventory.PotionEntries.Count,
            ["potions"] = me.Potions.Count(),
        };
    }

    // ---------- 随机数和生成 ----------

    // 药水价格：再算一次价格，商店随机流多抽一次，价格在基础价的 0.95 到 1.05 倍之间（测试分支不抽，就是基础价）。
    private static JsonObject MerchantPotion(Arrangement a)
    {
        Player me = a.Start(Seeds[0]).Me;
        MerchantInventory inventory = a.EnterShop().GetLocalInventory();
        MethodInfo baseCost = AccessTools.Method(typeof(MerchantPotionEntry), "GetCost", [typeof(PotionRarity)]);
        JsonArray prices = [];
        foreach (MerchantPotionEntry potion in inventory.PotionEntries)
        {
            prices.Add(new JsonObject { ["base"] = (int)baseCost.Invoke(null, [potion.Model!.Rarity])!, ["cost"] = potion.Cost });
        }
        MerchantPotionEntry entry = inventory.PotionEntries[0];
        int before = me.PlayerRng.Shops.ToSerializable().counter;
        entry.CalcCost();
        return new JsonObject
        {
            ["prices"] = prices,
            ["shops_draws_for_one_price"] = me.PlayerRng.Shops.ToSerializable().counter - before,
        };
    }

    // 离开商店：没买的商品写进这个地图点的历史（测试分支直接返回，历史里没有）。
    private static JsonObject MerchantExit(Arrangement a)
    {
        RunState run = a.Start(Seeds[0]).Run;
        Player me = run.Players[0];
        MerchantInventory inventory = a.EnterShop().GetLocalInventory();
        int cards = inventory.CharacterCardEntries.Concat(inventory.ColorlessCardEntries).Count(static entry => entry.IsStocked);
        int relics = inventory.RelicEntries.Count(static entry => entry.IsStocked);
        int potions = inventory.PotionEntries.Count(static entry => entry.IsStocked);
        a.Loop.Run(RunManager.Instance.EnterRoomDebug(RoomType.Map), "离开商店");
        PlayerMapPointHistoryEntry shop = run.MapPointHistory.SelectMany(static act => act).Last(static entry => entry.MapPointType == MapPointType.Shop).GetEntry(me.NetId);
        return new JsonObject
        {
            ["stocked_cards"] = cards,
            ["stocked_relics"] = relics,
            ["stocked_potions"] = potions,
            ["history_card_choices"] = shop.CardChoices.Count,
            ["history_relic_choices"] = shop.RelicChoices.Count,
            ["history_potion_choices"] = shop.PotionChoices.Count,
        };
    }

    // Cauldron：药水奖励由奖励随机流现抽（测试分支是写死的几瓶，不抽）。
    private static JsonObject CauldronRewards(Arrangement a)
    {
        Player me = a.Start(Seeds[0]).Me;
        int before = me.PlayerRng.Rewards.ToSerializable().counter;
        a.Loop.Run(RelicCmd.Obtain(ModelDb.Relic<Cauldron>().ToMutable(), me), "取得 Cauldron");
        RewardsSet set = a.Player.RewardsShown.Single();
        PotionModel[] testPotions = (PotionModel[])AccessTools.Field(typeof(Cauldron), "_testPotions").GetValue(null)!;
        return new JsonObject
        {
            ["offered"] = Ids(set.Rewards.OfType<PotionReward>().Select(static reward => reward.Potion!)),
            ["test_potions"] = Ids(testPotions.Take(set.Rewards.Count)),
            ["rewards_draws"] = me.PlayerRng.Rewards.ToSerializable().counter - before,
        };
    }

    // CallingBell：普通、罕见、稀有各一件，从遗物池抽（测试分支是写死的三件）。
    private static JsonObject CallingBellRewards(Arrangement a)
    {
        Player me = a.Start(Seeds[0]).Me;
        a.Loop.Run(RelicCmd.Obtain(ModelDb.Relic<CallingBell>().ToMutable(), me), "取得 CallingBell");
        List<RelicModel> relics = a.Player.RewardsShown.Single().Rewards.OfType<RelicReward>().Select(static reward => reward.Relic!).ToList();
        return new JsonObject
        {
            ["offered"] = Ids(relics),
            ["rarities"] = new JsonArray(relics.Select(static relic => (JsonNode)relic.Rarity.ToString()).ToArray()),
        };
    }

    // 定幕：档案里没发现过 Underdocks 时，每个种子的第一幕都是它（测试分支照样抽）。
    private static JsonObject ActList(Arrangement a)
    {
        string arranged = a.EditProgress(p => RemoveString(p["discovered_acts"]!.AsArray(), "ACT.UNDERDOCKS"));
        return new JsonObject
        {
            ["fixed_profile"] = new JsonArray(Seeds.Select(seed => (JsonNode)a.StartAndFinish(seed, null, run => run.Acts[0].Id.ToString())).ToArray()),
            ["without_underdocks_discovered"] = new JsonArray(Seeds.Select(seed => (JsonNode)a.StartAndFinish(seed, arranged, run => run.Acts[0].Id.ToString())).ToArray()),
        };
    }

    // 发现顺序：第一幕的两种 Boss 里排在最后的那个没见过时，Boss 就定成它（测试分支不改）。
    private static JsonObject DiscoveryOrder(Arrangement a)
    {
        string[] unseen = ["ENCOUNTER.THE_KIN_BOSS", "ENCOUNTER.LAGAVULIN_MATRIARCH_BOSS"];
        string arranged = a.EditProgress(p =>
        {
            JsonArray stats = p["encounter_stats"]!.AsArray();
            foreach (JsonNode? entry in stats.Where(entry => unseen.Contains(entry!["encounter_id"]!.GetValue<string>())).ToList())
            {
                stats.Remove(entry);
            }
        });
        static string ActAndBoss(RunState run) => $"{run.Acts[0].Id} {run.Acts[0].BossEncounter.Id}";
        return new JsonObject
        {
            ["fixed_profile"] = new JsonArray(Seeds.Select(seed => (JsonNode)a.StartAndFinish(seed, null, ActAndBoss)).ToArray()),
            ["last_bosses_unseen"] = new JsonArray(Seeds.Select(seed => (JsonNode)a.StartAndFinish(seed, arranged, ActAndBoss)).ToArray()),
        };
    }

    // 新档第一局：一局都没打过时，未指定的地图点定为事件（测试分支不定）。
    private static JsonObject TutorialRoom(Arrangement a)
    {
        string arranged = a.EditProgress(p =>
        {
            foreach (JsonNode? character in p["character_stats"]!.AsArray())
            {
                character!["total_wins"] = 0;
                character["total_losses"] = 0;
            }
        });
        MethodInfo roll = AccessTools.Method(typeof(RunManager), "RollRoomTypeFor", [typeof(MapPointType), typeof(IEnumerable<RoomType>)]);
        string Roll(RunState run) => roll.Invoke(RunManager.Instance, [MapPointType.Unassigned, Array.Empty<RoomType>()])!.ToString()!;
        return new JsonObject
        {
            ["fixed_profile"] = a.StartAndFinish(Seeds[0], null, Roll),
            ["no_runs_yet"] = a.StartAndFinish(Seeds[0], arranged, Roll),
            ["no_runs_yet_number_of_runs"] = a.StartAndFinish(Seeds[0], arranged, static _ => SaveManager.Instance.Progress.NumberOfRuns.ToString()),
        };
    }

    // ---------- 簿记 ----------

    // 离开 Neow 走到第一个地图点：Neow 那个地图点的历史里写上离开时的金币和生命（测试分支不写，都是 0）。
    private static JsonObject MapPointStats(Arrangement a)
    {
        (RunState run, Player me) = a.Start(Seeds[0]);
        PlayerMapPointHistoryEntry neow = run.MapPointHistory[0][0].GetEntry(me.NetId);
        JsonArray before = [neow.CurrentGold, neow.CurrentHp, neow.MaxHp];
        MapPoint first = MapTravel.GetTravelablePointsFrom(run, run.CurrentMapPoint!)
            .OrderBy(static point => point.coord.row).ThenBy(static point => point.coord.col).First();
        a.Loop.Run(RunManager.Instance.EnterMapCoord(first.coord), "走到第一个地图点");
        return new JsonObject
        {
            ["neow_entry_before"] = before,
            ["neow_entry_after"] = new JsonArray(neow.CurrentGold, neow.CurrentHp, neow.MaxHp),
            ["player"] = new JsonArray(me.Gold, me.Creature.CurrentHp, me.Creature.MaxHp),
        };
    }

    // 收尾：上一局漏下的自动选牌器被清掉（测试分支留着）。
    private static JsonObject SelectorReset(Arrangement a)
    {
        a.Start(Seeds[0]);
        // 不撤：像一局在自动出牌半途结束时那样漏下。
        _ = CardSelectCmd.PushSelector(new FirstCards());
        bool before = CardSelectCmd.Selector != null;
        RunManager.Instance.CleanUp();
        a.Loop.Drain();
        return new JsonObject { ["selector_before_cleanup"] = before, ["selector_after_cleanup"] = CardSelectCmd.Selector != null };
    }

    // ---------- 只给测试用的钩子 ----------

    // 休息点：设了测试用的生成钩子也不看它（测试分支用钩子给的空列表）。
    private static JsonObject RestSite(Arrangement a)
    {
        Player me = a.Start(Seeds[0]).Me;
        RestSiteOption.generateForTests = static _ => [];
        try
        {
            return new JsonObject
            {
                ["options"] = new JsonArray(RestSiteOption.Generate(me).Select(static option => (JsonNode)option.GetType().Name).ToArray()),
            };
        }
        finally
        {
            RestSiteOption.generateForTests = null;
        }
    }

    // 费用覆盖：设置就抛出（测试分支允许设置）。
    private static JsonObject EnergyOverride(Arrangement a)
    {
        return new JsonObject
        {
            ["Slither"] = Outcome(() => ((Slither)ModelDb.Enchantment<Slither>().ToMutable()).TestEnergyCostOverride = 0),
            ["SneckoOil"] = Outcome(() => ((SneckoOil)ModelDb.Potion<SneckoOil>().ToMutable()).TestEnergyCostOverride = 0),
            ["ConfusedPower"] = Outcome(() => ((ConfusedPower)ModelDb.Power<ConfusedPower>().ToMutable()).TestEnergyCostOverride = 0),
            ["SneckoEye"] = Outcome(() => ((SneckoEye)ModelDb.Relic<SneckoEye>().ToMutable()).SetTestEnergyCostOverride(0)),
            ["FakeSneckoEye"] = Outcome(() => ((FakeSneckoEye)ModelDb.Relic<FakeSneckoEye>().ToMutable()).SetTestEnergyCostOverride(0)),
        };
    }

    // 测试角色 Deprived：在它自己的卡池里找（测试分支换成 Ironclad 的打击、防御）。
    // 它的卡池里没有基础打击和防御，LargeCapsule 找不到就抛出；ScrollBoxes 取到的是它自己的卡池。
    private static JsonObject DeprivedCards(Arrangement a)
    {
        CharacterModel deprived = ModelDb.Character<Deprived>();
        string Call(Type type, string name) => Outcome(() => AccessTools.Method(type, name, [typeof(CharacterModel)]).Invoke(null, [deprived]) switch
        {
            CardModel card => card.Id.ToString(),
            CardPoolModel pool => pool.Id.ToString(),
            var other => other?.ToString() ?? "null",
        });
        return new JsonObject
        {
            ["strike"] = Call(typeof(LargeCapsule), "GetStrikeForCharacter"),
            ["defend"] = Call(typeof(LargeCapsule), "GetDefendForCharacter"),
            ["scroll_boxes_pool"] = Call(typeof(ScrollBoxes), "GetCardPool"),
            ["ironclad_pool"] = ModelDb.Character<Ironclad>().CardPool.Id.ToString(),
        };
    }

    // 随机数注入钩子：游戏在这几处无条件地问钩子，不读测试开关；钩子只有测试代码会设，宿主不设。
    // 进商店（抽遗物稀有度、取遗物）、进战斗（初始洗牌）、打出 InfernalBlade（战斗里生成卡）时看每次问的结果：都没有答案，游戏走的是自己的随机。
    private static JsonObject RngInjector(Arrangement a)
    {
        string[] hooks = ["ConsumeRelicOverride", "GetRelicRarityOverride", "ConsumeInitialShuffleOverride", "ConsumeCombatCardGenerationOverride"];
        foreach (string hook in hooks)
        {
            Probes.Patch(AccessTools.Method(typeof(TestRngInjector), hook), postfix: new HarmonyMethod(typeof(RealBranchChecks), nameof(RecordHookAnswer)));
        }
        Player me = a.Start(Seeds[0]).Me;
        a.EnterShop();
        a.Loop.Run(RunManager.Instance.EnterRoomDebug(RoomType.Monster), "进战斗");
        CardModel blade = ((MegaCrit.Sts2.Core.Combat.CombatState)me.Creature.CombatState!).CreateCard<MegaCrit.Sts2.Core.Models.Cards.InfernalBlade>(me);
        a.Loop.Run(CardCmd.AutoPlay(new ThrowingPlayerChoiceContext(), blade, null), "自动打出 InfernalBlade");
        JsonObject facts = [];
        foreach (string hook in hooks)
        {
            (int asked, int answered) = HookAnswers.GetValueOrDefault(hook);
            facts[hook] = new JsonObject { ["asked"] = asked, ["answered"] = answered };
        }
        return facts;
    }

    // ---------- 出错时怎么停 ----------

    // 动作停在等玩家选择时就结束：记一条错误日志后继续，不抛出（测试分支抛出）。
    private static JsonObject BrokenGameAction(Arrangement a)
    {
        int errors = Interventions.GameErrors;
        PausesThenFinishes action = new();
        action.OnEnqueued(static _ => { }, 0);
        string thrown = Outcome(() => a.Loop.Run(action.Execute(), "执行动作"));
        return new JsonObject
        {
            ["thrown"] = thrown,
            ["errors_logged"] = Interventions.GameErrors - errors,
            ["first_error"] = Interventions.FirstGameError,
        };
    }

    // ---------- 工具 ----------

    /// <summary>只在 check-branch 里装的探针：记下游戏调了什么，不改它的行为。</summary>
    private static readonly Harmony Probes = new("neowmind.host.check-branch");

    private static readonly List<float> Waits = [];

    private static readonly Dictionary<string, (int Asked, int Answered)> HookAnswers = new(StringComparer.Ordinal);

    private static void RecordWait(float seconds) => Waits.Add(seconds);

    private static void Recompile()
    {
    }

    private static void RecordHookAnswer(MethodBase __originalMethod, object? __result)
    {
        (int asked, int answered) = HookAnswers.GetValueOrDefault(__originalMethod.Name);
        HookAnswers[__originalMethod.Name] = (asked + 1, answered + (__result == null ? 0 : 1));
    }

    private static int Stocked(MerchantInventory inventory)
    {
        return inventory.CharacterCardEntries.Concat(inventory.ColorlessCardEntries).Count(static entry => entry.IsStocked)
            + inventory.RelicEntries.Count(static entry => entry.IsStocked)
            + inventory.PotionEntries.Count(static entry => entry.IsStocked);
    }

    private static JsonArray Ids(IEnumerable<AbstractModel> models)
    {
        return new JsonArray(models.Select(static model => (JsonNode)model.Id.ToString()).ToArray());
    }

    private static void RemoveString(JsonArray array, string value)
    {
        JsonNode? node = array.FirstOrDefault(item => item!.GetValue<string>() == value)
            ?? throw new HostFailure(ExitCode.Unexpected, $"固定档案里没有 {value}，布置不了。");
        array.Remove(node);
    }

    private static string Outcome(Action action) => Outcome(() =>
    {
        action();
        return "ok";
    });

    private static string Outcome(Func<string> action)
    {
        try
        {
            return action();
        }
        catch (Exception e)
        {
            Exception inner = e is TargetInvocationException { InnerException: { } wrapped } ? wrapped : e;
            return $"threw {inner.GetType().Name}";
        }
    }

    /// <summary>布置局面：载入档案（固定的或改过的）开一局，取得遗物、进房间，收尾。</summary>
    private sealed class Arrangement(GameRuntime runtime)
    {
        public MainLoop Loop { get; } = runtime.Loop;

        public ScriptedPlayer Player { get; } = new(runtime.Loop);

        /// <summary>固定档案的 <c>progress.save</c> 改几项。</summary>
        public string EditProgress(Action<JsonObject> edit)
        {
            JsonObject progress = JsonNode.Parse(runtime.Profile.Files[FixedProfile.ProgressPath])!.AsObject();
            edit(progress);
            return progress.ToJsonString();
        }

        public (RunState Run, Player Me) Start(string seed, string? progress = null)
        {
            if (progress == null)
            {
                runtime.ReloadProfile();
            }
            else
            {
                runtime.ReloadProfileWithProgress(progress);
            }
            return RunStarter.Start(Loop, seed, ascension: 0, ModelDb.Character<Ironclad>());
        }

        public string StartAndFinish(string seed, string? progress, Func<RunState, string> read)
        {
            string value = read(Start(seed, progress).Run);
            RunManager.Instance.CleanUp();
            Loop.Drain();
            return value;
        }

        /// <summary>经游戏自己的调试入口进一个商店房间（只给测试和开发命令用的那个入口）。</summary>
        public MerchantRoom EnterShop()
        {
            Task<AbstractRoom> entering = RunManager.Instance.EnterRoomDebug(RoomType.Shop);
            Loop.Run(entering, "进商店");
            return (MerchantRoom)entering.Result;
        }
    }

    /// <summary>照写好的办法回答界面：整包选第几包；奖励全领或者直接离开。</summary>
    private sealed class ScriptedPlayer(MainLoop loop) : IPlayerAtScreens
    {
        public int BundleChoice { get; set; }

        public bool TakeRewards { get; set; }

        public List<IReadOnlyList<IReadOnlyList<CardModel>>> BundlesShown { get; } = [];

        public List<RewardsSet> RewardsShown { get; } = [];

        void IPlayerAtScreens.RewardsShown(RewardsSet set, bool isTerminal)
        {
            RewardsShown.Add(set);
            _ = Answer(set);
        }

        Task<int> IPlayerAtScreens.ChooseBundle(IReadOnlyList<IReadOnlyList<CardModel>> bundles)
        {
            BundlesShown.Add(bundles);
            return Task.FromResult(BundleChoice);
        }

        // 这些布置里走不到 Crystal Sphere。
        void IPlayerAtScreens.CrystalSphereShown(MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereMinigame game)
        {
            throw new HostFailure(ExitCode.Unexpected, "核对的布置里打开了 Crystal Sphere 小游戏。");
        }

        private async Task Answer(RewardsSet set)
        {
            await loop.WhenIdle();
            RewardsSetSynchronizer synchronizer = RunManager.Instance.RewardsSetSynchronizer;
            if (TakeRewards)
            {
                foreach (Reward reward in set.Rewards.ToList())
                {
                    await synchronizer.SelectLocalReward(reward);
                }
            }
            if (!synchronizer.IsRewardsSetCompleted(set))
            {
                synchronizer.SkipLocalRewardsSet();
            }
        }
    }

    /// <summary>选牌时总选最前面的几张（够最少张数，至少一张）。</summary>
    private sealed class FirstCards : ICardSelector
    {
        public Task<IEnumerable<CardModel>> GetSelectedCards(IEnumerable<CardModel> options, int minSelect, int maxSelect)
        {
            return Task.FromResult(options.Take(Math.Max(minSelect, 1)));
        }

        public CardRewardSelection GetSelectedCardReward(IReadOnlyList<CardCreationResult> options, IReadOnlyList<CardRewardAlternative> alternatives)
        {
            return new CardRewardSelection { card = options[0].Card };
        }
    }

    /// <summary>执行时先进入"等玩家选择"，然后不等恢复就结束：动作结束时状态不对。</summary>
    private sealed class PausesThenFinishes : GameAction
    {
        public override ulong OwnerId => 0;

        public override GameActionType ActionType => GameActionType.NonCombat;

        protected override Task ExecuteAction()
        {
            PauseForPlayerChoice();
            return Task.CompletedTask;
        }

        public override INetAction ToNetAction() => throw new NotSupportedException();
    }
}
