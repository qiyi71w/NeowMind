using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Rngs;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using NeowMind.Host.Game;
using NeowMind.Host.Observation;
using NeowMind.Protocol;

namespace NeowMind.Host.Session;

/// <summary>
/// 置换检查（<c>neowmind-host check-permutation</c>）：打一批整局，在每个决策点打乱抽牌堆的顺序、改写全部随机流的状态，
/// 再编一次观测，帧必须与原来的逐字节相同。查的是观测有没有读到抽牌顺序和随机流；"已经生成但还没显示"的内容它查不到，
/// 那一部分靠人工核对编码器读了哪些成员（设计文档"信息边界"一节）。
/// </summary>
/// <remarks>
/// 一批局由批种子确定：每个游戏种子、每个进阶各打两局，动作都在候选动作里均匀地随机选（随机数只由批种子、游戏种子、进阶和是哪一局决定）。
/// 一局照常打到死亡、通关或触顶；另一局把玩家布置成打不死、每场战斗的敌人生命压到 1，好走到后两幕和最后的 Boss。
/// 每局打完再在同一个进程里照它的对局记录不带检查地重走一遍，记录必须逐字节相同、每个房间结束时的状态摘要逐行相同：检查时改过的隐藏状态都原样放回了。
/// 全部通过才写通过记录，记录里带宿主构建所在的 commit、宿主程序集和主程序集的哈希。
/// </remarks>
internal static class PermutationCheck
{
    private const string SeedAlphabet = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ";
    private const int SeedLength = 12;

    public static int Run(string gameDir, int seedCount, int batchSeed, int[] ascensions, int stepLimit, string output, string? traceDir)
    {
        (string commit, bool dirty) = SourceCommit();
        GameRuntime runtime = GameRuntime.Start(gameDir, languageOverride: null);
        Vocabulary vocabulary = Vocabulary.Build(runtime.Pack);
        SelectionProbe.Install();
        CharacterModel character = ModelDb.Character<Ironclad>();
        HiddenStatePerturbation perturbation = new();
        RunSession session = new(runtime, vocabulary, CardLevels.Build(), Wire.DefaultEntityLimit, Wire.DefaultCandidateLimit);
        JsonArray runs = [];
        if (traceDir != null)
        {
            Directory.CreateDirectory(traceDir);
        }
        foreach (string seed in Seeds(seedCount, batchSeed))
        {
            foreach (int ascension in ascensions)
            {
                foreach (bool arranged in (ReadOnlySpan<bool>)[false, true])
                {
                    RunHeader header = Commands.Header(vocabulary, Wire.DefaultEntityLimit, Wire.DefaultCandidateLimit, seed, ascension, character, stepLimit);
                    Action<RunSession>? arrange = arranged ? ScenarioChecks.Mighty : null;
                    int before = perturbation.DecisionPoints;
                    if (arranged)
                    {
                        CombatManager.Instance.CombatSetUp += ScenarioChecks.WeakenEnemies;
                    }
                    try
                    {
                        session.Permutation = perturbation;
                        RandomPolicy policy = new(StableSeed($"{batchSeed}:{seed}:{ascension}:{arranged}"));
                        RunResult result;
                        RoomStates states = new(expected: null);
                        using (StreamWriter? trace = traceDir == null
                            ? null
                            : new StreamWriter(Path.Combine(traceDir, $"{seed}-a{ascension}-{(arranged ? "arranged" : "plain")}.trace")) { AutoFlush = true, NewLine = "\n" })
                        {
                            session.Trace = trace;
                            result = session.Play(header, character, runId: 0, policy, expectedRecord: null, lockstep: false, roomStates: states, arrange: arrange);
                        }
                        session.Trace = null;
                        session.Permutation = null;
                        RecordedRun recorded = RecordedRun.Parse(result.Record);
                        RoomStates replayed = new(RoomStates.Parse(states.ToBytes()));
                        session.Play(header, character, runId: 0, new RecordDecisionSource(recorded), recorded.Lines, lockstep: false, roomStates: replayed, arrange: arrange);
                        replayed.ToBytes();
                        runs.Add(new JsonObject
                        {
                            ["seed"] = seed,
                            ["ascension"] = ascension,
                            ["arranged"] = arranged,
                            ["end_reason"] = RunRecord.EndReasonName(result.Outcome.EndReason),
                            ["act_index"] = result.Outcome.ActIndex,
                            ["total_floor"] = result.Outcome.TotalFloor,
                            ["steps"] = result.Outcome.Steps,
                            ["decision_points"] = perturbation.DecisionPoints - before,
                            ["rooms"] = states.Rooms,
                            ["record_sha256"] = Convert.ToHexStringLower(SHA256.HashData(result.Record)),
                        });
                        Console.Error.WriteLine(
                            $"permutation seed={seed} ascension={ascension} arranged={arranged} end={RunRecord.EndReasonName(result.Outcome.EndReason)} act={result.Outcome.ActIndex} floor={result.Outcome.TotalFloor} decision_points={perturbation.DecisionPoints - before}");
                    }
                    finally
                    {
                        session.Permutation = null;
                        CombatManager.Instance.CombatSetUp -= ScenarioChecks.WeakenEnemies;
                    }
                }
            }
        }

        // 一次都没打乱过抽牌堆的一批（例如步数上限小到走不进战斗）没查到抽牌顺序，不出通过记录。
        if (perturbation.DrawPilesShuffled == 0)
        {
            throw new HostFailure(
                ExitCode.PermutationMismatch,
                $"这一批 {perturbation.DecisionPoints} 个决策点里没有一次真的打乱了抽牌堆：没查到观测读不读抽牌顺序，不写通过记录。");
        }
        JsonObject byOccasion = [];
        foreach ((Occasion occasion, int count) in perturbation.ByOccasion.OrderBy(static pair => pair.Key))
        {
            byOccasion[SnakeCase(occasion.ToString())] = count;
        }
        JsonObject pass = new()
        {
            ["check"] = "permutation",
            ["passed"] = true,
            ["checked_at"] = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            ["source_commit"] = commit,
            ["source_dirty"] = dirty,
            ["host_assembly_sha256"] = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(typeof(PermutationCheck).Assembly.Location))),
            ["main_assembly_sha256"] = GameIdentity.MainAssemblySha256,
            ["game_version"] = GameIdentity.Version,
            ["format_version"] = Wire.FormatVersion,
            ["vocabulary_sha256"] = Convert.ToHexStringLower(vocabulary.Sha256),
            ["profile_name"] = FixedProfile.Name,
            ["profile_progress_sha256"] = FixedProfile.ProgressSha256,
            ["seed_count"] = seedCount,
            ["batch_seed"] = batchSeed,
            ["ascensions"] = new JsonArray(ascensions.Select(static a => (JsonNode)a).ToArray()),
            ["step_limit"] = stepLimit,
            ["decision_points"] = perturbation.DecisionPoints,
            ["decision_points_by_occasion"] = byOccasion,
            ["draw_piles_shuffled"] = perturbation.DrawPilesShuffled,
            ["rng_streams_rewritten"] = perturbation.RngStreamsRewritten,
            ["runs"] = runs,
        };
        string? directory = Path.GetDirectoryName(Path.GetFullPath(output));
        if (directory != null)
        {
            Directory.CreateDirectory(directory);
        }
        File.WriteAllText(output, pass.ToJsonString(new JsonSerializerOptions { WriteIndented = true }) + "\n");
        Console.WriteLine($"permutation_passed runs={runs.Count} decision_points={perturbation.DecisionPoints} commit={commit}{(dirty ? "+dirty" : "")}");
        return 0;
    }

    /// <summary>由一串文字定下的随机数种子，每个进程都一样（<see cref="HashCode" /> 每个进程不同，不能用）。</summary>
    internal static int StableSeed(string text)
    {
        uint hash = 2166136261;
        foreach (char c in text)
        {
            hash = (hash ^ c) * 16777619;
        }
        return (int)hash;
    }

    /// <summary>场合的枚举名写成机器文件里的键：<c>CardSelection</c> 写成 <c>card_selection</c>。</summary>
    private static string SnakeCase(string name)
    {
        StringBuilder text = new(name.Length + 4);
        for (int i = 0; i < name.Length; i++)
        {
            if (char.IsUpper(name[i]) && i > 0)
            {
                text.Append('_');
            }
            text.Append(char.ToLowerInvariant(name[i]));
        }
        return text.ToString();
    }

    /// <summary>帧里第 <paramref name="index" /> 个整数是哪个字段，报不一致时用。</summary>
    public static string DescribeFrameInt(int index, int entityLimit)
    {
        int facts = Wire.FactSlotCount * Wire.FactFieldCount;
        int entities = entityLimit * Wire.EntityFieldCount;
        if (index < Wire.GlobalFieldCount)
        {
            return $"全局字段 {index}";
        }
        index -= Wire.GlobalFieldCount;
        if (index < facts)
        {
            return $"公开奖励事实 {index / Wire.FactFieldCount} 的第 {index % Wire.FactFieldCount} 个整数";
        }
        index -= facts;
        if (index < entities)
        {
            return $"实体记录 {index / Wire.EntityFieldCount} 的字段 {index % Wire.EntityFieldCount}";
        }
        index -= entities;
        return $"候选动作 {index / Wire.CandidateFieldCount} 的字段 {index % Wire.CandidateFieldCount}";
    }

    // 和随机策略客户端一样的种子字符表；批种子定下整批种子。
    private static IEnumerable<string> Seeds(int count, int batchSeed)
    {
        Random random = new(batchSeed);
        for (int i = 0; i < count; i++)
        {
            yield return string.Create(SeedLength, random, static (span, r) =>
            {
                for (int c = 0; c < span.Length; c++)
                {
                    span[c] = SeedAlphabet[r.Next(SeedAlphabet.Length)];
                }
            });
        }
    }

    // 构建这个宿主的那份源码：构建时写在程序集旁边的 build-source.txt（见 NeowMind.Host.csproj）里的 commit，以及那时工作区有没有改动。
    // 不在运行时问 git：构建之后切换了检出，通过记录也要归到构建所用的那份源码上。
    private static (string Commit, bool Dirty) SourceCommit()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "build-source.txt");
        string[] lines = File.Exists(path) ? File.ReadAllLines(path) : [];
        string? commit = lines.FirstOrDefault(static line => line.StartsWith("commit ", StringComparison.Ordinal))?["commit ".Length..];
        string? dirty = lines.FirstOrDefault(static line => line.StartsWith("dirty ", StringComparison.Ordinal))?["dirty ".Length..];
        if (commit is null or "unknown" || dirty is not ("true" or "false"))
        {
            throw new HostFailure(ExitCode.Usage, $"{path} 里没有构建时的 commit：宿主要在一份 git 检出里构建，通过记录才绑得上源码。");
        }
        return (commit, dirty == "true");
    }

    /// <summary>在帧里留下的候选动作里均匀地随机选一个。随机数只由构造时给的种子决定，与游戏的随机流无关。</summary>
    private sealed class RandomPolicy(int seed) : IDecisionSource
    {
        private readonly Random _random = new(seed);

        public int Choose(int step, ReadOnlySpan<byte> frame, IReadOnlyList<int> keptCandidates, DecisionPoint point)
        {
            return keptCandidates[_random.Next(keptCandidates.Count)];
        }
    }
}

/// <summary>
/// 置换检查在一个决策点上改动的隐藏状态：抽牌堆的顺序（洗乱），全部随机流的状态（换成别的状态和计数）。
/// <see cref="Perturb" /> 返回的对象释放时一律原样放回。随机流包括整局的各条随机流、每个玩家自己的各条（几率和宝箱遗物用的是其中几条）、
/// 当前遭遇和每个怪物的、当前事件的（Crystal Sphere 小游戏用的就是它）、当前幕地图生成用的、两个联机投票用的，以及游戏不求确定的那一条。
/// </summary>
internal sealed class HiddenStatePerturbation
{
    private static readonly AccessTools.FieldRef<RunRngSet, Dictionary<RunRngType, Rng>> RunRngs =
        AccessTools.FieldRefAccess<RunRngSet, Dictionary<RunRngType, Rng>>("_rngs");

    private static readonly AccessTools.FieldRef<PlayerRngSet, Dictionary<PlayerRngType, Rng>> PlayerRngs =
        AccessTools.FieldRefAccess<PlayerRngSet, Dictionary<PlayerRngType, Rng>>("_rngs");

    private static readonly AccessTools.FieldRef<EncounterModel, Rng?> EncounterRng = AccessTools.FieldRefAccess<EncounterModel, Rng?>("_rng");

    private static readonly AccessTools.FieldRef<MonsterModel, Rng?> MonsterRng = AccessTools.FieldRefAccess<MonsterModel, Rng?>("_rng");

    private static readonly AccessTools.FieldRef<EventSynchronizer, Rng> EventVoteRng =
        AccessTools.FieldRefAccess<EventSynchronizer, Rng>("_multiplayerOptionSelectionRng");

    private static readonly AccessTools.FieldRef<MapSelectionSynchronizer, Rng> MapVoteRng =
        AccessTools.FieldRefAccess<MapSelectionSynchronizer, Rng>("_multiplayerMapPointSelection");

    private static readonly AccessTools.FieldRef<CardPile, List<CardModel>> PileCards = AccessTools.FieldRefAccess<CardPile, List<CardModel>>("_cards");

    private static readonly AccessTools.FieldRef<StandardActMap, Rng> StandardMapRng = AccessTools.FieldRefAccess<StandardActMap, Rng>("_rng");

    private static readonly AccessTools.FieldRef<SpoilsActMap, Rng> SpoilsMapRng = AccessTools.FieldRefAccess<SpoilsActMap, Rng>("_rng");

    private readonly List<(Rng Rng, SerializableRng State)> _saved = [];
    private readonly HashSet<Rng> _seen = new(ReferenceEqualityComparer.Instance);
    private readonly List<CardModel> _drawOrder = [];
    private List<CardModel>? _drawPile;

    /// <summary>检查过的决策点个数。</summary>
    public int DecisionPoints { get; private set; }

    public Dictionary<Occasion, int> ByOccasion { get; } = [];

    /// <summary>抽牌堆里至少有两张牌、顺序真的被打乱了的决策点个数。</summary>
    public int DrawPilesShuffled { get; private set; }

    /// <summary>改写过的随机流，各个决策点加起来。</summary>
    public long RngStreamsRewritten { get; private set; }

    public void Passed(Occasion occasion)
    {
        DecisionPoints++;
        ByOccasion[occasion] = ByOccasion.GetValueOrDefault(occasion) + 1;
    }

    public IDisposable Perturb(RunState run, Player me, int step)
    {
        Random random = new(PermutationCheck.StableSeed($"perturb:{step}"));
        _saved.Clear();
        _seen.Clear();
        foreach (Rng rng in RunRngs(run.Rng).Values)
        {
            Rewrite(rng, random);
        }
        foreach (Player player in run.Players)
        {
            foreach (Rng rng in PlayerRngs(player.PlayerRng).Values)
            {
                Rewrite(rng, random);
            }
        }
        if (run.CurrentRoom is CombatRoom { Encounter: { } encounter } && EncounterRng(encounter) is { } encounterRng)
        {
            Rewrite(encounterRng, random);
        }
        if (CombatManager.Instance.DebugOnlyGetState() is { } combat)
        {
            foreach (Creature creature in combat.Creatures)
            {
                if (creature.Monster is { } monster && MonsterRng(monster) is { } monsterRng)
                {
                    Rewrite(monsterRng, random);
                }
            }
        }
        RunManager manager = RunManager.Instance;
        if (manager.EventSynchronizer.GetLocalEvent() is { Rng: { } eventRng })
        {
            Rewrite(eventRng, random);
        }
        switch (run.Map)
        {
            case StandardActMap map:
                Rewrite(StandardMapRng(map), random);
                break;
            case SpoilsActMap map:
                Rewrite(SpoilsMapRng(map), random);
                break;
        }
        Rewrite(EventVoteRng(manager.EventSynchronizer), random);
        Rewrite(MapVoteRng(manager.MapSelectionSynchronizer), random);
        Rewrite(Rng.Chaotic, random);
        RngStreamsRewritten += _saved.Count;

        _drawPile = null;
        if (me.PlayerCombatState is { } fight && CombatManager.Instance.IsInProgress)
        {
            List<CardModel> cards = PileCards(fight.DrawPile);
            _drawOrder.Clear();
            _drawOrder.AddRange(cards);
            _drawPile = cards;
            random.Shuffle(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(cards));
            if (cards.Count >= 2 && !cards.SequenceEqual(_drawOrder))
            {
                DrawPilesShuffled++;
            }
        }
        return new Restore(this);
    }

    private void Rewrite(Rng rng, Random random)
    {
        if (!_seen.Add(rng))
        {
            return;
        }
        SerializableRng state = rng.ToSerializable();
        _saved.Add((rng, state));
        rng.LoadFromSerializable(new SerializableRng
        {
            counter = state.counter + 1 + random.Next(1000),
            state0 = (ulong)random.NextInt64() | 1,
            state1 = (ulong)random.NextInt64(),
            state2 = (ulong)random.NextInt64(),
            state3 = (ulong)random.NextInt64(),
        });
    }

    private void PutBack()
    {
        foreach ((Rng rng, SerializableRng state) in _saved)
        {
            rng.LoadFromSerializable(state);
        }
        if (_drawPile != null)
        {
            _drawPile.Clear();
            _drawPile.AddRange(_drawOrder);
        }
    }

    private sealed class Restore(HiddenStatePerturbation owner) : IDisposable
    {
        public void Dispose() => owner.PutBack();
    }
}
