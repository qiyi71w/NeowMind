using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.Powers;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.MonsterMoves.MonsterMoveStateMachine;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using NeowMind.Host.Engine;
using NeowMind.Protocol;

namespace NeowMind.Host.Observation;

/// <summary>
/// 词表：一张表、四个命名空间，启动时从本机游戏生成，不进仓库。
/// 命名空间内按名字的序数排序，编号连续；0 留给补齐，1 留给未知。
/// 生成只读程序集和英文的本地化表，所以与宿主读哪种语言无关。
/// </summary>
internal sealed class Vocabulary
{
    public const string ModelNamespace = "model";
    public const string EnumNamespace = "enum";
    public const string EventOptionNamespace = "event_option";
    public const string MonsterMoveNamespace = "monster_move";

    private static readonly string[] Namespaces = [ModelNamespace, EnumNamespace, EventOptionNamespace, MonsterMoveNamespace];

    // 不属于某一种怪物的招式登记在这个名字下面。
    private const string AnyMonster = "*";

    private readonly Dictionary<string, int>[] _ids;
    private readonly Dictionary<string, int> _qualifiedIds = new(StringComparer.Ordinal);
    private readonly Dictionary<(string Monster, string State), int> _moveIds = [];
    private readonly string[] _names;

    private Vocabulary(SortedSet<string>[] entries)
    {
        _ids = new Dictionary<string, int>[Namespaces.Length];
        NamespaceFirstIds = new int[Namespaces.Length];
        NamespaceCounts = new int[Namespaces.Length];
        List<string> names = ["<padding>", "<unknown>"];
        StringBuilder text = new();
        for (int space = 0; space < Namespaces.Length; space++)
        {
            _ids[space] = new Dictionary<string, int>(StringComparer.Ordinal);
            NamespaceFirstIds[space] = names.Count;
            NamespaceCounts[space] = entries[space].Count;
            foreach (string entry in entries[space])
            {
                _ids[space][entry] = names.Count;
                _qualifiedIds[$"{Namespaces[space]}:{entry}"] = names.Count;
                if (space == 3)
                {
                    int dot = entry.IndexOf('.');
                    _moveIds[(entry[..dot], entry[(dot + 1)..])] = names.Count;
                }
                names.Add($"{Namespaces[space]}:{entry}");
                text.Append(Namespaces[space]).Append(':').Append(entry).Append('\n');
            }
        }
        _names = names.ToArray();
        Bytes = Encoding.UTF8.GetBytes(text.ToString());
        Sha256 = SHA256.HashData(Bytes);
    }

    /// <summary>容量：实际条数加保留的 0 和 1。</summary>
    public int Size => _names.Length;

    public int[] NamespaceFirstIds { get; }

    public int[] NamespaceCounts { get; }

    /// <summary>握手里传的词表段：每行一条 "命名空间:名字"，第 i 行（从 0 起）的编号是 i + 2。</summary>
    public byte[] Bytes { get; }

    public byte[] Sha256 { get; }

    /// <summary>运行中查不到编号的次数。大于 0 说明启动时的枚举漏了东西。</summary>
    public int UnknownLookups { get; private set; }

    /// <summary>第一个查不到编号的名字。</summary>
    public string? FirstUnknown { get; private set; }

    public static Vocabulary Build(PackFile pack)
    {
        SortedSet<string>[] entries = Namespaces.Select(_ => new SortedSet<string>(StringComparer.Ordinal)).ToArray();

        foreach (AbstractModel model in ModelDb.All)
        {
            entries[0].Add(model.Id.ToString());
        }

        AddEnum<IntentType>(entries[1]);
        AddEnum<MapPointType>(entries[1]);
        AddEnum<RoomType>(entries[1]);
        AddEnum<CardType>(entries[1]);
        AddEnum<CardRarity>(entries[1]);
        AddEnum<TargetType>(entries[1]);
        AddEnum<CardKeyword>(entries[1]);
        AddEnum<CardTag>(entries[1]);
        AddEnum<PileType>(entries[1]);
        AddEnum<RelicRarity>(entries[1]);
        AddEnum<PotionRarity>(entries[1]);
        AddEnum<PotionUsage>(entries[1]);
        AddEnum<PowerType>(entries[1]);
        AddEnum<PowerStackType>(entries[1]);
        AddEnum<RewardType>(entries[1]);
        AddSubclasses<RestSiteOption>(entries[1]);
        AddSubclasses<MerchantEntry>(entries[1]);
        foreach (string key in TableKeys(pack, "card_reward_ui"))
        {
            // 选牌奖励的替代选项（跳过等）在表里是 OPTION_<编号>.name。
            if (key.StartsWith("OPTION_", StringComparison.Ordinal) && key.EndsWith(".name", StringComparison.Ordinal))
            {
                entries[1].Add("CardRewardAlternative." + key["OPTION_".Length..^".name".Length]);
            }
        }

        // 事件选项键：事件自己的表里每个 "….options.<名字>.title" 去掉 ".title"；只有描述没有标题的（DollRoom 拿玩偶的选项，
        // 标题是遗物名）取 "….options.<名字>.description" 去掉 ".description"，见 ObservationEncoder.OptionIdentity。
        // 先古之民给遗物的选项不在表里，从它们列出的全部可能选项里取。
        foreach (string table in (ReadOnlySpan<string>)["events", "ancients"])
        {
            foreach (string key in TableKeys(pack, table))
            {
                if (!key.Contains(".options.", StringComparison.Ordinal))
                {
                    continue;
                }
                if (key.EndsWith(".title", StringComparison.Ordinal))
                {
                    entries[2].Add(key[..^".title".Length]);
                }
                else if (key.EndsWith(".description", StringComparison.Ordinal))
                {
                    entries[2].Add(key[..^".description".Length]);
                }
            }
        }
        foreach (AncientEventModel ancient in ModelDb.All.OfType<AncientEventModel>())
        {
            foreach (string key in ancient.AllPossibleOptions.Select(option => option.TextKey))
            {
                entries[2].Add(key);
            }
        }

        // 怪物招式：每种怪物建一份可变副本，让它生成自己的招式状态机，取其中是招式的状态。
        foreach (MonsterModel monster in ModelDb.All.OfType<MonsterModel>())
        {
            MonsterModel instance = monster.ToMutable();
            instance.SetUpForCombat();
            foreach (MonsterState state in instance.MoveStateMachine!.States.Values)
            {
                if (state.IsMove)
                {
                    entries[3].Add(MoveName(monster.Id, state.Id));
                }
            }
        }

        // 有两招不在任何怪物自己的状态机里，哪种怪物都可能出：被打晕时的那一招，和一种能力让怪物复活的那一招。
        // 再有别的，运行时会查不到编号，宿主会停下并报出名字。
        entries[3].Add($"{AnyMonster}.{MonsterModel.stunnedMoveId}");
        entries[3].Add($"{AnyMonster}.REVIVE_MOVE");

        return new Vocabulary(entries);
    }

    public string Name(int id) => _names[id];

    public int Model(ModelId id) => Lookup(0, id.ToString());

    public int Model(AbstractModel? model) => model == null ? Wire.PaddingId : Model(model.Id);

    public int Enum<T>(T value)
        where T : struct, Enum
    {
        return EnumIds<T>.Get(this, value);
    }

    public int CardRewardAlternative(string optionId) => Lookup(1, "CardRewardAlternative." + optionId.ToUpperInvariant());

    /// <summary>休息点选项、商店条目这类按类名登记的种类：<c>基类名.类名</c>。</summary>
    public int Subclass<TBase>(TBase instance)
        where TBase : class
    {
        return Lookup(1, $"{typeof(TBase).Name}.{instance.GetType().Name}");
    }

    /// <summary>按类名登记的种类里 <typeparamref name="TBase" /> 下面的各个类名，按名字的序数排。</summary>
    public IEnumerable<string> SubclassNames<TBase>()
        where TBase : class
    {
        string prefix = typeof(TBase).Name + ".";
        return _ids[1].Keys.Where(name => name.StartsWith(prefix, StringComparison.Ordinal)).Select(name => name[prefix.Length..]).Order(StringComparer.Ordinal);
    }

    public int EventOption(string textKey) => Lookup(2, textKey);

    public int MonsterMove(ModelId monster, string stateId)
    {
        if (_moveIds.TryGetValue((monster.Entry, stateId), out int id) || _moveIds.TryGetValue((AnyMonster, stateId), out id))
        {
            return id;
        }
        return NoteUnknown($"{MonsterMoveNamespace}:{MoveName(monster, stateId)}");
    }

    /// <summary>按"命名空间:名字"找编号；找不到返回 null。</summary>
    public int? Find(string qualifiedName)
    {
        return _qualifiedIds.TryGetValue(qualifiedName, out int id) ? id : null;
    }

    private static string MoveName(ModelId monster, string stateId) => $"{monster.Entry}.{stateId}";

    private int Lookup(int space, string name)
    {
        if (_ids[space].TryGetValue(name, out int id))
        {
            return id;
        }
        return NoteUnknown($"{Namespaces[space]}:{name}");
    }

    private int NoteUnknown(string qualifiedName)
    {
        UnknownLookups++;
        FirstUnknown ??= qualifiedName;
        return Wire.UnknownId;
    }

    private static void AddEnum<T>(SortedSet<string> entries)
        where T : struct, Enum
    {
        foreach (string name in System.Enum.GetNames<T>())
        {
            entries.Add($"{typeof(T).Name}.{name}");
        }
    }

    private static void AddSubclasses<TBase>(SortedSet<string> entries)
    {
        foreach (Type type in typeof(TBase).Assembly.GetTypes())
        {
            if (!type.IsAbstract && type.IsSubclassOf(typeof(TBase)))
            {
                entries.Add($"{typeof(TBase).Name}.{type.Name}");
            }
        }
    }

    private static IEnumerable<string> TableKeys(PackFile pack, string table)
    {
        return JsonSerializer.Deserialize<Dictionary<string, string>>(pack.ReadText($"localization/eng/{table}.json"))!.Keys;
    }

    private static class EnumIds<T>
        where T : struct, Enum
    {
        private static Vocabulary? _owner;
        private static Dictionary<T, int> _map = [];

        public static int Get(Vocabulary vocabulary, T value)
        {
            if (!ReferenceEquals(_owner, vocabulary))
            {
                Dictionary<T, int> map = [];
                foreach (T member in System.Enum.GetValues<T>())
                {
                    map[member] = vocabulary.Lookup(1, $"{typeof(T).Name}.{member}");
                }
                _map = map;
                _owner = vocabulary;
            }
            if (_map.TryGetValue(value, out int id))
            {
                return id;
            }
            return vocabulary.NoteUnknown($"{EnumNamespace}:{typeof(T).Name}.{value}");
        }
    }
}
