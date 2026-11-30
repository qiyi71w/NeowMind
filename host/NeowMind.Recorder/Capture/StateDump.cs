using System.Collections;
using System.Collections.Concurrent;
using System.Globalization;
using System.Reflection;
using System.Text.Json;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Runs;

namespace NeowMind.Recorder.Capture;

/// <summary>
/// 把游戏对象按实例字段原样写成 JSON。
/// </summary>
/// <remarks>
/// <para>只读字段的值，不调用属性和方法；集合只展开 <c>System.Collections</c> 下的类型和数组，用它们自己的枚举器，
/// 所以写的过程不改动规则状态。委托和引擎对象不写。写引用时读几个只做查找的属性（编号、所在牌堆）。</para>
/// <para>根对象总是展开。根以下遇到世界里的实体（卡、生物、玩家、其他模型、牌堆、整局、整场战斗、动作队列、同步器）时
/// 不往里展开，只写一个能对上号的引用（见 <see cref="TryWriteReference" />）。同一条路径上再次遇到同一个对象时写成环引用。
/// 写可选项时可以让模型也展开（<c>expandModels</c>）：路径上还没有别的模型时，卡、遗物、药水这些模型整份写出。</para>
/// <para>字段按类型继承链从基类到子类、各层按声明顺序写；自动属性的后备字段写成属性名。
/// 对拍时记录方和宿主各自用这份代码采集，不从一边回填另一边。</para>
/// </remarks>
public sealed class StateDump
{
    private const int MaxDepth = 32;

    // 一次采集写的值的个数上限。超过说明引用的边界漏了一类实体，抛出而不是截断。
    private const int MaxNodes = 2_000_000;

    private static readonly ConcurrentDictionary<Type, FieldSlot[]> FieldCache = new();

    private readonly Utf8JsonWriter _writer;
    private readonly bool _expandModels;
    private readonly List<object> _path = new();
    private int _modelsOnPath;
    private int _nodes;

    private StateDump(Utf8JsonWriter writer, bool expandModels)
    {
        _writer = writer;
        _expandModels = expandModels;
    }

    /// <summary>把 <paramref name="root" /> 展开写成一个 JSON 值。</summary>
    /// <param name="expandModels">为 true 时，路径上还没有模型的模型整份展开，而不是只写引用。</param>
    public static void Write(Utf8JsonWriter writer, object? root, bool expandModels = false)
    {
        new StateDump(writer, expandModels).WriteValue(root, expand: true, depth: 0);
    }

    private void WriteValue(object? value, bool expand, int depth)
    {
        if (++_nodes > MaxNodes)
        {
            throw new InvalidOperationException($"一次采集超过 {MaxNodes} 个值，实体引用的边界可能漏了一类。");
        }
        if (TryWriteScalar(value))
        {
            return;
        }
        object obj = value!;
        Type type = obj.GetType();
        if (obj is Delegate || obj is MemberInfo || obj is GodotObject)
        {
            WriteMarker("$skip", type.Name);
            return;
        }
        bool expandModel = _expandModels && _modelsOnPath == 0 && obj is AbstractModel;
        if (!expand && !expandModel && TryWriteReference(_writer, obj))
        {
            return;
        }
        if (depth >= MaxDepth)
        {
            WriteMarker("$deep", type.Name);
            return;
        }
        if (!type.IsValueType)
        {
            for (int i = _path.Count - 1; i >= 0; i--)
            {
                if (ReferenceEquals(_path[i], obj))
                {
                    _writer.WriteStartObject();
                    _writer.WriteNumber("$cycle", _path.Count - i);
                    _writer.WriteEndObject();
                    return;
                }
            }
        }

        _path.Add(obj);
        bool isModel = obj is AbstractModel;
        if (isModel)
        {
            _modelsOnPath++;
        }
        try
        {
            if (IsCollection(type))
            {
                WriteCollection(obj, depth);
            }
            else if (IsOpaqueLibraryType(type))
            {
                WriteMarker("$skip", type.Name);
            }
            else
            {
                WriteFields(obj, type, depth);
            }
        }
        finally
        {
            _path.RemoveAt(_path.Count - 1);
            if (isModel)
            {
                _modelsOnPath--;
            }
        }
    }

    private bool TryWriteScalar(object? value)
    {
        switch (value)
        {
            case null:
                _writer.WriteNullValue();
                return true;
            case string s:
                _writer.WriteStringValue(s);
                return true;
            case bool b:
                _writer.WriteBooleanValue(b);
                return true;
            case Enum e:
                _writer.WriteStringValue(e.ToString());
                return true;
            case int i:
                _writer.WriteNumberValue(i);
                return true;
            case uint u:
                _writer.WriteNumberValue(u);
                return true;
            case long l:
                _writer.WriteNumberValue(l);
                return true;
            case ulong ul:
                _writer.WriteNumberValue(ul);
                return true;
            case short sh:
                _writer.WriteNumberValue(sh);
                return true;
            case ushort us:
                _writer.WriteNumberValue(us);
                return true;
            case byte by:
                _writer.WriteNumberValue(by);
                return true;
            case sbyte sb:
                _writer.WriteNumberValue(sb);
                return true;
            case char c:
                _writer.WriteStringValue(c.ToString());
                return true;
            case decimal m:
                _writer.WriteNumberValue(m);
                return true;
            case float f:
                WriteFloating(f, float.IsFinite(f));
                return true;
            case double d:
                WriteFloating(d, double.IsFinite(d));
                return true;
            case ModelId id:
                _writer.WriteStringValue(id.ToString());
                return true;
            case DateTime or DateTimeOffset or TimeSpan or Guid:
                _writer.WriteStringValue(((IFormattable)value).ToString(null, CultureInfo.InvariantCulture));
                return true;
            default:
                return false;
        }
    }

    private void WriteFloating(double value, bool finite)
    {
        // JSON 没有 NaN 和无穷，这两种写成字符串。
        if (finite)
        {
            _writer.WriteNumberValue(value);
        }
        else
        {
            _writer.WriteStringValue(value.ToString(CultureInfo.InvariantCulture));
        }
    }

    private void WriteCollection(object obj, int depth)
    {
        _writer.WriteStartArray();
        if (obj is IDictionary dictionary)
        {
            // 字典写成 [键, 值] 的数组：键可以是任何类型，顺序照字典自己的枚举顺序。
            IDictionaryEnumerator entries = dictionary.GetEnumerator();
            while (entries.MoveNext())
            {
                _writer.WriteStartArray();
                WriteValue(entries.Key, expand: false, depth + 1);
                WriteValue(entries.Value, expand: false, depth + 1);
                _writer.WriteEndArray();
            }
        }
        else
        {
            foreach (object? item in (IEnumerable)obj)
            {
                WriteValue(item, expand: false, depth + 1);
            }
        }
        _writer.WriteEndArray();
    }

    private void WriteFields(object obj, Type type, int depth)
    {
        _writer.WriteStartObject();
        _writer.WriteString("$type", type.Name);
        foreach (FieldSlot slot in FieldCache.GetOrAdd(type, BuildSlots))
        {
            _writer.WritePropertyName(slot.Name);
            WriteValue(slot.Field.GetValue(obj), expand: false, depth + 1);
        }
        _writer.WriteEndObject();
    }

    private void WriteMarker(string marker, string text)
    {
        _writer.WriteStartObject();
        _writer.WriteString(marker, text);
        _writer.WriteEndObject();
    }

    /// <summary>
    /// 世界里的实体写成引用：卡带上它在本场战斗里的编号和所在牌堆的位置，生物带上战斗编号，玩家带上玩家编号，
    /// 其余模型只写模型编号；整局、整场战斗、同步器这类对象只写类型名。不是实体时返回 false。
    /// </summary>
    public static bool TryWriteReference(Utf8JsonWriter writer, object value)
    {
        switch (value)
        {
            case CardModel card:
                writer.WriteStartObject();
                writer.WriteString("$card", card.Id.ToString());
                writer.WritePropertyName("combat_card_id");
                if (card.IsMutable && CombatManager.Instance.IsInProgress && NetCombatCardDb.Instance.TryGetCardId(card, out uint cardId))
                {
                    writer.WriteNumberValue(cardId);
                }
                else
                {
                    writer.WriteNullValue();
                }
                CardPile? cardPile = card.Pile;
                if (cardPile != null)
                {
                    writer.WriteString("pile", cardPile.Type.ToString());
                    writer.WriteNumber("index", IndexOf(cardPile.Cards, card));
                }
                writer.WriteEndObject();
                return true;
            case Creature creature:
                writer.WriteStartObject();
                writer.WritePropertyName("$creature");
                if (creature.CombatId is uint combatId)
                {
                    writer.WriteNumberValue(combatId);
                }
                else
                {
                    writer.WriteNullValue();
                }
                writer.WriteString("model", (creature.Monster?.Id ?? creature.Player?.Character.Id)?.ToString());
                writer.WriteEndObject();
                return true;
            case Player player:
                writer.WriteStartObject();
                writer.WriteNumber("$player", player.NetId);
                writer.WriteEndObject();
                return true;
            case AbstractModel model:
                writer.WriteStartObject();
                writer.WriteString("$model", model.Id.ToString());
                writer.WriteEndObject();
                return true;
            case CardPile pile:
                writer.WriteStartObject();
                writer.WriteString("$pile", pile.Type.ToString());
                writer.WriteEndObject();
                return true;
            case ICombatState or IRunState or PlayerCombatState or INetGameService:
                writer.WriteStartObject();
                writer.WriteString("$world", value.GetType().Name);
                writer.WriteEndObject();
                return true;
            default:
                if (IsWorldService(value.GetType()))
                {
                    writer.WriteStartObject();
                    writer.WriteString("$world", value.GetType().Name);
                    writer.WriteEndObject();
                    return true;
                }
                return false;
        }
    }

    private static int IndexOf(IReadOnlyList<CardModel> cards, CardModel card)
    {
        for (int i = 0; i < cards.Count; i++)
        {
            if (ReferenceEquals(cards[i], card))
            {
                return i;
            }
        }
        return -1;
    }

    // 游戏里管流程的单例和服务（同步器、执行器、各种管理器、存档、校验）不是某个时点的规则状态本身，只写类型名。
    private static readonly string[] WorldServiceSuffixes =
        ["Synchronizer", "Tracker", "Writer", "Manager", "Executor", "Service", "Buffer", "Db", "QueueSet"];

    private static bool IsWorldService(Type type)
    {
        if (type.Namespace?.StartsWith("MegaCrit", StringComparison.Ordinal) != true)
        {
            return false;
        }
        foreach (string suffix in WorldServiceSuffixes)
        {
            if (type.Name.EndsWith(suffix, StringComparison.Ordinal))
            {
                return true;
            }
        }
        return false;
    }

    private static bool IsCollection(Type type)
    {
        return type.IsArray
            || (typeof(IEnumerable).IsAssignableFrom(type) && type.Namespace is { } ns && ns.StartsWith("System.Collections", StringComparison.Ordinal));
    }

    // 运行时和第三方库里的类型（任务、锁、日志、反射对象等）不是规则状态，只写类型名。
    // 例外是值元组和键值对，它们按字段展开。
    private static bool IsOpaqueLibraryType(Type type)
    {
        if (type.IsGenericType)
        {
            Type definition = type.GetGenericTypeDefinition();
            if (definition == typeof(KeyValuePair<,>) || type.FullName?.StartsWith("System.ValueTuple`", StringComparison.Ordinal) == true)
            {
                return false;
            }
        }
        string ns = type.Namespace ?? "";
        return ns == "System"
            || ns.StartsWith("System.", StringComparison.Ordinal)
            || ns.StartsWith("Microsoft.", StringComparison.Ordinal)
            || (ns.StartsWith("Godot", StringComparison.Ordinal) && !type.IsValueType)
            || ns.StartsWith("Sentry", StringComparison.Ordinal)
            || ns.StartsWith("HarmonyLib", StringComparison.Ordinal);
    }

    private static FieldSlot[] BuildSlots(Type type)
    {
        var chain = new List<Type>();
        for (Type? t = type; t != null && t != typeof(object) && t != typeof(ValueType); t = t.BaseType)
        {
            chain.Add(t);
        }
        chain.Reverse();
        var names = new HashSet<string>(StringComparer.Ordinal);
        var slots = new List<FieldSlot>();
        foreach (Type level in chain)
        {
            foreach (FieldInfo field in level.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                if (typeof(Delegate).IsAssignableFrom(field.FieldType))
                {
                    continue;
                }
                string name = CleanName(field.Name);
                if (!names.Add(name))
                {
                    name = level.Name + "." + name;
                    names.Add(name);
                }
                slots.Add(new FieldSlot(name, field));
            }
        }
        return slots.ToArray();
    }

    // 编译器生成的后备字段（<Name>k__BackingField、主构造参数 <name>P）写成里面的名字。
    private static string CleanName(string name)
    {
        if (name.StartsWith('<'))
        {
            int close = name.IndexOf('>');
            if (close > 1)
            {
                return name[1..close];
            }
        }
        return name;
    }

    private readonly record struct FieldSlot(string Name, FieldInfo Field);
}
