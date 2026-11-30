using System.Reflection;
using System.Reflection.Emit;
using System.Security.Cryptography;
using System.Text.Json;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;
using NeowMind.Protocol;

namespace NeowMind.Host.Observation;

/// <summary>
/// 内容表：每个词表编号一行 JSON，第 i 行（从 0 起）是编号 i + 2。启动时从本机游戏读出，握手时传一次，不进仓库。
/// 卡、遗物、药水、能力带静态属性和效果签名；敌人只有初始生命范围；其余编号是空对象。
/// 枚举值和点名的实体一律写成词表编号。各键的含义见设计文档。
///
/// 效果签名只从程序集的元数据和指令里的引用得出三个名字集合（调了哪些指令、重写了哪些钩子、
/// 点名了哪些实体），不带任何方法的内容。
/// </summary>
internal sealed class ContentTable
{
    private const string CommandNamespace = "MegaCrit.Sts2.Core.Commands";

    // 只管声音、特效和对白的指令类不算进效果签名。
    private static readonly HashSet<string> PresentationCommands = new(StringComparer.Ordinal) { "Cmd", "SfxCmd", "VfxCmd", "TalkCmd", "ThinkCmd" };

    private static readonly OpCode[] OneByteOpCodes = new OpCode[0x100];
    private static readonly OpCode[] TwoByteOpCodes = new OpCode[0x100];

    private readonly Vocabulary _vocabulary;
    private readonly SortedSet<string> _commands = new(StringComparer.Ordinal);
    private readonly SortedSet<string> _hooks = new(StringComparer.Ordinal);
    private readonly SortedSet<int> _names = [];

    static ContentTable()
    {
        foreach (FieldInfo field in typeof(OpCodes).GetFields(BindingFlags.Public | BindingFlags.Static))
        {
            OpCode code = (OpCode)field.GetValue(null)!;
            if (code.Size == 1)
            {
                OneByteOpCodes[code.Value & 0xFF] = code;
            }
            else
            {
                TwoByteOpCodes[code.Value & 0xFF] = code;
            }
        }
    }

    private ContentTable(Vocabulary vocabulary)
    {
        _vocabulary = vocabulary;
    }

    public byte[] Bytes { get; private set; } = [];

    public byte[] Sha256 { get; private set; } = [];

    public static ContentTable Build(Vocabulary vocabulary)
    {
        ContentTable table = new(vocabulary);
        Dictionary<string, AbstractModel> models = new(StringComparer.Ordinal);
        foreach (AbstractModel model in ModelDb.All)
        {
            models[$"{Vocabulary.ModelNamespace}:{model.Id}"] = model;
        }

        // 类型名里的尖括号照原样写，不转成 \u003C。
        JsonWriterOptions options = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
        using MemoryStream stream = new();
        for (int id = Wire.FirstVocabularyId; id < vocabulary.Size; id++)
        {
            using (Utf8JsonWriter writer = new(stream, options))
            {
                writer.WriteStartObject();
                if (models.TryGetValue(vocabulary.Name(id), out AbstractModel? model))
                {
                    table.WriteModel(writer, model);
                }
                writer.WriteEndObject();
            }
            stream.WriteByte((byte)'\n');
        }
        table.Bytes = stream.ToArray();
        table.Sha256 = SHA256.HashData(table.Bytes);
        return table;
    }

    private void WriteModel(Utf8JsonWriter writer, AbstractModel model)
    {
        switch (model)
        {
            case CardModel card:
                writer.WriteString("kind", "card");
                writer.WriteNumber("type", _vocabulary.Enum(card.Type));
                writer.WriteNumber("rarity", _vocabulary.Enum(card.Rarity));
                writer.WriteNumber("target_type", _vocabulary.Enum(card.TargetType));
                writer.WriteNumber("pool", _vocabulary.Model(card.Pool));
                writer.WriteNumber("max_upgrade_level", card.MaxUpgradeLevel);
                writer.WriteBoolean("can_be_generated_in_combat", card.CanBeGeneratedInCombat);
                writer.WriteBoolean("gains_block", card.GainsBlock);
                writer.WriteBoolean("has_turn_end_in_hand_effect", card.HasTurnEndInHandEffect);
                WriteIds(writer, "tags", card.Tags.Select(tag => _vocabulary.Enum(tag)));
                writer.WriteStartArray("levels");
                WriteCardLevel(writer, card);
                if (card.MaxUpgradeLevel > 0)
                {
                    CardModel upgraded = card.ToMutable();
                    for (int level = 1; level <= card.MaxUpgradeLevel; level++)
                    {
                        upgraded.UpgradeInternal();
                        upgraded.FinalizeUpgradeInternal();
                        WriteCardLevel(writer, upgraded);
                    }
                }
                writer.WriteEndArray();
                WriteSignature(writer, model);
                break;
            case RelicModel relic:
                writer.WriteString("kind", "relic");
                writer.WriteNumber("rarity", _vocabulary.Enum(relic.Rarity));
                writer.WriteBoolean("is_stackable", relic.IsStackable);
                writer.WriteBoolean("has_upon_pickup_effect", relic.HasUponPickupEffect);
                writer.WriteBoolean("spawns_pets", relic.SpawnsPets);
                writer.WriteBoolean("adds_pet", relic.AddsPet);
                writer.WriteBoolean("is_allowed_in_shops", relic.IsAllowedInShops);
                WriteVars(writer, relic.DynamicVars);
                WriteSignature(writer, model);
                break;
            case PotionModel potion:
                writer.WriteString("kind", "potion");
                writer.WriteNumber("rarity", _vocabulary.Enum(potion.Rarity));
                writer.WriteNumber("usage", _vocabulary.Enum(potion.Usage));
                writer.WriteNumber("target_type", _vocabulary.Enum(potion.TargetType));
                writer.WriteBoolean("can_be_generated_in_combat", potion.CanBeGeneratedInCombat);
                WriteVars(writer, potion.DynamicVars);
                WriteSignature(writer, model);
                break;
            case PowerModel power:
                writer.WriteString("kind", "power");
                writer.WriteNumber("type", _vocabulary.Enum(power.Type));
                writer.WriteNumber("stack_type", _vocabulary.Enum(power.StackType));
                writer.WriteBoolean("allow_negative", power.AllowNegative);
                WriteVars(writer, power.DynamicVars);
                WriteSignature(writer, model);
                break;
            case MonsterModel monster:
                // 没有对局在进行时读到的是不带进阶修正的范围；带修正的实际生命在每步的帧里。
                writer.WriteString("kind", "monster");
                writer.WriteNumber("min_initial_hp", monster.MinInitialHp);
                writer.WriteNumber("max_initial_hp", monster.MaxInitialHp);
                break;
        }
    }

    private void WriteCardLevel(Utf8JsonWriter writer, CardModel card)
    {
        writer.WriteStartObject();
        // 不带任何临时修正的费用：升级改的是它，不是印在牌面上的初始费用。
        writer.WriteNumber("cost", card.EnergyCost.GetWithModifiers(CostModifiers.None));
        writer.WriteBoolean("costs_x", card.EnergyCost.CostsX);
        writer.WriteNumber("star_cost", card.BaseStarCost);
        writer.WriteBoolean("star_costs_x", card.HasStarCostX);
        WriteIds(writer, "keywords", card.Keywords.Select(keyword => _vocabulary.Enum(keyword)));
        WriteVars(writer, card.DynamicVars);
        writer.WriteEndObject();
    }

    private static void WriteVars(Utf8JsonWriter writer, DynamicVarSet vars)
    {
        writer.WriteStartArray("vars");
        foreach (DynamicVar variable in vars.Values.OrderBy(static variable => variable.Name, StringComparer.Ordinal))
        {
            writer.WriteStartObject();
            writer.WriteString("name", variable.Name);
            writer.WriteString("type", TypeName(variable.GetType()));
            writer.WriteNumber("value", variable.BaseValue);
            writer.WriteEndObject();
        }
        writer.WriteEndArray();
    }

    private static void WriteIds(Utf8JsonWriter writer, string name, IEnumerable<int> ids)
    {
        writer.WriteStartArray(name);
        foreach (int id in ids.Order())
        {
            writer.WriteNumberValue(id);
        }
        writer.WriteEndArray();
    }

    private void WriteSignature(Utf8JsonWriter writer, AbstractModel model)
    {
        _commands.Clear();
        _hooks.Clear();
        _names.Clear();
        int self = _vocabulary.Model(model.Id);

        // 模型自己的类，连同它和类别基类之间的中间类。类别基类（卡、遗物……）和更上面的不算。
        for (Type? type = model.GetType(); type != null && type.BaseType != typeof(AbstractModel) && type != typeof(AbstractModel); type = type.BaseType)
        {
            foreach (MethodInfo method in type.GetMethods(BindingFlags.DeclaredOnly | BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
            {
                if (method.IsVirtual && !method.IsSpecialName && method.GetBaseDefinition().DeclaringType != type)
                {
                    _hooks.Add(method.Name);
                }
            }
            ScanType(type);
        }
        _names.Remove(self);

        writer.WriteStartArray("commands");
        foreach (string command in _commands)
        {
            writer.WriteStringValue(command);
        }
        writer.WriteEndArray();
        writer.WriteStartArray("hooks");
        foreach (string hook in _hooks)
        {
            writer.WriteStringValue(hook);
        }
        writer.WriteEndArray();
        WriteIds(writer, "names", _names);
    }

    // 一个类声明的全部方法，连同编译器为它的异步方法和闭包生成的嵌套类。
    private void ScanType(Type type)
    {
        const BindingFlags Declared = BindingFlags.DeclaredOnly | BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
        foreach (MethodBase method in type.GetMethods(Declared).Cast<MethodBase>().Concat(type.GetConstructors(Declared)))
        {
            ScanMethod(method);
        }
        foreach (Type nested in type.GetNestedTypes(BindingFlags.DeclaredOnly | BindingFlags.Public | BindingFlags.NonPublic))
        {
            ScanType(nested);
        }
    }

    private void ScanMethod(MethodBase method)
    {
        byte[]? code = method.GetMethodBody()?.GetILAsByteArray();
        if (code == null)
        {
            return;
        }
        Type[]? typeArguments = method.DeclaringType is { IsGenericType: true } declaring ? declaring.GetGenericArguments() : null;
        Type[]? methodArguments = method.IsGenericMethod ? method.GetGenericArguments() : null;
        for (int position = 0; position < code.Length;)
        {
            OpCode opCode = code[position] == 0xFE ? TwoByteOpCodes[code[position + 1]] : OneByteOpCodes[code[position]];
            position += opCode.Size;
            switch (opCode.OperandType)
            {
                case OperandType.InlineMethod:
                case OperandType.InlineField:
                case OperandType.InlineType:
                case OperandType.InlineTok:
                    Note(method.Module.ResolveMember(BitConverter.ToInt32(code, position), typeArguments, methodArguments));
                    position += 4;
                    break;
                case OperandType.InlineSwitch:
                    position += 4 + (4 * BitConverter.ToInt32(code, position));
                    break;
                case OperandType.InlineNone:
                    break;
                case OperandType.ShortInlineBrTarget:
                case OperandType.ShortInlineI:
                case OperandType.ShortInlineVar:
                    position += 1;
                    break;
                case OperandType.InlineVar:
                    position += 2;
                    break;
                case OperandType.InlineI8:
                case OperandType.InlineR:
                    position += 8;
                    break;
                default:
                    position += 4;
                    break;
            }
        }
    }

    private void Note(MemberInfo? member)
    {
        switch (member)
        {
            case Type type:
                NoteType(type);
                break;
            case MethodBase method:
                NoteType(method.DeclaringType);
                if (method.DeclaringType is { Namespace: CommandNamespace } commands && !PresentationCommands.Contains(commands.Name))
                {
                    _commands.Add($"{TypeName(commands)}.{method.Name}");
                }
                if (method.IsGenericMethod)
                {
                    foreach (Type argument in method.GetGenericArguments())
                    {
                        NoteType(argument);
                    }
                }
                break;
            case FieldInfo field:
                NoteType(field.DeclaringType);
                break;
        }
    }

    // 指令里引用到的类型如果是一个登记在册的模型，就算"点名"了它。泛型实参同样算。
    private void NoteType(Type? type)
    {
        if (type == null || type.IsGenericParameter)
        {
            return;
        }
        if (type.IsGenericType)
        {
            foreach (Type argument in type.GetGenericArguments())
            {
                NoteType(argument);
            }
        }
        if (!type.IsAbstract && type.IsSubclassOf(typeof(AbstractModel)) && ModelDb.Contains(type))
        {
            _names.Add(_vocabulary.Model(ModelDb.GetId(type)));
        }
    }

    private static string TypeName(Type type)
    {
        if (!type.IsGenericType)
        {
            return type.Name;
        }
        string name = type.Name[..type.Name.IndexOf('`')];
        return $"{name}<{string.Join(",", type.GetGenericArguments().Select(TypeName))}>";
    }
}
