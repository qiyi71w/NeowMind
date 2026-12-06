using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Models;
using NeowMind.Protocol;

namespace NeowMind.Host.Game;

/// <summary>一次选牌是从哪个入口来的、带着什么要求。选择器接口本身只拿得到可选的牌和张数。</summary>
internal sealed class SelectionRequest
{
    public string EntryPoint = string.Empty;
    public SelectionPurpose Purpose;
    public AbstractModel? Source;
    public string? PromptTable;
    public string? PromptKey;
    public bool RequiresManualConfirmation;
    public bool Cancelable;
    public bool CanSkip;

    /// <summary>入口拿到的是生成结果（例如 <c>FromSimpleGridForRewards</c>）时，选牌界面摆出的就是它们；选择器只拿得到其中的牌。</summary>
    public IReadOnlyList<MegaCrit.Sts2.Core.Entities.Cards.CardCreationResult>? CreationResults;
}

/// <summary>
/// 在游戏的各个选牌入口前记下这次选牌的入口名、提示语的键、触发它的模型和几项要求。
/// 只读入口的参数，不改它们，也不改入口方法的内容。
/// </summary>
internal static class SelectionProbe
{
    private static SelectionRequest? _pending;
    private static int _depth;

    public static void Install()
    {
        Harmony harmony = new("neowmind.host.selection");
        HarmonyMethod leave = new(typeof(SelectionProbe), nameof(Leave));
        foreach (MethodInfo method in typeof(CardSelectCmd).GetMethods(BindingFlags.Public | BindingFlags.Static))
        {
            if (!method.Name.StartsWith("From", StringComparison.Ordinal) || method.Name == nameof(CardSelectCmd.FromChooseABundleScreen))
            {
                continue;
            }
            HashSet<string> parameters = method.GetParameters().Select(parameter => parameter.Name!).ToHashSet(StringComparer.Ordinal);
            string enter = (parameters.Contains("prefs"), parameters.Contains("source"), parameters.Contains("canSkip")) switch
            {
                (true, true, _) => nameof(EnterWithPrefsAndSource),
                (true, false, _) => nameof(EnterWithPrefs),
                (false, true, _) => nameof(EnterWithSource),
                (false, false, true) => nameof(EnterWithSkip),
                _ => nameof(Enter),
            };
            harmony.Patch(method, prefix: new HarmonyMethod(typeof(SelectionProbe), enter), postfix: leave);
            if (method.GetParameters().Any(static parameter => parameter.Name == "cards" && typeof(IReadOnlyList<MegaCrit.Sts2.Core.Entities.Cards.CardCreationResult>).IsAssignableFrom(parameter.ParameterType)))
            {
                // 排在上面那个前缀之后：这次选牌的记录已经开好。
                harmony.Patch(method, prefix: new HarmonyMethod(typeof(SelectionProbe), nameof(EnterWithCreationResults)));
            }
        }
    }

    /// <summary>取走最近一次入口记下的要求。选择器被调用时取；没有记录时给一份空的。</summary>
    public static SelectionRequest Take()
    {
        SelectionRequest request = _pending ?? new SelectionRequest { Purpose = SelectionPurpose.Other };
        _pending = null;
        return request;
    }

    // 有的入口只是转给另一个入口。最外层的入口决定用途，里层的补上它没有的项。
    private static SelectionRequest Begin(MethodBase method)
    {
        if (_depth++ == 0 || _pending == null)
        {
            _pending = new SelectionRequest { EntryPoint = method.Name, Purpose = PurposeOf(method.Name) };
        }
        return _pending;
    }

    private static void Enter(MethodBase __originalMethod) => Begin(__originalMethod);

    private static void EnterWithSkip(MethodBase __originalMethod, bool canSkip)
    {
        Begin(__originalMethod).CanSkip = canSkip;
    }

    private static void EnterWithSource(MethodBase __originalMethod, AbstractModel source)
    {
        Begin(__originalMethod).Source ??= source;
    }

    private static void EnterWithPrefs(MethodBase __originalMethod, CardSelectorPrefs prefs)
    {
        ApplyPrefs(Begin(__originalMethod), prefs);
    }

    private static void EnterWithPrefsAndSource(MethodBase __originalMethod, CardSelectorPrefs prefs, AbstractModel source)
    {
        SelectionRequest request = Begin(__originalMethod);
        request.Source ??= source;
        ApplyPrefs(request, prefs);
    }

    private static void EnterWithCreationResults(IReadOnlyList<MegaCrit.Sts2.Core.Entities.Cards.CardCreationResult> cards)
    {
        _pending!.CreationResults ??= cards;
    }

    private static void Leave()
    {
        _depth--;
    }

    private static void ApplyPrefs(SelectionRequest request, CardSelectorPrefs prefs)
    {
        request.RequiresManualConfirmation = prefs.RequireManualConfirmation;
        request.Cancelable = prefs.Cancelable;
        request.PromptTable = prefs.Prompt?.LocTable;
        request.PromptKey = prefs.Prompt?.LocEntryKey;
        if (request.Purpose == SelectionPurpose.Other && request.PromptTable == "card_selection")
        {
            request.Purpose = request.PromptKey switch
            {
                "TO_DISCARD" => SelectionPurpose.Discard,
                "TO_EXHAUST" => SelectionPurpose.Exhaust,
                "TO_UPGRADE" => SelectionPurpose.Upgrade,
                "TO_TRANSFORM" => SelectionPurpose.Transform,
                "TO_ENCHANT" => SelectionPurpose.Enchant,
                "TO_REMOVE" => SelectionPurpose.Remove,
                _ => SelectionPurpose.Other,
            };
        }
    }

    private static SelectionPurpose PurposeOf(string entryPoint)
    {
        return entryPoint switch
        {
            nameof(CardSelectCmd.FromChooseACardScreen) or nameof(CardSelectCmd.FromSimpleGridForRewards) => SelectionPurpose.Obtain,
            nameof(CardSelectCmd.FromDeckForUpgrade) or nameof(CardSelectCmd.FromHandForUpgrade) => SelectionPurpose.Upgrade,
            nameof(CardSelectCmd.FromDeckForTransformation) => SelectionPurpose.Transform,
            nameof(CardSelectCmd.FromDeckForEnchantment) => SelectionPurpose.Enchant,
            nameof(CardSelectCmd.FromDeckForRemoval) => SelectionPurpose.Remove,
            nameof(CardSelectCmd.FromHandForDiscard) => SelectionPurpose.Discard,
            _ => SelectionPurpose.Other,
        };
    }
}
