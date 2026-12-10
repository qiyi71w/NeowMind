using System.Diagnostics;
using System.Reflection;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;
using HarmonyLib;
using MegaCrit.Sts2.Core.Assets;
using MegaCrit.Sts2.Core.Debug;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs.Metrics;
using MegaCrit.Sts2.Core.Saves;

namespace NeowMind.Host.Engine;

/// <summary>
/// 对游戏和 GodotSharp 的干预。每一处都是把一个要经引擎读文件、读时钟、读命令行、取贴图、打日志或往外上传的方法整个换掉，
/// 不改规则方法的内容。换在引擎方法上的都是宿主自己的真实现（查资源包或磁盘、读进程自己的时钟、
/// 照实回答宿主的情况），收到实现不了的请求照样以错误退出；
/// 贴图换在游戏自己的展示成员上：宿主没有贴图，那几个只供界面用的成员给 null，不去问引擎。
/// 清单见 <see cref="Applied" />，设计文档里逐条列着。另在 <c>PlayerChoiceContext.PopModel</c> 前后挂一对只读的钩子，
/// 认出它记的错误日志（见 <see cref="_poppingChoiceModel" />），不改这个方法。
/// </summary>
internal static class Interventions
{
    private const string PackScheme = "res://";
    private const string UserScheme = "user://";
    private const string ImageDirectory = "res://images/";

    /// <summary>宿主的用户数据目录。宿主自己不建它、不往里写：存档在内存里。游戏问这个目录下有没有东西时照磁盘上的实际情况答。</summary>
    private static readonly string UserDataDirectory = Path.Combine(AppContext.BaseDirectory, "user-data");

    private static readonly List<string> AppliedList = [];
    private static readonly Stopwatch Clock = Stopwatch.StartNew();
    private static PackFile _pack = null!;
    private static string _gameDir = null!;

    public static IReadOnlyList<string> Applied => AppliedList;

    /// <summary>游戏自己记的错误条数。大于 0 说明有异常被游戏吞掉了，宿主据此停下。认作无害的那一种不算在里面。</summary>
    public static int GameErrors { get; private set; }

    public static string? FirstGameError { get; private set; }

    /// <summary>游戏记的、宿主认作无害的错误日志条数，见 <see cref="_poppingChoiceModel" />。</summary>
    public static int ToleratedGameErrors { get; private set; }

    /// <summary>把游戏的普通日志也写到标准错误。</summary>
    public static bool Verbose { get; set; }

    /// <summary>
    /// 当前线程正在 <c>PlayerChoiceContext.PopModel</c> 里。这期间记下的错误日志是它记的那一条：要弹的模型不在栈顶。
    /// 它在这个方法自己的执行里同步记下，所以按"记的时候在不在这个方法里"认。
    /// <c>CardModel.OnPlayWrapper</c> 进来把牌压栈，牌的主人死了或战斗没了就提前返回、不弹；这张牌要是钩子里自动打出的（Hellraiser 抽到打击），
    /// 钩子回来弹自己时就记这一条。这个栈只供联机界面显示别的玩家因哪个模型在做选择，规则不读它；记这一条时没有异常被吞掉。
    /// </summary>
    [ThreadStatic]
    private static bool _poppingChoiceModel;

    public static void Apply(string gameDir, PackFile pack)
    {
        _gameDir = gameDir;
        _pack = pack;
        Harmony harmony = new("neowmind.host");

        Replace(harmony, AccessTools.Method(typeof(Logger), "GetIsRunningFromGodotEditor"), nameof(ReturnFalse),
            "Logger.GetIsRunningFromGodotEditor：返回 false（静态构造向引擎要命令行）");
        Replace(harmony, AccessTools.Method(typeof(ConsoleLogPrinter), nameof(ConsoleLogPrinter.Print)), nameof(PrintLog),
            "ConsoleLogPrinter.Print：写到宿主的标准错误并计数（原方法经引擎打印）");
        harmony.Patch(AccessTools.Method(typeof(PlayerChoiceContext), nameof(PlayerChoiceContext.PopModel)),
            prefix: new HarmonyMethod(typeof(Interventions), nameof(EnterPopModel)),
            finalizer: new HarmonyMethod(typeof(Interventions), nameof(LeavePopModel)));
        Replace(harmony, AccessTools.Method(typeof(LocManager), "ListLocalizationFiles"), nameof(ListPackFiles),
            "LocManager.ListLocalizationFiles：列出资源包里那个目录下的表（原方法经引擎的目录接口列）");
        Replace(harmony, AccessTools.Method(typeof(LocManager), "LoadTable"), nameof(LoadPackTable),
            "LocManager.LoadTable：从资源包原地读一张表（原方法经引擎的文件接口读）");
        Replace(harmony, AccessTools.Method(typeof(Godot.DirAccess), nameof(Godot.DirAccess.DirExistsAbsolute)), nameof(DirectoryExists),
            "Godot.DirAccess.DirExistsAbsolute：资源包里的目录查资源包，磁盘上的查磁盘（载入本地化表时问语言目录和覆盖目录在不在）");
        Replace(harmony, AccessTools.Method(typeof(Godot.ProjectSettings), nameof(Godot.ProjectSettings.GlobalizePath)), nameof(GlobalizeUserPath),
            "Godot.ProjectSettings.GlobalizePath：用户数据目录下的路径换成宿主的用户数据目录下的绝对路径（载入本地化表时拿它拼覆盖目录）");
        Replace(harmony, AccessTools.Method(typeof(LocManager), "LoadLocCompletionFile"), nameof(Skip),
            "LocManager.LoadLocCompletionFile：跳过（各语言的翻译完成度，只有界面用）");
        Replace(harmony, AccessTools.Method(typeof(Godot.Time), nameof(Godot.Time.GetTicksMsec)), nameof(ReadClock),
            "Godot.Time.GetTicksMsec：读进程自己的单调时钟（出牌时读引擎时钟，只用来定一段动画等待的长短）");
        Replace(harmony, AccessTools.Method(typeof(Godot.OS), nameof(Godot.OS.GetCmdlineArgs)), nameof(ReturnNoStrings),
            "Godot.OS.GetCmdlineArgs：返回空数组（CommandLineHelper 的静态构造会读）");
        Replace(harmony, AccessTools.Method(typeof(Godot.OS), nameof(Godot.OS.HasFeature)), nameof(HasNoEditorFeature),
            "Godot.OS.HasFeature：问是不是编辑器时答不是，问别的特性以错误退出（存档路径和日志会问）");
        Replace(harmony, AccessTools.Method(typeof(ReleaseInfoManager), "LoadConfig"), nameof(LoadReleaseInfo),
            "ReleaseInfoManager.LoadConfig：用 System.IO 读副本里的 release_info.json（原方法经引擎找文件）");
        Replace(harmony, AccessTools.Method(typeof(GodotFileIo), nameof(GodotFileIo.CreateDirectory)), nameof(Skip),
            "GodotFileIo.CreateDirectory：跳过（离线平台层在工作目录开一个经引擎的文件存储）");
        Replace(harmony, AccessTools.Method(typeof(GodotFileIo), nameof(GodotFileIo.FileExists)), nameof(DiskFileExists),
            "GodotFileIo.FileExists：磁盘上的路径查磁盘（同一个文件存储，找一个只有开发时才有的联机名字文件）");
        Replace(harmony, AccessTools.Method(typeof(AssetCache), "LoadAsset"), nameof(LoadNoImage),
            "AssetCache.LoadAsset：图片给 null，别的资源以错误退出（游戏自己的贴图缓存，悬浮提示里的能量图标从这里取）");
        Replace(harmony, AccessTools.PropertyGetter(typeof(PowerModel), nameof(PowerModel.Icon)), nameof(NoTexture),
            "PowerModel.Icon：给 null（能力的图标，只有界面用；悬浮提示会取）");
        Replace(harmony, AccessTools.PropertyGetter(typeof(EnchantmentModel), nameof(EnchantmentModel.Icon)), nameof(NoCompressedTexture),
            "EnchantmentModel.Icon：给 null（附魔的图标，只有界面用；悬浮提示会取）");
        Replace(harmony, AccessTools.Method(typeof(AtlasManager), nameof(AtlasManager.LoadAtlas)), nameof(Skip),
            "AtlasManager.LoadAtlas：跳过（图集只有界面用；眩晕意图的悬浮提示会去加载意图图集，没加载时取到的图是 null）");
        Replace(harmony, AccessTools.Method(typeof(Godot.TranslationServer), nameof(Godot.TranslationServer.SetLocale)), nameof(Skip),
            "Godot.TranslationServer.SetLocale：跳过（换语言时通知引擎的翻译服务，只管引擎自己的界面文字）");
        Replace(harmony, AccessTools.Method(typeof(MetricUtilities), nameof(MetricUtilities.UploadRunMetrics), [typeof(SerializableRun), typeof(bool), typeof(ulong)]), nameof(Skip),
            "MetricUtilities.UploadRunMetrics：跳过（一局结束时把这一局的统计上传给游戏的开发者；只有对拍重走走到游戏宣布通关时调到）");
    }

    private static void Replace(Harmony harmony, MethodBase? original, string replacement, string description)
    {
        if (original == null)
        {
            throw new InvalidOperationException($"找不到要干预的方法：{description}");
        }
        harmony.Patch(original, prefix: new HarmonyMethod(typeof(Interventions), replacement));
        AppliedList.Add(description);
    }

    private static bool Skip() => false;

    private static bool ReturnFalse(ref bool __result)
    {
        __result = false;
        return false;
    }

    private static bool ReadClock(ref ulong __result)
    {
        __result = (ulong)Clock.ElapsedMilliseconds;
        return false;
    }

    private static bool ReturnNoStrings(ref string[] __result)
    {
        __result = [];
        return false;
    }

    // 宿主不是编辑器；别的特性没有登记，问到就退出。
    private static bool HasNoEditorFeature(string __0, ref bool __result)
    {
        if (__0 != "editor")
        {
            EngineFault.Exit($"Godot.OS.HasFeature（{__0}）");
        }
        __result = false;
        return false;
    }

    // 游戏自己的贴图缓存：宿主不加载图片，资源包图片目录下的贴图和图集里的小图给 null。
    // 图片之外的资源（场景、材质、字体、音频）规则路径上不该要，要了就退出。
    private static bool LoadNoImage(string __0, ref Godot.Resource? __result)
    {
        if (!__0.StartsWith(ImageDirectory, StringComparison.Ordinal) || HasParentSegment(__0))
        {
            EngineFault.Exit($"AssetCache.LoadAsset（{__0}）");
        }
        __result = null;
        return false;
    }

    private static bool NoTexture(ref Godot.Texture2D? __result)
    {
        __result = null;
        return false;
    }

    private static bool NoCompressedTexture(ref Godot.CompressedTexture2D? __result)
    {
        __result = null;
        return false;
    }

    private static bool HasParentSegment(string path) => path.Contains("..", StringComparison.Ordinal);

    // 这个文件存储的目录和文件名都得是磁盘上的普通路径；带引擎路径前缀的宿主查不了。
    private static bool DiskFileExists(GodotFileIo __instance, string __0, ref bool __result)
    {
        if (__instance.SaveDir.Contains("://", StringComparison.Ordinal) || __0.Contains("://", StringComparison.Ordinal))
        {
            EngineFault.Exit($"GodotFileIo.FileExists（{__instance.SaveDir}，{__0}）");
        }
        __result = File.Exists(__instance.GetFullPath(__0));
        return false;
    }

    private static bool DirectoryExists(string __0, ref bool __result)
    {
        if (__0.StartsWith(PackScheme, StringComparison.Ordinal))
        {
            __result = _pack.List(PackDirectory(__0)).Count > 0;
            return false;
        }
        if (__0.Contains("://", StringComparison.Ordinal))
        {
            EngineFault.Exit($"Godot.DirAccess.DirExistsAbsolute（{__0}）");
        }
        __result = Directory.Exists(__0);
        return false;
    }

    private static bool GlobalizeUserPath(string __0, ref string __result)
    {
        if (!__0.StartsWith(UserScheme, StringComparison.Ordinal) || HasParentSegment(__0))
        {
            EngineFault.Exit($"Godot.ProjectSettings.GlobalizePath（{__0}）");
        }
        __result = Path.Combine(UserDataDirectory, __0[UserScheme.Length..]);
        return false;
    }

    private static bool LoadReleaseInfo(ref ReleaseInfo? __result)
    {
        string json = File.ReadAllText(Path.Combine(_gameDir, "release_info.json"));
        Type context = typeof(ReleaseInfo).Assembly.GetType("MegaCrit.Sts2.Core.Debug.ReleaseInfoJsonSerializerContext", throwOnError: true)!;
        object typeInfo = Traverse.Create(context).Property("Default").Property("ReleaseInfo").GetValue();
        __result = (ReleaseInfo?)JsonSerializer.Deserialize(json, (JsonTypeInfo)typeInfo);
        return false;
    }

    private static bool PrintLog(LogLevel logLevel, string text)
    {
        if (logLevel >= LogLevel.Error)
        {
            if (_poppingChoiceModel)
            {
                ToleratedGameErrors++;
            }
            else
            {
                GameErrors++;
                FirstGameError ??= text;
            }
        }
        if (Verbose || logLevel >= LogLevel.Warn)
        {
            Console.Error.WriteLine($"[game {logLevel}] {text}");
        }
        return false;
    }

    private static void EnterPopModel() => _poppingChoiceModel = true;

    private static void LeavePopModel() => _poppingChoiceModel = false;

    private static bool ListPackFiles(string __0, ref IEnumerable<string> __result)
    {
        string directory = PackDirectory(__0);
        __result = _pack.List(directory)
            .Select(path => path[directory.Length..])
            .Where(static name => !name.Contains('/') && name.EndsWith(".json", StringComparison.Ordinal))
            .ToArray();
        return false;
    }

    private static bool LoadPackTable(string __0, ref Dictionary<string, string> __result)
    {
        __result = JsonSerializer.Deserialize<Dictionary<string, string>>(_pack.ReadText(PackEntry(__0)))!;
        return false;
    }

    // "res://a/b" 在资源包里的文件路径是 "a/b"，目录是 "a/b/"；包的根目录是空前缀。
    private static string PackEntry(string path)
    {
        if (!path.StartsWith(PackScheme, StringComparison.Ordinal) || HasParentSegment(path))
        {
            EngineFault.Exit($"读资源包（{path}）");
        }
        return path[PackScheme.Length..];
    }

    private static string PackDirectory(string path)
    {
        string entry = PackEntry(path).TrimEnd('/');
        return entry.Length == 0 ? string.Empty : entry + "/";
    }
}
