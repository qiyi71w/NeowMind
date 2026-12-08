using HarmonyLib;
using MegaCrit.Sts2.Core.Debug;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.TestSupport;
using NeowMind.Host.Engine;

namespace NeowMind.Host.Game;

/// <summary>
/// 进程里的那一份游戏：引擎函数表、同步上下文、干预、初始化顺序和固定档案。一个进程只启动一次。
/// </summary>
internal sealed class GameRuntime
{
    private readonly MemorySaveStore _store;
    private readonly IReadOnlyDictionary<string, string> _profileFiles;

    private GameRuntime(MainLoop loop, MemorySaveStore store, PackFile pack, FixedProfile profile, IReadOnlyDictionary<string, string> profileFiles, string language)
    {
        Loop = loop;
        _store = store;
        Pack = pack;
        Profile = profile;
        _profileFiles = profileFiles;
        Language = language;
    }

    public MainLoop Loop { get; }

    public PackFile Pack { get; }

    public FixedProfile Profile { get; }

    /// <summary>宿主读的本地化表是哪种语言。来自每局载入的档案的设置，除非启动时另行指定。</summary>
    public string Language { get; }

    /// <summary>每局开局前载入的档案：固定档案，或对拍重走时记录里带的那一份。路径到内容。</summary>
    public IReadOnlyDictionary<string, string> ProfileFiles => _profileFiles;

    /// <summary>
    /// 启动游戏的规则部分。顺序是手工排的：游戏自己的一次性初始化会加载资源，宿主不调它，
    /// 只按同样的先后调其中规则要用的几步。
    /// </summary>
    /// <param name="gameDir">固定版本副本的游戏目录。</param>
    /// <param name="languageOverride">核对用：不读档案设置里的语言，改读这一种。</param>
    /// <param name="profileFiles">对拍重走用：每局载入这一份档案（含设置），而不是固定档案。固定档案照样生成和核对。</param>
    public static GameRuntime Start(string gameDir, string? languageOverride, IReadOnlyDictionary<string, string>? profileFiles = null)
    {
        EngineTable.Install();
        MainLoop loop = new();
        SynchronizationContext.SetSynchronizationContext(loop);
        EngineTable.DeferredCalls = loop;
        PackFile pack = new(Path.Combine(gameDir, GameIdentity.PackFile));
        Interventions.Apply(gameDir, pack);

        // 发行版从不打开这个开关。它让规则跳过界面节点、资源加载和各种等待。
        // 它还换掉了几处规则分支：这些地方换回实机那一支，要打开界面的由宿主替玩家回答。
        TestMode.IsOn = true;
        RealBranches.Apply();
        ScreenStandIns.Install();
        ShownCardRewardAlternatives.Install();
        NullUiCalls.Install();
        CanceledActionPop.Install();

        // 存档走宿主自己的内存存储；路径按"加载了 mod"的布局，与固定档案在实机一侧的文件布局相同。
        UserDataPathProvider.IsRunningModded = true;
        MemorySaveStore store = new();
        SaveManager saves = new(store, forceSynchronous: true);
        SaveManager.MockInstanceForTesting(saves);

        store.Reset(profileFiles ?? FixedProfile.BuildEarlyFiles(saves));
        Require(saves.InitSettingsData().Success, "档案的 settings.save");
        saves.InitProfileId();
        Require(saves.InitPrefsData().Success, "档案的 prefs.save");
        if (languageOverride != null)
        {
            saves.SettingsSave.Language = languageOverride;
        }

        // 开着测试开关时这一步立即返回"已跳过"，不扫 mod 目录。
        loop.Run(ModManager.Initialize(null!, saves.SettingsSave.ModSettings, ReleaseInfoManager.Instance.SemVer), "ModManager.Initialize");

        AccessTools.PropertySetter(typeof(LocManager), nameof(LocManager.Instance)).Invoke(null, [new LocManager()]);
        string language = LocManager.Instance.Language;
        if (language != saves.SettingsSave.Language)
        {
            throw new HostFailure(ExitCode.Usage, $"游戏不认语言 {saves.SettingsSave.Language}。");
        }

        AssemblyInfo.Init();
        ModelDb.Init();
        ModelIdSerializationCache.Init();
        ModelDb.InitIds();
        MessageTypes.Initialize();
        ActionTypes.Initialize();

        FixedProfile profile = FixedProfile.Generate(saves);
        GameRuntime runtime = new(loop, store, pack, profile, profileFiles ?? profile.Files, language);
        runtime.ReloadProfile();
        loop.Drain();
        runtime.ThrowIfGameLoggedErrors("启动");
        return runtime;
    }

    /// <summary>
    /// 每局开局前调用：把存储换回档案的那几个文件，再按游戏自己的载入路径（迁移管理器、校验）载入。
    /// 上一局对档案的改写（局数、统计）和留下的局内存档随之丢掉。语言在进程启动时已经定下，不再重读。
    /// </summary>
    public void ReloadProfile()
    {
        ReloadProfileFrom(_profileFiles);
    }

    /// <summary>核对用：其余三个文件不变，只把 <c>progress.save</c> 换成给定内容后载入。</summary>
    public void ReloadProfileWithProgress(string progressSave)
    {
        Dictionary<string, string> files = new(Profile.Files, StringComparer.Ordinal) { [FixedProfile.ProgressPath] = progressSave };
        ReloadProfileFrom(files);
    }

    public string? ReadSave(string path) => _store.ReadFile(path);

    /// <summary>游戏把被吞掉的异常记成错误日志；出现一条就不能再信后面的状态。</summary>
    public void ThrowIfGameLoggedErrors(string during)
    {
        if (Interventions.GameErrors > 0)
        {
            throw new HostFailure(ExitCode.GameStalled, $"{during}时游戏记了 {Interventions.GameErrors} 条错误，第一条：{Interventions.FirstGameError}");
        }
    }

    private void ReloadProfileFrom(IReadOnlyDictionary<string, string> files)
    {
        SaveManager saves = SaveManager.Instance;
        _store.Reset(files);
        saves.InitProfileId();
        Require(saves.InitPrefsData().Success, "档案的 prefs.save");
        Require(saves.InitProgressData().Success, "档案的 progress.save");
    }

    private static void Require(bool loaded, string what)
    {
        if (!loaded)
        {
            throw new HostFailure(ExitCode.Profile, $"游戏没能载入{what}。");
        }
    }
}
