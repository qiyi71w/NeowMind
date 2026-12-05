using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Nodes.Ftue;
using MegaCrit.Sts2.Core.Nodes.Multiplayer;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Saves.Validation;
using MegaCrit.Sts2.Core.Timeline;

namespace NeowMind.Host.Game;

/// <summary>
/// 固定档案 <c>full-unlock-v0.111.1-r1</c>：全部官方内容已解锁、各角色最高进阶 10、不是新档。
/// 四个文件都由这里的代码用游戏自己的进度类型和序列化器生成，不从磁盘读。
/// 生成结果的两个哈希与下面记的常量不符时宿主不启动。
/// </summary>
internal sealed class FixedProfile
{
    public const string Name = "full-unlock-v0.111.1-r1";

    /// <summary><c>progress.save</c> 字节的 SHA-256。公开的对局记录带的就是它。</summary>
    public const string ProgressSha256 = "31359b4b9084ec0107bbef11c4c57f01451a6c4bab2244022842e84241fc7d44";

    /// <summary>全套文件清单（<c>SHA256SUMS</c>）字节的 SHA-256。</summary>
    public const string ManifestSha256 = "070e8b5e0245666961fa3192f594da84b0d928400fddb817871183fe4ee4252c";

    public const string SettingsPath = "settings.save";
    public const string ProfilePath = "modded/profile.save";
    public const string PrefsPath = "modded/profile1/saves/prefs.save";
    public const string ProgressPath = "modded/profile1/saves/progress.save";

    /// <summary>实机一侧账号目录在 <c>APPDATA</c> 下的位置；清单里的路径以它开头。</summary>
    private const string AccountDir = "SlayTheSpire2/default/1";

    private const string Language = "zhs";

    /// <summary>只用于一个遗物图标的变体和遥测；写死是为了让文件可复现。</summary>
    private const string UniqueId = "NEOWMND";

    /// <summary>2026-11-28T00:00:00Z。纪元的获得日期只在时间线界面上显示。</summary>
    private const long EpochObtainDate = 1795824000;

    private FixedProfile(SortedDictionary<string, string> files, string manifest)
    {
        Files = files;
        Manifest = manifest;
    }

    /// <summary>账号目录下的四个文件：相对路径到内容。</summary>
    public IReadOnlyDictionary<string, string> Files { get; }

    /// <summary><c>sha256sum</c> 格式的清单，路径相对 <c>APPDATA</c>。</summary>
    public string Manifest { get; }

    /// <summary>
    /// 不依赖模型库的三个文件：设置、档案槽位、偏好。模型库要在本地化表之后初始化，
    /// 而读哪种语言的表写在设置里，所以这三个文件先生成、先载入。
    /// </summary>
    public static SortedDictionary<string, string> BuildEarlyFiles(SaveManager saves)
    {
        SettingsSave settings = new()
        {
            SchemaVersion = saves.GetLatestSchemaVersion<SettingsSave>(),
            Language = Language,
            SeenEaDisclaimer = true,
            ModSettings = new ModSettings { PlayerAgreedToModLoading = true },
        };
        ProfileSave profile = new() { SchemaVersion = saves.GetLatestSchemaVersion<ProfileSave>(), LastProfileId = 1 };
        PrefsSave prefs = new() { SchemaVersion = saves.GetLatestSchemaVersion<PrefsSave>() };
        return new SortedDictionary<string, string>(StringComparer.Ordinal)
        {
            [SettingsPath] = Serialize(settings),
            [ProfilePath] = Serialize(profile),
            [PrefsPath] = Serialize(prefs),
        };
    }

    /// <summary>生成全套四个文件并核对两个哈希。要在模型库初始化之后调用。</summary>
    public static FixedProfile Generate(SaveManager saves)
    {
        SortedDictionary<string, string> files = BuildEarlyFiles(saves);
        SerializableProgress progress = BuildProgress().ToSerializable();
        progress.SchemaVersion = saves.GetLatestSchemaVersion<SerializableProgress>();
        files[ProgressPath] = Serialize(progress);

        string manifest = BuildManifest(files);
        string progressSha = Sha256(files[ProgressPath]);
        string manifestSha = Sha256(manifest);
        if (progressSha != ProgressSha256 || manifestSha != ManifestSha256)
        {
            throw new HostFailure(
                ExitCode.Profile,
                $"生成的固定档案 {Name} 与记下的哈希不符，拒绝启动。\n"
                + $"  progress.save 期望 {ProgressSha256}\n  progress.save 实际 {progressSha}\n"
                + $"  清单 期望 {ManifestSha256}\n  清单 实际 {manifestSha}");
        }
        return new FixedProfile(files, manifest);
    }

    /// <summary><c>sha256sum</c> 格式的清单：每个文件一行，路径相对 <c>APPDATA</c>，按路径的序数排。</summary>
    public static string BuildManifest(IReadOnlyDictionary<string, string> files)
    {
        StringBuilder manifest = new();
        foreach ((string path, string content) in files.OrderBy(static file => file.Key, StringComparer.Ordinal))
        {
            manifest.Append(Sha256(content)).Append("  ").Append(AccountDir).Append('/').Append(path).Append('\n');
        }
        return manifest.ToString();
    }

    public static string Sha256(string content) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(content)));

    /// <summary>
    /// 按实机一侧的布局写出：<c>appdata/SlayTheSpire2/default/1/</c> 下四个文件，另有清单和档名、哈希。
    /// 整个 <c>appdata</c> 目录在实机上当作 <c>APPDATA</c> 用。
    /// </summary>
    public void WriteTo(string directory)
    {
        foreach ((string path, string content) in Files)
        {
            string target = Path.Combine(directory, "appdata", AccountDir, path);
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.WriteAllBytes(target, Encoding.UTF8.GetBytes(content));
        }
        File.WriteAllText(Path.Combine(directory, "SHA256SUMS"), Manifest);
        File.WriteAllText(
            Path.Combine(directory, "profile.json"),
            "{\n"
            + $"  \"name\": \"{Name}\",\n"
            + $"  \"game_version\": \"{GameIdentity.Version}\",\n"
            + $"  \"profile_sha256\": \"{ProgressSha256}\",\n"
            + $"  \"manifest_sha256\": \"{ManifestSha256}\"\n"
            + "}\n");
    }

    // 各字段取什么值、各管什么，见设计文档"固定档案"一节。
    private static ProgressState BuildProgress()
    {
        ProgressState progress = ProgressState.FromSerializable(new SerializableProgress { UniqueId = UniqueId }, new DeserializationContext());
        ModelId ironclad = ModelDb.GetId<Ironclad>();

        progress.EnableFtues = false;
        foreach (string key in TutorialKeys())
        {
            progress.MarkFtueAsComplete(key);
        }

        // 时间线：全部纪元揭示。角色、各卡池遗物池药水池、事件、先古之民、另一个第一幕和进阶选择器都由纪元解锁。
        foreach (string id in EpochModel.AllEpochIds)
        {
            progress.ObtainEpochOverride(id, EpochState.Revealed);
        }
        foreach (SerializableEpoch epoch in progress.Epochs)
        {
            epoch.ObtainDate = EpochObtainDate;
        }

        // 已发现的内容。已发现的幕还决定会不会被强制送进没发现过的另一个第一幕。
        foreach (CardModel card in ModelDb.AllCards)
        {
            progress.MarkCardAsSeen(card.Id);
        }
        foreach (RelicModel relic in ModelDb.AllRelics)
        {
            progress.MarkRelicAsSeen(relic.Id);
        }
        foreach (PotionModel potion in ModelDb.AllPotions)
        {
            progress.MarkPotionAsSeen(potion.Id);
        }
        foreach (EventModel gameEvent in ModelDb.AllEvents)
        {
            progress.MarkEventAsSeen(gameEvent.Id);
        }
        foreach (ActModel act in ModelDb.Acts)
        {
            progress.MarkActAsSeen(act.Id);
        }

        // 已见的遭遇：某幕发现顺序里第一个没见过的 Boss 会被强制设成该幕 Boss。
        foreach (EncounterModel encounter in ModelDb.AllEncounters)
        {
            progress.GetOrCreateEncounterStats(encounter.Id).FightStats.Add(new FightStats { Character = ironclad, Wins = 1 });
        }
        foreach (MonsterModel monster in ModelDb.Monsters)
        {
            progress.GetOrCreateEnemyStats(monster.Id).FightStats.Add(new FightStats { Character = ironclad, Wins = 1 });
        }

        // 各角色最高进阶 10；记一局已打完，零局数的那批分支不触发。
        progress.MaxMultiplayerAscension = 10;
        foreach (CharacterModel character in ModelDb.AllCharacters)
        {
            progress.GetOrCreateCharacterStats(character.Id).MaxAscension = 10;
        }
        progress.GetOrCreateCharacterStats(ironclad).TotalWins = 1;
        return progress;
    }

    // 教学和弹窗键从副本里读：教学界面的各个类型各声明一个编号常量，另有联机提示弹窗的一个。按序数排序后写进档案。
    private static string[] TutorialKeys()
    {
        List<string> keys = [NMultiplayerWarningPopup.ftueId];
        foreach (Type type in typeof(NAcceptTutorialsFtue).Assembly.GetTypes())
        {
            if (type.Namespace == typeof(NAcceptTutorialsFtue).Namespace
                && type.GetField(nameof(NAcceptTutorialsFtue.id), BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly) is { IsLiteral: true } field)
            {
                keys.Add((string)field.GetRawConstantValue()!);
            }
        }
        keys.Sort(StringComparer.Ordinal);
        return [.. keys];
    }

    // 游戏的序列化器按所在系统换行。档案的哈希是按实机在 Windows 上写出的字节定的，所以这里统一成 CRLF。
    private static string Serialize<T>(T save)
        where T : ISaveSchema
    {
        return JsonSerializationUtility.ToJson(save).ReplaceLineEndings("\r\n");
    }
}
