using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Game.Lobby;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Unlocks;
using NeowMind.Host.Engine;

namespace NeowMind.Host.Game;

/// <summary>
/// 开一局。走角色选择界面用的那个大厅对象：由它按种子定幕、把进阶压到档案允许的最高值、
/// 把所选进阶写回档案，再把结果交给监听者。监听者之后做的事与游戏的单人开局入口相同，
/// 只是没有界面节点和资源加载那几步。
/// </summary>
internal static class RunStarter
{
    public static (RunState Run, Player Me) Start(MainLoop loop, string seed, int ascension, CharacterModel character)
    {
        SaveManager saves = SaveManager.Instance;
        Listener listener = new();
        StartRunLobby lobby = new(GameMode.Standard, new NetSingleplayerGameService(), listener, 1);
        lobby.AddLocalHostPlayer(new UnlockState(saves.Progress), saves.Progress.MaxMultiplayerAscension);
        lobby.SetLocalCharacter(character);
        lobby.SyncAscensionChange(ascension);
        lobby.SetSeed(seed);
        lobby.SetReady(true);
        if (listener.Seed == null || listener.Acts == null)
        {
            throw new HostFailure(ExitCode.GameStalled, "大厅没有开局：所有玩家就绪之后没有收到开局的回调。");
        }
        if (lobby.Ascension != ascension)
        {
            throw new HostFailure(
                ExitCode.Protocol,
                $"进阶 {ascension} 开不了：档案里 {character.Id} 的最高进阶是 {lobby.MaxAscension}，游戏把它改成了 {lobby.Ascension}。");
        }
        if (listener.Seed != seed)
        {
            throw new HostFailure(ExitCode.Protocol, $"种子 {seed} 不是游戏的规范写法，游戏会把它改成 {listener.Seed}。");
        }

        RunManager manager = RunManager.Instance;
        UnlockState unlocks = saves.GenerateUnlockStateFromProgress();
        Player me = Player.CreateForNewRun(lobby.LocalPlayer.character, unlocks, 1UL);
        RunState run = RunState.CreateForNewRun(
            [me],
            listener.Acts.Select(static act => act.ToMutable()).ToList(),
            listener.Modifiers!,
            GameMode.Standard,
            lobby.Ascension,
            listener.Seed);
        manager.SetUpNewSingleplayer(run, shouldSave: true);
        loop.Run(manager.FinalizeStartingRelics(), "RunManager.FinalizeStartingRelics");
        manager.Launch();
        loop.Run(manager.EnterAct(0, doTransition: false), "RunManager.EnterAct");
        return (run, me);
    }

    /// <summary>大厅的回调里只有"开局"有事要做；其余的是给界面刷新用的。</summary>
    private sealed class Listener : IStartRunLobbyListener
    {
        public string? Seed { get; private set; }

        public List<ActModel>? Acts { get; private set; }

        public IReadOnlyList<ModifierModel>? Modifiers { get; private set; }

        public void BeginRun(string seed, List<ActModel> acts, IReadOnlyList<ModifierModel> modifiers)
        {
            Seed = seed;
            Acts = acts;
            Modifiers = modifiers;
        }

        public void PlayerConnected(StartRunLobbyPlayer player)
        {
        }

        public void PlayerChanged(StartRunLobbyPlayer player, bool isRandomCharacterResolution)
        {
        }

        public void AscensionChanged()
        {
        }

        public void SeedChanged()
        {
        }

        public void ModifiersChanged()
        {
        }

        public void MaxAscensionChanged()
        {
        }

        public void RemotePlayerDisconnected(StartRunLobbyPlayer player)
        {
        }

        public void LocalPlayerDisconnected(NetErrorInfo info)
        {
        }
    }
}
