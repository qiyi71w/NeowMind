using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Rewards;
using MegaCrit.Sts2.Core.Entities.TreasureRelicPicking;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Extensions;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.TestSupport;
using NeowMind.Host.Engine;
using NeowMind.Host.Game;
using NeowMind.Host.Observation;
using NeowMind.Protocol;

namespace NeowMind.Host.Session;

/// <summary>一局的动作从哪里来：连接另一头的客户端、一份对局记录，或者一份对拍记录。</summary>
internal interface IDecisionSource
{
    /// <summary>为一帧选一个候选动作。</summary>
    /// <param name="step">这一帧的步序。</param>
    /// <param name="frame">装好的帧。</param>
    /// <param name="keptCandidates">帧里第 i 个候选动作在截断前列表里的下标。</param>
    /// <param name="point">这一步的决策点（截断前的候选动作和它们的绑定）。</param>
    /// <returns>所选候选动作在截断前列表里的下标。</returns>
    int Choose(int step, ReadOnlySpan<byte> frame, IReadOnlyList<int> keptCandidates, DecisionPoint point);

    /// <summary>截断前只有一个候选动作、由宿主自己走的步。它不发给客户端；对拍重走拿记录里的输入核对它。</summary>
    void Auto(int step, ReadOnlySpan<byte> frame, DecisionPoint point)
    {
    }

    /// <summary>
    /// Crystal Sphere 小游戏里下一次点哪一格。训练和评测由写死的规则代打（<see cref="CrystalSphereRule" />），不问客户端；
    /// 对拍重走照记录里玩家的换工具和点击。
    /// </summary>
    /// <param name="step">这一次点击的步序。</param>
    CrystalSphereMove CrystalSphere(int step, CrystalSphereMinigame game) => CrystalSphereRule.Next(game);

    /// <summary>这一局停下了（结局已定或出了错）：之后游戏里发生的事不算这一局的。可能被调用不止一次。</summary>
    void Stopped()
    {
    }
}

/// <summary>一局打完的结果。</summary>
/// <param name="Outcome">结局；记录的哈希由调用方在写盘之后填。</param>
/// <param name="Record">对局记录的字节。</param>
/// <param name="Lockstep">要了的话：每一步之前整个游戏状态的摘要，一步一行。对拍用，不公开。</param>
internal sealed record RunResult(Outcome Outcome, byte[] Record, byte[]? Lockstep);

/// <summary>
/// 打一局：开局，在每个决策点编码、取一个动作、交给游戏执行，直到结局（通关、死亡或到了步数上限）。
/// 整局照原版走：三幕、换幕、每幕的 Boss，进阶 10 最后一幕的第二个 Boss。
/// 游戏打开奖励界面、整包选牌的界面和 Crystal Sphere 小游戏时（见 <see cref="ScreenStandIns" />），也由这一局替玩家回答；
/// 原版由界面调的规则入口（战斗之后给奖励、"继续"、换幕、开宝箱、休息点选项、买东西）照界面调它们的先后在这里调。
/// </summary>
internal sealed class RunSession : IPlayerAtScreens
{
    private readonly GameRuntime _runtime;
    private readonly MainLoop _loop;
    private readonly Vocabulary _vocabulary;
    private readonly ObservationEncoder _encoder;
    private readonly FrameAssembler _assembler;
    private readonly DecisionPoint _point = new();
    private readonly byte[] _frame;
    private readonly List<Fact> _facts = [];
    private readonly Selector _selector;

    private RunState _run = null!;
    private Player _me = null!;
    private IDecisionSource _source = null!;
    // 计步的局里给：每个模拟步执行之前登记、完成之后记下（见 StepMeter）。不计步的局是 null。
    private StepMeter? _meter;
    private RunRecord _record = null!;
    private StringBuilder? _lockstep;
    private Outcome? _outcome;
    private HostFailure? _failure;
    // 一局开了局、还没打完：这期间宿主出错停下时，这一局留一份半截对局记录。
    private bool _playing;
    private ulong _runId;
    private int _stepLimit;
    private int _steps;
    private int _clientDecisions;
    private int _autoStepsSinceLastFrame;
    private int _overflowFrames;
    private int _maxEntities;
    private int _maxCandidates;
    private int _lastFloor;
    private int _turnWhenEnded;
    private uint _checksumBeforeEncoding;
    private bool _awaitingNextTurn;
    private IDisposable? _cardRewardScope;
    // 停下之后游戏里还在等回答的调用都等在这上面，永远不完成（见 DecideInside）。每局换一个。
    private TaskCompletionSource _unanswered = new();
    private bool _combatEnded;
    // 这场战斗以战败结束：游戏只发了"战斗结束"，之前没发"打赢"（见 OnCombatEnded）。
    private bool _combatLost;
    // 打赢了、还没给房间结束奖励的战斗房间（原版战斗界面在打赢之后才给）。
    private CombatRoom? _wonRoom;
    // 打赢了最终 Boss：游戏判定的通关。
    private bool _victory;
    // 打赢最终 Boss 之后接着走到游戏宣布通关（只有对拍重走要，见 Play 的 finishRun）。
    private bool _finishRun;
    // 打赢最终 Boss 那一刻查不到词表编号的次数（只在 finishRun 时记）。之后的终局事件（TheArchitect 的对白选项）不在词表里：
    // 训练和评测走不到这一段，帧里记作未知，不算启动时的枚举漏了东西。
    private int? _unknownLookupsAtVictory;
    private bool _reachedFinalBoss;
    // 玩家已经从当前房间"继续"了，下一步在地图上选点。进出房间时清掉。
    private bool _roomDone;
    // 这个休息点已经成功做过一项：之后可以离开。
    private bool _restChosen;
    private TreasureStage _treasure;
    private readonly int[] _elitesFought = new int[Outcome.ActSlots];
    private readonly int[] _elitesWon = new int[Outcome.ActSlots];
    private int _crystalSphereEncounters;
    private int _crystalSphereCurses;
    private RoomStates? _roomStates;
    // 房间栈里各房间的种类（进房间时压入、退出时弹出），房间状态摘要里写退出的是哪一种。
    private readonly List<RoomType> _rooms = [];
    // 这一步的观测是怎么编出来的：置换检查要在改过隐藏状态之后照样再编一次。
    private Action<DecisionPoint> _encode = static _ => { };
    private DecisionPoint? _probePoint;
    private FrameAssembler? _probeAssembler;
    private byte[]? _probeFrame;

    /// <summary>给了就往这里写一局的走向：进了哪种房间、每一步的场合和所选动作。只给核对和统计用，不进对局记录。</summary>
    public TextWriter? Trace { get; set; }

    /// <summary>
    /// 只给置换检查（<c>check-permutation</c>）：给了就在每个决策点打乱抽牌堆、改写全部随机流之后再编一次观测，
    /// 帧必须逐字节相同；之后把隐藏状态原样放回再执行动作。
    /// </summary>
    internal HiddenStatePerturbation? Permutation { get; set; }

    public RunSession(GameRuntime runtime, Vocabulary vocabulary, CardLevels cardLevels, int entityLimit, int candidateLimit)
    {
        _runtime = runtime;
        _loop = runtime.Loop;
        _vocabulary = vocabulary;
        _encoder = new ObservationEncoder(vocabulary, cardLevels);
        _assembler = new FrameAssembler(entityLimit, candidateLimit);
        _frame = new byte[_assembler.StepBytes];
        _selector = new Selector(this);
    }

    /// <summary>这一局的局面和本地玩家。开局之后有效。</summary>
    internal RunState CurrentRun => _run;

    internal Player Me => _me;

    /// <param name="header">写进对局记录开头的身份和参数。</param>
    /// <param name="character">角色。</param>
    /// <param name="runId">客户端给这一局起的编号。</param>
    /// <param name="source">动作从哪里来。</param>
    /// <param name="expectedRecord">重走时给：原记录的各行。</param>
    /// <param name="lockstep">要不要记每一步的整状态摘要。</param>
    /// <param name="roomStates">给了就往里面写每个房间结束时的状态摘要（重走时它带着原来那份，逐行核对）。</param>
    /// <param name="arrange">只给核对用（<see cref="ScenarioChecks" />、<see cref="PermutationCheck" />）：开局之后、第一个决策点之前布置局面。serve、replay、lockstep 不给。</param>
    /// <param name="meter">计步的局里给：这一局每个模拟步的额度和完成记录。</param>
    /// <param name="finishRun">
    /// 只给对拍重走（lockstep）：打赢最终 Boss 之后不就此结束，照原版接着走那场战斗的终结奖励、最后那个事件，
    /// 直到游戏宣布通关才以通关结束，实机记录里玩家在这一段的输入也照记录走。之后的每一步照常计步。其余入口不给，打赢最终 Boss 就结束。
    /// </param>
    /// <param name="expectedEndsEarly">重走的原记录是半截的（见 <see cref="RunRecord" />）。</param>
    public RunResult Play(
        RunHeader header,
        CharacterModel character,
        ulong runId,
        IDecisionSource source,
        string[]? expectedRecord,
        bool lockstep,
        RoomStates? roomStates = null,
        Action<RunSession>? arrange = null,
        StepMeter? meter = null,
        bool finishRun = false,
        bool expectedEndsEarly = false)
    {
        _source = source;
        _meter = meter;
        _record = new RunRecord(header, expectedRecord, expectedEndsEarly);
        // 开局成功之前不算在一局当中：开局请求被拒（例如超出档案允许的进阶）时不写半截对局记录。
        _playing = false;
        _lockstep = lockstep ? new StringBuilder() : null;
        _roomStates = roomStates;
        _outcome = null;
        _failure = null;
        _unanswered = new TaskCompletionSource();
        _runId = runId;
        _stepLimit = header.StepLimit;
        _steps = 0;
        _clientDecisions = 0;
        _autoStepsSinceLastFrame = 0;
        _overflowFrames = 0;
        _maxEntities = 0;
        _maxCandidates = 0;
        _lastFloor = 0;
        _awaitingNextTurn = false;
        _combatEnded = false;
        _combatLost = false;
        _wonRoom = null;
        _victory = false;
        _finishRun = finishRun;
        _unknownLookupsAtVictory = null;
        _reachedFinalBoss = false;
        _roomDone = false;
        _restChosen = false;
        _treasure = TreasureStage.Closed;
        Array.Clear(_elitesFought);
        Array.Clear(_elitesWon);
        _crystalSphereEncounters = 0;
        _crystalSphereCurses = 0;
        _facts.Clear();
        _rooms.Clear();

        // 每局开局前把档案换回固定档案：上一局对它的改写和留下的局内存档不带进这一局。
        _runtime.ReloadProfile();
        RunManager manager = RunManager.Instance;
        CombatManager.Instance.CombatEnded += OnCombatEnded;
        CombatManager.Instance.CombatSetUp += OnCombatSetUp;
        CombatManager.Instance.CombatWon += OnCombatWon;
        TreasureRoomRelicSynchronizer? treasure = null;
        // 停下之后，游戏里已经打开、还在等玩家的界面（例如没领完的奖励）要由这一局给现成的答案才能结束，所以收尾完才撤下。
        ScreenStandIns.Current = this;
        try
        {
            (_run, _me) = RunStarter.Start(_loop, header.Seed, header.Ascension, character);
            _playing = true;
            // 开局的 Neow 房间在这之前就进了；之后进出房间都从这里知道。
            _rooms.Add(_run.CurrentRoom!.RoomType);
            manager.RoomEntered += OnRoomEntered;
            manager.RoomExited += OnRoomExited;
            treasure = manager.TreasureRoomRelicSynchronizer;
            treasure.RelicsAwarded += OnRelicsAwarded;
            // 登记成"本地玩家的选择器"：游戏走的是实机上本地玩家选牌的那一支（领选择编号、通知选择开始和结束），
            // 只是不建界面、改问这里。登记成另一种选择器时游戏整个跳过这些步骤，选择编号就与实机不同了。
            using (CardSelectCmd.UseSelector(_selector, localOnly: true))
            {
                arrange?.Invoke(this);
                Drive();
                // 结局定下的那一刻还可能记下故障（例如结局那一行走向写不进去）：有故障就不报结局。
                ThrowIfFailed();
            }
        }
        finally
        {
            _source.Stopped();
            CombatManager.Instance.CombatEnded -= OnCombatEnded;
            CombatManager.Instance.CombatSetUp -= OnCombatSetUp;
            CombatManager.Instance.CombatWon -= OnCombatWon;
            manager.RoomEntered -= OnRoomEntered;
            manager.RoomExited -= OnRoomExited;
            if (treasure != null)
            {
                treasure.RelicsAwarded -= OnRelicsAwarded;
            }
            _encoder.StopWatching();
            if (manager.IsInProgress)
            {
                manager.CleanUp();
            }
            _loop.Drain();
            ScreenStandIns.Current = null;
        }
        _runtime.ThrowIfGameLoggedErrors("收尾");
        int unknownLookups = _unknownLookupsAtVictory ?? _vocabulary.UnknownLookups;
        if (unknownLookups > 0)
        {
            throw new HostFailure(
                ExitCode.Unexpected,
                $"这一局里有 {unknownLookups} 次查不到词表编号，第一个是 {_vocabulary.FirstUnknown}：启动时的枚举漏了东西。");
        }

        Outcome outcome = _outcome!;
        _record.Outcome(outcome);
        RunResult result = new(outcome, _record.ToBytes(), _lockstep == null ? null : Encoding.ASCII.GetBytes(_lockstep.ToString()));
        _playing = false;
        return result;
    }

    /// <summary>
    /// 宿主在一局当中出错、要停下时：这一局的半截对局记录（到停下为止写下的各行，末尾一行是退出码和错误信息）。
    /// 不在一局当中（还没开局，或者上一局已经打完）时是 null。
    /// </summary>
    public byte[]? PartialRecord(ExitCode code, string message) => _playing ? _record.ToPartialBytes(code, message) : null;

    /// <summary>这一局到现在走过的模拟步数。</summary>
    public int Steps => _steps;

    /// <summary>重走时：原记录的各行是不是都已核对过（半截记录重走到了记录的故障点）。</summary>
    public bool RecordChecked => _record.ExpectedAllChecked;

    private void Drive()
    {
        while (true)
        {
            Settle();
            // 游戏回到了等玩家操作的状态，或者这一局已经停下：上一个动作要么完成了，要么（停下时）早已记过。
            _meter?.Complete();
            if (_outcome != null)
            {
                return;
            }
            if (_finishRun && _victory && _run.CurrentRoom is { IsVictoryRoom: true } && _run.IsGameOver)
            {
                // 游戏宣布通关（RunManager.WinRun）时记下这一局的结局，再让全部玩家死去。
                End(EndReason.Victory);
                return;
            }
            // 原版在全体玩家死亡的那一刻（CreatureCmd.Kill 的实机分支）就结束这一局。宿主留着它的测试分支，同一个动作接着结算，
            // 致命效果加最大生命时会把玩家的生命加回正数；游戏照样把这场战斗记为战败。所以战败也按死亡结束，不只看生命。
            if (_me.Creature.IsDead || _combatLost)
            {
                End(EndReason.Death);
                return;
            }
            if (_victory && !_finishRun)
            {
                // 打赢了最终 Boss。原版之后只剩这场战斗的奖励和最后那个事件（几句对白，然后游戏宣布通关），都不改结局。
                End(EndReason.Victory);
                return;
            }
            if (_wonRoom is { } won)
            {
                _wonRoom = null;
                FinishCombat(won);
                continue;
            }
            if (!EncodeNextDecision())
            {
                continue;
            }

            Binding binding = Decide(_point);
            ThrowIfFailed();
            if (_outcome != null)
            {
                return;
            }
            Apply(binding);
        }
    }

    /// <summary>
    /// 按当前房间编出下一个决策点。玩家在这里只能点"继续"或者打开宝箱的时候不算决策：照原版界面调的入口直接调，
    /// 返回 false，回到循环开头等游戏空下来。
    /// </summary>
    private bool EncodeNextDecision()
    {
        AbstractRoom? room = _run.CurrentRoom;
        if (_roomDone)
        {
            EncodeMap();
            return true;
        }
        switch (room)
        {
            case CombatRoom when !_combatEnded:
                Encode(p => _encoder.EncodeCombat(p, _run, _me));
                return true;
            case CombatRoom:
                throw new HostFailure(ExitCode.Unexpected, "战斗结束了，房间结束的奖励却没有走完。");
            case EventRoom when RunManager.Instance.EventSynchronizer.GetLocalEvent() is { IsFinished: false } gameEvent:
                Encode(p => _encoder.EncodeEvent(p, _run, _me, gameEvent));
                return true;
            case EventRoom or MapRoom:
                EncodeMap();
                return true;
            case RestSiteRoom rest when rest.Options.Count > 0:
                bool canLeave = _restChosen;
                Encode(p => _encoder.EncodeRestSite(p, _run, _me, rest.Options, canLeave));
                return true;
            case RestSiteRoom:
                // 选项都用掉了：原版界面上只剩"继续"，它只打开地图。
                EncodeMap();
                return true;
            case MerchantRoom shop:
                Encode(p => _encoder.EncodeShop(p, _run, _me, shop.GetLocalInventory()));
                return true;
            case TreasureRoom:
                return EncodeTreasure();
            default:
                throw new HostFailure(ExitCode.Unexpected, $"停在了没料到的房间：{room?.GetType().Name ?? "没有房间"}。");
        }
    }

    // 可走的点在编法里求：置换检查改过隐藏状态之后再编一次时，它也照改过的状态重求。
    private void EncodeMap() => Encode(p => _encoder.EncodeMap(p, _run, _me, TravelablePoints(_run)));

    /// <summary>编这一步的观测，并记下编法，置换检查要照样再编一次。</summary>
    private void Encode(Action<DecisionPoint> encode)
    {
        BeforeEncoding();
        _encode = encode;
        encode(_point);
    }

    // 宝箱房间按原版界面的先后：玩家点箱子打开（打开之前"继续"按钮不亮），游戏给普通奖励和额外奖励；
    // 然后在箱里的遗物里拿一件或者跳过；拿了之后只剩"继续"。箱子是空的时候开完就只剩"继续"。
    // 箱里的遗物进房时就生成了，打开之前不读。
    private bool EncodeTreasure()
    {
        switch (_treasure)
        {
            case TreasureStage.Closed:
                Encode(p => _encoder.EncodeClosedChest(p, _run, _me));
                return true;
            case TreasureStage.Opened when RunManager.Instance.TreasureRoomRelicSynchronizer.CurrentRelics is { Count: > 0 } relics:
                Encode(p => _encoder.EncodeTreasure(p, _run, _me, relics));
                return true;
            default:
                RunGame(Proceed(), "离开宝箱房间");
                return false;
        }
    }

    private static async Task OpenChest(TreasureRoom room)
    {
        await room.DoNormalRewards();
        await room.DoExtraRewardsIfNeeded();
    }

    // 战斗打赢之后原版战斗界面做的事（NCombatUi.OnCombatWon）：给奖励的遭遇给出房间结束的奖励，不给的直接"继续"。
    private void FinishCombat(CombatRoom room)
    {
        RunGame(room.Encounter.ShouldGiveRewards ? room.OfferRoomEndRewards() : Proceed(), "战斗之后");
    }

    /// <summary>
    /// 玩家在战斗或宝箱之后点"继续"。只有一个房间时原版这个入口只打开地图；事件里打的战斗之后它回到事件，
    /// 回去时退出战斗房间，<see cref="_roomDone" /> 就随之清掉。
    /// </summary>
    private Task Proceed()
    {
        _roomDone = true;
        return RunManager.Instance.ProceedFromTerminalRewardsScreen();
    }

    /// <summary>
    /// 在战斗房间的终结奖励上点"继续"，照原版奖励界面（<c>NRewardsScreen.OnProceedButtonPressed</c>）分两种：
    /// 打完 Boss 而这一幕没有下一个 Boss 时，告诉换幕同步器本地玩家准备好了（游戏排一个换幕的投票动作，人齐了就进下一幕）；
    /// 其余的（包括这一幕还有第二个 Boss 时打完第一个）和别的终结奖励一样打开地图。
    /// </summary>
    private Task ProceedFromRewards()
    {
        ActMap map = _run.Map;
        bool secondBossNext = map.SecondBossMapPoint != null && _run.CurrentMapCoord == map.BossMapPoint.coord;
        if (_run.CurrentRoom is { RoomType: RoomType.Boss } && !secondBossNext)
        {
            RunManager.Instance.ActChangeSynchronizer.SetLocalPlayerReady();
            return Task.CompletedTask;
        }
        return Proceed();
    }

    // 游戏自己记下通关时刻用的同一个条件（CombatManager 打赢一场战斗之后）：最后一幕的 Boss 房，
    // 在这一幕最后一个 Boss 点上（有第二个 Boss 时是第二个）。
    private bool AtFinalBoss(AbstractRoom room)
    {
        ActMap map = _run.Map;
        MapPoint last = map.SecondBossMapPoint ?? map.BossMapPoint;
        return room.RoomType == RoomType.Boss && _run.CurrentActIndex == _run.Acts.Count - 1 && _run.CurrentMapCoord == last.coord;
    }

    // 抽队列，直到游戏在等玩家：动作队列空了、没有正在执行的动作；在战斗房间里还要等到轮到玩家出牌，或者战斗结束。
    // 这一局停下了就不再等（停下时游戏里还在等回答的调用不会再得到回答）。
    internal void Settle()
    {
        RunManager manager = RunManager.Instance;
        CombatManager combat = CombatManager.Instance;
        _loop.RunUntil(
            () => Stopped
                || (manager.ActionQueueSet.IsEmpty
                    && manager.ActionExecutor.CurrentlyRunningAction == null
                    && (_run.CurrentRoom is not CombatRoom || _combatEnded || ReadyForPlay(combat))),
            "游戏回到等玩家操作的状态");
        _awaitingNextTurn = false;
        ThrowIfFailed();
        _runtime.ThrowIfGameLoggedErrors("执行动作");
    }

    private bool ReadyForPlay(CombatManager combat)
    {
        return combat.IsInProgress
            && _me.PlayerCombatState is { Phase: PlayerTurnPhase.Play } fight
            && !combat.PlayerActionsDisabled
            && (!_awaitingNextTurn || fight.TurnNumber != _turnWhenEnded);
    }

    /// <summary>
    /// 对拍重走：记录方在游戏还忙着的时候排进队列的动作（例如上一张牌还在结算时点了下一张），
    /// 宿主在同一个时点照样排进去，不经决策点。
    /// </summary>
    internal void ApplyQueued(Binding binding) => Apply(binding);

    /// <summary>
    /// 对拍重走：实机上点了一项宿主列为拿不成的奖励（药水栏满时点药水奖励）。游戏照样走领奖励的入口，拿不成，什么都不变；
    /// 宿主照样调这个入口，不算一步。游戏真给了就是宿主的候选动作列错了，这一局停下。
    /// </summary>
    internal void SelectRefusedReward(Reward reward)
    {
        Task<bool> selected = RunManager.Instance.RewardsSetSynchronizer.SelectLocalReward(reward);
        RunGame(selected, "领一项拿不成的奖励");
        if (!Stopped && selected.Result)
        {
            throw new HostFailure(ExitCode.Unexpected, $"宿主列为拿不成的奖励，游戏给了：{reward.GetType().Name}。");
        }
    }

    /// <summary>
    /// 对拍重走：实机上点了一件金币不够的商品（原版商品格子不看金币就调购买入口）。游戏照样走购买入口，判为金币不够，
    /// 金币和货架都不变；宿主照样调这个入口，不算一步。游戏真卖了就是宿主的候选动作列错了，这一局停下。
    /// </summary>
    internal void PurchaseRefused(MerchantEntry entry)
    {
        Task<bool> bought = TryPurchase(entry);
        RunGame(bought, "点一件金币不够的商品");
        if (!Stopped && bought.Result)
        {
            throw new HostFailure(ExitCode.Unexpected, $"宿主列为金币不够的商品，游戏卖了：{entry.GetType().Name}。");
        }
    }

    // 原版商品格子：用本地玩家的那份货架调这件商品的购买入口。删牌那一项有它自己的同名入口（不是覆写），原版删牌格子调的是那一个。
    private Task<bool> TryPurchase(MerchantEntry entry)
    {
        MerchantInventory inventory = ((MerchantRoom)_run.CurrentRoom!).GetLocalInventory();
        return entry is MerchantCardRemovalEntry removal ? removal.OnTryPurchaseWrapper(inventory) : entry.OnTryPurchaseWrapper(inventory);
    }

    private void Apply(Binding binding)
    {
        RunManager manager = RunManager.Instance;
        switch (binding.Kind)
        {
            case BindingKind.PlayCard:
                if (!binding.Card!.TryManualPlay(binding.Target))
                {
                    throw new HostFailure(ExitCode.Unexpected, $"游戏拒绝了宿主列为合法的动作：{binding.Label}");
                }
                break;
            case BindingKind.EndTurn:
                _turnWhenEnded = _me.PlayerCombatState!.TurnNumber;
                _awaitingNextTurn = true;
                manager.ActionQueueSynchronizer.RequestEnqueue(new EndPlayerTurnAction(_me, _turnWhenEnded));
                break;
            case BindingKind.UsePotion:
                binding.Potion!.EnqueueManualUse(binding.Target);
                break;
            case BindingKind.DiscardPotion:
                manager.ActionQueueSynchronizer.RequestEnqueue(new DiscardPotionGameAction(_me, (uint)binding.Index, CombatManager.Instance.IsInProgress));
                break;
            case BindingKind.PickEventOption:
                manager.EventSynchronizer.ChooseLocalOption(binding.Index);
                RunGame(manager.EventSynchronizer.AwaitPendingOptionTasks(), "事件选项执行完");
                break;
            case BindingKind.Travel:
                manager.ActionQueueSynchronizer.RequestEnqueue(new VoteForMapCoordAction(
                    _me,
                    new MapLocation(_run.CurrentMapCoord, _run.CurrentActIndex),
                    new MapVote { coord = binding.MapPoint!.coord, mapGenerationCount = manager.MapSelectionSynchronizer.MapGenerationCount }));
                break;
            case BindingKind.PickRestOption:
            {
                // 原版休息点按钮：在房间的选项列表里找到这一项的下标，交给休息点同步器；做成了才能离开。
                RestSiteRoom rest = (RestSiteRoom)_run.CurrentRoom!;
                Task<bool> chosen = manager.RestSiteSynchronizer.ChooseLocalOption(rest.Options.IndexOf(binding.RestOption!));
                RunGame(chosen, "休息点选项执行完");
                if (Stopped)
                {
                    break;
                }
                _restChosen |= chosen.Result;
                break;
            }
            case BindingKind.BuyShopEntry:
                RunGame(TryPurchase(binding.ShopEntry!), "买东西");
                break;
            case BindingKind.OpenChest:
                // 原版宝箱房间点箱子：普通奖励（金币等），再给额外奖励（有遗物加了奖励时出一组奖励）。
                _treasure = TreasureStage.Opened;
                RunGame(OpenChest((TreasureRoom)_run.CurrentRoom!), "打开宝箱");
                break;
            case BindingKind.PickTreasureRelic:
                _treasure = TreasureStage.Picked;
                manager.TreasureRoomRelicSynchronizer.PickRelicLocally(binding.Index);
                break;
            case BindingKind.SkipTreasureRelic:
                // 单人局里原版界面跳过之后紧接着"继续"。
                manager.TreasureRoomRelicSynchronizer.SkipRelicLocally();
                RunGame(Proceed(), "跳过宝箱遗物");
                break;
            case BindingKind.LeaveRoom:
                // 休息点和商店的"继续"按钮只打开地图。
                _roomDone = true;
                break;
            default:
                throw new HostFailure(ExitCode.Unexpected, $"这一种动作不该在这里执行：{binding.Label}");
        }
    }

    // 能走到哪些点：问游戏走地图用的同一个函数。它给不出点时（带着自由移动走到了最后一行或者 Boss 点上，下一行不在网格里），
    // 照地图自己的连线走到子节点（最后一行连着 Boss 点，Boss 点连着第二个 Boss 点）。这一幕还没走过任何点时是地图的起点。
    // 最后按行、列排序（游戏给的集合没有固定顺序）。对拍重走写宿主一侧"地图上能点的点"也用它。
    internal static List<MapPoint> TravelablePoints(RunState run)
    {
        List<MapPoint> points;
        if (run.CurrentMapPoint is not { } current)
        {
            points = [run.Map.StartingMapPoint];
        }
        else
        {
            points = MapTravel.GetTravelablePointsFrom(run, current).ToList();
            if (points.Count == 0)
            {
                points.AddRange(current.Children);
            }
        }
        points.Sort(static (a, b) => a.coord.row != b.coord.row ? a.coord.row.CompareTo(b.coord.row) : a.coord.col.CompareTo(b.coord.col));
        return points;
    }

    /// <summary>
    /// 一步：装帧，截断前只有一个候选动作就自己走，否则问动作来源；记进对局记录。
    /// 选牌、选牌奖励、一组奖励和整包选牌是游戏在自己的一次调用里面等答案的，所以这里出了错不能直接抛：
    /// 记下来，那次调用不再得到回答（见 <see cref="DecideInside" />），由最外层的循环再抛。触到步数上限时同样处理。
    /// 停下之后不执行任何动作，游戏里发生的事不进帧、对局记录和结局。
    /// </summary>
    private Binding Decide(DecisionPoint point)
    {
        if (point.Candidates.Count == 0)
        {
            Fail(new HostFailure(ExitCode.Unexpected, $"决策点没有任何候选动作（场合 {point.Occasion}）。"));
        }
        if (_failure != null || _outcome != null)
        {
            return point.Bindings.Count > 0 ? point.Bindings[0] : default;
        }
        // 游戏来要下一个决策：上一个动作已经完成。
        _meter?.Complete();
        if (_steps >= _stepLimit)
        {
            End(EndReason.StepLimit);
            return point.Bindings[0];
        }

        try
        {
            NoteFloor();
            int step = _steps;
            point.Globals[GlobalField.Step] = step;
            point.Globals[GlobalField.AutoStepsSinceLastFrame] = _autoStepsSinceLastFrame;
            ReadOnlySpan<CandidateDraft> candidates = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(point.Candidates);
            bool overflow = _assembler.Assemble(
                point.Globals,
                System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_facts),
                System.Runtime.InteropServices.CollectionsMarshal.AsSpan(point.Entities),
                candidates,
                _frame);
            Span<byte> frameHash = stackalloc byte[SHA256.HashSizeInBytes];
            SHA256.HashData(_frame, frameHash);
            if (Permutation != null)
            {
                CheckPermutation(step, point.Occasion);
            }
            if (_lockstep != null)
            {
                // 编码要调游戏的预览计算；它只该写预览用的字段，规则状态前后必须一样。
                uint checksum = StateChecksum();
                if (checksum != _checksumBeforeEncoding)
                {
                    throw new HostFailure(ExitCode.Unexpected, $"第 {step} 步编码观测前后游戏的整状态校验和不同：{_checksumBeforeEncoding:x8} 变成了 {checksum:x8}。");
                }
                _lockstep.Append(CultureInfo.InvariantCulture, $"step {step} {checksum:x8}\n");
            }

            bool auto = candidates.Length == 1;
            int chosen = 0;
            if (auto)
            {
                // 额度用完时停在这里，动作之前。
                _meter?.Register(waitForQuota: true);
                _source.Auto(step, _frame, point);
                _autoStepsSinceLastFrame++;
            }
            else
            {
                chosen = _source.Choose(step, _frame, _assembler.KeptCandidates, point);
                _meter?.Register(waitForQuota: false);
                _autoStepsSinceLastFrame = 0;
                _facts.Clear();
                _clientDecisions++;
            }
            _record.Step(step, auto, candidates.Length, chosen, frameHash, point.Bindings[chosen].Label);
            WriteTrace(string.Create(
                CultureInfo.InvariantCulture,
                $"step {step} {_run.CurrentRoom?.RoomType.ToString() ?? "-"} {point.Occasion} {(auto ? "auto" : "choice")} {point.Bindings[chosen].Label}\n"));
            _steps++;
            _overflowFrames += overflow ? 1 : 0;
            _maxEntities = Math.Max(_maxEntities, point.Entities.Count);
            _maxCandidates = Math.Max(_maxCandidates, candidates.Length);
            return point.Bindings[chosen];
        }
        catch (FrameCapacityException e)
        {
            Fail(new HostFailure(
                ExitCode.FrameCapacity,
                $"第 {_steps} 步格式容量不足（截断前 {point.Entities.Count} 条实体记录、{point.Candidates.Count} 个候选动作，上限 {_assembler.EntityLimit} 和 {_assembler.CandidateLimit}）：{e.Message}"));
        }
        catch (HostFailure e)
        {
            Fail(e);
        }
        catch (Exception e) when (e is IOException or System.Net.Sockets.SocketException)
        {
            Fail(new HostFailure(ExitCode.Protocol, $"第 {_steps} 步与客户端的连接出错：{e.Message}"));
        }
        return point.Bindings[0];
    }

    /// <summary>
    /// 置换检查：打乱抽牌堆的顺序、改写全部随机流的状态，照这一步的编法再编一次观测、装帧，帧必须与发出去的逐字节相同。
    /// 隐藏状态在再编之后原样放回，所以之后的动作和整局不受影响（对局记录照样逐行核对）。
    /// </summary>
    private void CheckPermutation(int step, Occasion occasion)
    {
        _probePoint ??= new DecisionPoint();
        _probeAssembler ??= new FrameAssembler(_assembler.EntityLimit, _assembler.CandidateLimit);
        _probeFrame ??= new byte[_frame.Length];
        using (Permutation!.Perturb(_run, _me, step))
        {
            _encode(_probePoint);
        }
        _probePoint.Globals[GlobalField.Step] = step;
        _probePoint.Globals[GlobalField.AutoStepsSinceLastFrame] = _autoStepsSinceLastFrame;
        _probeAssembler.Assemble(
            _probePoint.Globals,
            System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_facts),
            System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_probePoint.Entities),
            System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_probePoint.Candidates),
            _probeFrame);
        int differs = _frame.AsSpan().CommonPrefixLength(_probeFrame) / sizeof(int);
        if (differs * sizeof(int) < _frame.Length)
        {
            int before = System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(_frame.AsSpan(differs * sizeof(int)));
            int after = System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(_probeFrame.AsSpan(differs * sizeof(int)));
            throw new HostFailure(
                ExitCode.PermutationMismatch,
                $"第 {step} 步（场合 {occasion}）打乱抽牌堆、改写随机流之后帧变了：第 {differs} 个整数（{PermutationCheck.DescribeFrameInt(differs, _assembler.EntityLimit)}）从 {before} 变成 {after}。");
        }
        Permutation.Passed(occasion);
    }

    private void Fail(HostFailure failure)
    {
        _failure ??= failure;
        _source.Stopped();
    }

    internal bool Stopped => _failure != null || _outcome != null;

    /// <summary>
    /// 游戏在自己的一次调用里面等的决策。这一局停下了（出错或结局已定）就不回答：那次调用一直等着，
    /// 停下之后游戏不再往下走，也就不执行任何动作。
    /// </summary>
    private async Task<Binding> DecideInside(DecisionPoint point)
    {
        Binding binding = Decide(point);
        if (Stopped)
        {
            await _unanswered.Task;
        }
        return binding;
    }

    // 抽队列直到这个游戏任务结束；这一局停下了就不再等它。
    internal void RunGame(Task task, string waitingFor)
    {
        _loop.RunUntil(() => task.IsCompleted || Stopped, waitingFor);
        if (!Stopped)
        {
            task.GetAwaiter().GetResult();
        }
    }

    // 游戏自己做联机同步校验时用的整状态校验和：生物、各牌堆的顺序、整局和玩家的随机流都在里面
    // （玩家的随机流里游戏自己去掉了奖励和商店两条）。
    private uint StateChecksum()
    {
        return RunManager.Instance.ChecksumTracker.GenerateChecksum(NetFullCombatState.FromRun(_run, null));
    }

    // 走向文件写不进去是宿主自己的输出出了错，不是和客户端之间的协议故障：这一局按宿主出错停下，之后不再写。
    // 写不进去的那几行留在写入器的缓冲里，关掉时还会再写一次、再出同样的错；这里先关掉它，让报出来的是上面这条故障。
    private void WriteTrace(string line)
    {
        if (Trace is not { } trace)
        {
            return;
        }
        try
        {
            trace.Write(line);
        }
        catch (IOException e)
        {
            Trace = null;
            Fail(new HostFailure(ExitCode.Unexpected, $"写不了走向文件：{e.Message}"));
            try
            {
                trace.Dispose();
            }
            catch (IOException)
            {
                // 同一个错：已经记成这一局的故障。
            }
        }
    }

    private void BeforeEncoding()
    {
        if (_lockstep != null)
        {
            _checksumBeforeEncoding = StateChecksum();
        }
    }

    private void End(EndReason reason)
    {
        _source.Stopped();
        NoteFloor();
        WriteTrace(string.Create(CultureInfo.InvariantCulture, $"end {reason} act {_run.CurrentActIndex} floor {_run.TotalFloor}\n"));
        try
        {
            _roomStates?.End(reason, _run, _steps);
        }
        catch (HostFailure failure)
        {
            Fail(failure);
        }
        _outcome = new Outcome
        {
            RunId = _runId,
            EndReason = reason,
            Hp = _me.Creature.CurrentHp,
            MaxHp = _me.Creature.MaxHp,
            Steps = _steps,
            ClientDecisions = _clientDecisions,
            ActIndex = _run.CurrentActIndex,
            TotalFloor = _run.TotalFloor,
            ActFloor = _run.ActFloor,
            EnteredSecondAct = _run.CurrentActIndex >= 1,
            EnteredThirdAct = _run.CurrentActIndex >= 2,
            ReachedFinalBoss = _reachedFinalBoss,
            OverflowFrames = _overflowFrames,
            MaxEntitiesBeforeTruncation = _maxEntities,
            MaxCandidatesBeforeTruncation = _maxCandidates,
            CrystalSphereEncounters = _crystalSphereEncounters,
            CrystalSphereCurses = _crystalSphereCurses,
            ElitesFought = (int[])_elitesFought.Clone(),
            ElitesWon = (int[])_elitesWon.Clone(),
            Facts = _facts.ToArray(),
            RecordSha256 = new byte[SHA256.HashSizeInBytes],
        };
    }

    // 公开奖励事实：到了新的一层。每个决策点之前和一局结束时各查一次，所以最后一步走进的那一层由结局带出去。
    private void NoteFloor()
    {
        if (_run.TotalFloor != _lastFloor)
        {
            _lastFloor = _run.TotalFloor;
            _facts.Add(new Fact(FactKind.EnteredFloor, _run.CurrentActIndex, _lastFloor));
        }
    }

    private void ThrowIfFailed()
    {
        if (_failure != null)
        {
            throw _failure;
        }
    }

    // 打赢时游戏先发 CombatWon（这里记下 _wonRoom，打赢最终 Boss 而不接着走时记下 _victory），同一处再发 CombatEnded；
    // 只发 CombatEnded 的是战败：全体玩家死过一次（CombatManager.LoseCombat）。
    private void OnCombatEnded(CombatRoom room)
    {
        _combatEnded = true;
        _combatLost = _wonRoom == null && !_victory;
    }

    private void OnCombatSetUp(CombatState state)
    {
        _combatEnded = false;
        if (_run.CurrentRoom is CombatRoom { RoomType: RoomType.Elite })
        {
            _elitesFought[ActSlot()]++;
        }
        _encoder.WatchCombat(_me);
    }

    // 打赢 Boss 是一条公开奖励事实。打赢最终 Boss 就是通关，这一局在这里结束（对拍重走时接着走到游戏宣布通关，见 finishRun）；
    // 别的 Boss 之后照原版给奖励，再换幕或者去打第二个 Boss。
    private void OnCombatWon(CombatRoom room)
    {
        if (room.RoomType == RoomType.Elite)
        {
            _elitesWon[ActSlot()]++;
        }
        if (room.RoomType == RoomType.Boss)
        {
            _facts.Add(new Fact(FactKind.DefeatedBoss, _vocabulary.Model(room.Encounter.Id), _run.CurrentActIndex));
            WriteTrace(string.Create(CultureInfo.InvariantCulture, $"boss_won act {_run.CurrentActIndex} {room.Encounter.Id}\n"));
            if (AtFinalBoss(room))
            {
                _victory = true;
                _unknownLookupsAtVictory = _finishRun ? _vocabulary.UnknownLookups : null;
                if (!_finishRun)
                {
                    return;
                }
            }
        }
        _wonRoom = room;
    }

    private int ActSlot() => Math.Min(_run.CurrentActIndex, Outcome.ActSlots - 1);

    private void OnRoomEntered()
    {
        ClearRoomState();
        AbstractRoom room = _run.CurrentRoom!;
        _rooms.Add(room.RoomType);
        _reachedFinalBoss |= AtFinalBoss(room);
        WriteTrace(string.Create(
            CultureInfo.InvariantCulture,
            $"room {room.RoomType} {_run.CurrentMapPoint?.PointType.ToString() ?? "-"} depth {_run.CurrentRoomCount} act {_run.CurrentActIndex} floor {_run.TotalFloor}\n"));
        if (room is MerchantRoom shop && shop.GetLocalInventory().CardRemovalEntry is { } removal)
        {
            removal.PurchaseCompleted += OnCardRemovalPurchased;
        }
    }

    /// <summary>
    /// 商店删牌成功了。原版在 <c>MerchantCardRemovalEntry.OnTryPurchase</c> 里经
    /// <c>NRun.Instance?.MerchantRoom?.Inventory.OnCardRemovalUsed()</c> 由商店界面把删牌服务标成用过；宿主没有那块界面，
    /// 在购买完成时照样调 <c>SetUsed</c>（作者确认过的替身行为，见设计文档）。比原版晚的那一小段里只有购买之后的钩子和货架刷新，都不读这个状态。
    /// </summary>
    private static void OnCardRemovalPurchased(PurchaseStatus status, MerchantEntry entry)
    {
        ((MerchantCardRemovalEntry)entry).SetUsed();
    }

    // 一个房间结束了：记下这一刻的整局状态摘要（游戏已经把它退出房间栈）。核对不上时这一局停下（重走时）。
    // 上一场战斗的"已结束"在这里清掉（下一场战斗摆好时也清）：走进下一个战斗房间、战斗还没摆好时，要等到轮到玩家出牌。
    private void OnRoomExited()
    {
        ClearRoomState();
        _combatEnded = false;
        RoomType exited = _rooms[^1];
        _rooms.RemoveAt(_rooms.Count - 1);
        if (_roomStates == null || Stopped)
        {
            return;
        }
        try
        {
            _roomStates.Room(exited, _run, _steps);
        }
        catch (HostFailure failure)
        {
            Fail(failure);
        }
    }

    // 进出房间时清掉只对当前房间有效的状态。战斗的"已结束"进房间时不清：游戏先摆好战斗、开战，再发进房间的通知，
    // 开战时的效果打死了全部敌人时，战斗在这个通知之前就结束了。
    private void ClearRoomState()
    {
        _roomDone = false;
        _restChosen = false;
        _treasure = TreasureStage.Closed;
    }

    /// <summary>
    /// 宝箱里的遗物发下来了。原版由宝箱界面的遗物栏（<c>NTreasureRoomRelicCollection.AnimateRelicAwards</c>）在动画之后
    /// 给每个拿到遗物的玩家调 <c>RelicCmd.Obtain</c>；宿主没有那块界面，在这里照样调（作者确认过的替身行为，见设计文档）。
    /// 单人局里没有被别人拿走、要放回备用池的遗物。
    /// </summary>
    private void OnRelicsAwarded(List<RelicPickingResult> results)
    {
        foreach (RelicPickingResult result in results)
        {
            if (result.type != RelicPickingResultType.Skipped)
            {
                TaskHelper.RunSafely(RelicCmd.Obtain(result.relic.ToMutable(), result.player!));
            }
        }
    }

    /// <summary>
    /// 游戏把一组奖励交给了奖励界面（实机分支，见 <see cref="ScreenStandIns" />）。游戏不等界面，交出奖励就去等这组奖励领完；
    /// 这里像玩家在界面上那样一次领一项，中间可以用药水、丢药水（药水栏满时先腾出一格才拿得了药水）。每次都等游戏空下来再问。
    /// 不终结的一组领完就关，允许跳过时可以带着没拿的离开；终结的一组（游戏只给战斗房间的奖励这样标）要点"继续"才离开。
    /// </summary>
    void IPlayerAtScreens.RewardsShown(RewardsSet set, bool isTerminal)
    {
        _ = OfferRewards(set, isTerminal);
    }

    private async Task OfferRewards(RewardsSet set, bool terminal)
    {
        RewardsSetSynchronizer synchronizer = RunManager.Instance.RewardsSetSynchronizer;
        try
        {
            while (terminal || !synchronizer.IsRewardsSetCompleted(set))
            {
                await _loop.WhenIdle();
                Encode(p => _encoder.EncodeRewards(p, _run, _me, set, terminal));
                if (Trace != null && !_me.HasOpenPotionSlots && set.Rewards.Any(static reward => reward is PotionReward { SuccessfullySelected: false }))
                {
                    WriteTrace("potion_reward_blocked\n");
                }
                Binding binding = await DecideInside(_point);
                switch (binding.Kind)
                {
                    case BindingKind.TakeReward:
                        // 选牌奖励在测试开关下只问"另一种"选择器（实机上它问奖励界面）。只在领这一项时登记，选择器被问到时就撤掉，
                        // 免得别的选牌也走那一支。
                        _cardRewardScope = binding.Reward is CardReward ? CardSelectCmd.PushSelector(_selector) : null;
                        try
                        {
                            await synchronizer.SelectLocalReward(binding.Reward!);
                        }
                        finally
                        {
                            EndCardRewardScope();
                        }
                        break;
                    case BindingKind.LeaveRewards when terminal:
                        // 没领的留在那里，离开房间时游戏自己把它们记为跳过。
                        await ProceedFromRewards();
                        return;
                    case BindingKind.LeaveRewards:
                        synchronizer.SkipLocalRewardsSet();
                        return;
                    default:
                        Apply(binding);
                        break;
                }
            }
        }
        catch (Exception e)
        {
            // 没有人等这个任务：出了错先记下来，由最外层的循环报出来。停下之后不再回答的那次调用抛出来的不算。
            if (!Stopped)
            {
                Fail(e as HostFailure ?? new HostFailure(ExitCode.Unexpected, $"领奖励时游戏出错：{e}"));
            }
        }
    }

    /// <summary>整包选牌的界面打开了（实机分支）：几包里选一包，和别的决策同一个入口。</summary>
    async Task<int> IPlayerAtScreens.ChooseBundle(IReadOnlyList<IReadOnlyList<CardModel>> bundles)
    {
        await _loop.WhenIdle();
        Encode(p => _encoder.EncodeBundles(p, _run, _me, bundles));
        return (await DecideInside(_point)).Index;
    }

    /// <summary>
    /// Crystal Sphere 小游戏的界面打开了：小游戏等玩家把占卜次数用完。每次点击是一个模拟步，不发给客户端，
    /// 点哪一格由动作来源给（训练和评测是写死的规则）。游戏不等这块界面，等的是小游戏自己结束。
    /// </summary>
    void IPlayerAtScreens.CrystalSphereShown(CrystalSphereMinigame game)
    {
        _crystalSphereEncounters++;
        _ = PlayCrystalSphere(game);
    }

    private async Task PlayCrystalSphere(CrystalSphereMinigame game)
    {
        try
        {
            while (!game.IsFinished)
            {
                await _loop.WhenIdle();
                if (!MinigameStep(game, out CrystalSphereMove move))
                {
                    await _unanswered.Task;
                }
                int cursesBefore = Curses();
                if (game.CrystalSphereTool != move.Tool)
                {
                    game.SetTool(move.Tool);
                }
                await game.CellClicked(game.cells[move.X, move.Y]);
                // 揭开的诅咒当场加进牌组（有遗物挡下时不加）。
                _crystalSphereCurses += Curses() - cursesBefore;
            }
        }
        catch (Exception e)
        {
            if (!Stopped)
            {
                Fail(e as HostFailure ?? new HostFailure(ExitCode.Unexpected, $"Crystal Sphere 小游戏里游戏出错：{e}"));
            }
        }
    }

    private int Curses() => _me.Deck.Cards.Count(static card => card.Type == CardType.Curse);

    /// <summary>
    /// 小游戏里的一次点击：计一个模拟步、写进对局记录。记录这一行的"帧哈希"是点之前看得到的盘面（还剩几次、工具、哪些格子遮着），
    /// 截断前的候选动作个数是格子数，选的是第几格（按 X、再按 Y）。到了步数上限就以触顶结束，不点。
    /// </summary>
    private bool MinigameStep(CrystalSphereMinigame game, out CrystalSphereMove move)
    {
        move = default;
        if (Stopped)
        {
            return false;
        }
        _meter?.Complete();
        if (_steps >= _stepLimit)
        {
            End(EndReason.StepLimit);
            return false;
        }
        try
        {
            _meter?.Register(waitForQuota: true);
            int step = _steps;
            move = _source.CrystalSphere(step, game);
            int height = game.cells.GetLength(1);
            Span<byte> board = stackalloc byte[SHA256.HashSizeInBytes];
            CrystalSphereRule.BoardSha256(game, board);
            _record.MinigameStep(step, game.cells.Length, move.X * height + move.Y, board, move.Label);
            WriteTrace(string.Create(CultureInfo.InvariantCulture, $"step {step} {_run.CurrentRoom?.RoomType.ToString() ?? "-"} CrystalSphere minigame {move.Label}\n"));
            _lockstep?.Append(CultureInfo.InvariantCulture, $"step {step} {StateChecksum():x8}\n");
            _steps++;
            _autoStepsSinceLastFrame++;
            return !Stopped;
        }
        catch (HostFailure failure)
        {
            Fail(failure);
            return false;
        }
    }

    private void EndCardRewardScope()
    {
        _cardRewardScope?.Dispose();
        _cardRewardScope = null;
    }

    /// <summary>宝箱房间走到哪一步：箱子还关着、开了在挑遗物、拿了遗物。</summary>
    private enum TreasureStage
    {
        Closed,
        Opened,
        Picked,
    }

    /// <summary>
    /// 游戏要玩家选牌时问的对象。游戏在测试开关下不建选牌界面，改问登记在这里的选择器；
    /// 宿主把每次询问拆成一步一张的决策，交给和别的决策同一个入口。
    /// </summary>
    private sealed class Selector(RunSession session) : ICardSelector
    {
        public async Task<IEnumerable<CardModel>> GetSelectedCards(IEnumerable<CardModel> options, int minSelect, int maxSelect)
        {
            SelectionRequest request = SelectionProbe.Take();
            List<CardModel> cards = options.ToList();
            // 实机上选牌界面等玩家点，游戏先把手头能做的做完；这里同样等游戏空下来再问。
            await session._loop.WhenIdle();
            // "从几张里选一张"的界面总是按最少 0 张来问；能不能一张都不选由入口的"可跳过"决定。
            if (request.EntryPoint == nameof(CardSelectCmd.FromChooseACardScreen))
            {
                minSelect = Math.Min(1, maxSelect);
            }
            SelectionState selection = new(request, cards, minSelect, maxSelect);
            while (true)
            {
                if (!selection.CanPickMore && !request.RequiresManualConfirmation)
                {
                    break;
                }
                session.Encode(p => session._encoder.EncodeSelection(p, session._run, session._me, selection));
                Binding binding = await session.DecideInside(session._point);
                if (binding.Kind == BindingKind.PickCard)
                {
                    selection.Picked.Add(binding.Card!);
                    continue;
                }
                if (binding.Kind is BindingKind.Skip or BindingKind.Cancel)
                {
                    selection.Picked.Clear();
                }
                break;
            }
            return selection.Picked;
        }

        // 游戏同步地问这一次，没法让它等着：停下之后抛出去，由领奖励的那一层接住，不选任何一项。
        // 选的是不结束这次领取的替代选项（重抽）时，游戏做完它会在同一次领取里再问一次：选择器重新登记上，领完这一项时撤掉。
        // 游戏每次问的都是点开时生成的那一份替代选项；重抽之后界面摆的是游戏重抽时另生成的一份（不再有重抽），给模型的是界面摆的这一份。
        // 界面报的是摆出的第几项，游戏按这个位置取它交给选择器的那一份里的对象（CardReward.OnSelect）：选中的同样按位置交回。
        public CardRewardSelection GetSelectedCardReward(IReadOnlyList<CardCreationResult> options, IReadOnlyList<CardRewardAlternative> alternatives)
        {
            session.EndCardRewardScope();
            IReadOnlyList<CardRewardAlternative> shown = ShownCardRewardAlternatives.For(options);
            session.Encode(p => session._encoder.EncodeCardReward(p, session._run, session._me, options, shown));
            Binding binding = session.Decide(session._point);
            if (session.Stopped)
            {
                throw new OperationCanceledException("这一局已经停下，这次选牌奖励不再回答。");
            }
            if (binding.Kind != BindingKind.PickRewardAlternative)
            {
                return new CardRewardSelection { card = options[binding.Index].Card };
            }
            CardRewardAlternative alternative = alternatives[binding.Index];
            if (alternative.AfterSelected == PostAlternateCardRewardAction.DoNothing)
            {
                session._cardRewardScope = CardSelectCmd.PushSelector(session._selector);
            }
            return new CardRewardSelection { alternative = alternative };
        }
    }
}
