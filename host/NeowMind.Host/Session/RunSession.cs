using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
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
    /// <param name="keptCandidates">帧里第 i 个候选在截断前列表里的下标。</param>
    /// <param name="point">这一步的决策点（截断前的候选和它们的绑定）。</param>
    /// <returns>所选候选在截断前列表里的下标。</returns>
    int Choose(int step, ReadOnlySpan<byte> frame, IReadOnlyList<int> keptCandidates, DecisionPoint point);

    /// <summary>截断前只有一个候选、由宿主自己走的步。它不发给客户端；对拍重走拿记录里的输入核对它。</summary>
    void Auto(int step, ReadOnlySpan<byte> frame, DecisionPoint point)
    {
    }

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
/// 打一局：开局，在每个决策点编码、取一个动作、交给游戏执行，直到结局。
/// 这个宿主构建覆盖到第一场战斗结束：Neow 的选项和它引出的选牌、地图上的第一步、第一场战斗。
/// 游戏打开奖励界面和整包选牌的界面时（见 <see cref="ScreenStandIns" />），也由这一局替玩家回答。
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
    private RunRecord _record = null!;
    private StringBuilder? _lockstep;
    private Outcome? _outcome;
    private HostFailure? _failure;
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
    private bool _combatEnded;
    private bool _traveled;

    public RunSession(GameRuntime runtime, Vocabulary vocabulary, int entityLimit, int candidateLimit)
    {
        _runtime = runtime;
        _loop = runtime.Loop;
        _vocabulary = vocabulary;
        _encoder = new ObservationEncoder(vocabulary);
        _assembler = new FrameAssembler(entityLimit, candidateLimit);
        _frame = new byte[_assembler.StepBytes];
        _selector = new Selector(this);
    }

    /// <param name="header">写进对局记录开头的身份和参数。</param>
    /// <param name="character">角色。</param>
    /// <param name="runId">客户端给这一局起的编号。</param>
    /// <param name="source">动作从哪里来。</param>
    /// <param name="expectedRecord">重走时给：原记录的各行。</param>
    /// <param name="lockstep">要不要记每一步的整状态摘要。</param>
    public RunResult Play(RunHeader header, CharacterModel character, ulong runId, IDecisionSource source, string[]? expectedRecord, bool lockstep)
    {
        _source = source;
        _record = new RunRecord(header, expectedRecord);
        _lockstep = lockstep ? new StringBuilder() : null;
        _outcome = null;
        _failure = null;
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
        _traveled = false;
        _facts.Clear();

        // 每局开局前把档案换回固定档案：上一局对它的改写和留下的局内存档不带进这一局。
        _runtime.ReloadProfile();
        RunManager manager = RunManager.Instance;
        CombatManager.Instance.CombatEnded += OnCombatEnded;
        CombatManager.Instance.CombatSetUp += OnCombatSetUp;
        // 停下之后，游戏里已经打开、还在等玩家的界面（例如没领完的奖励）要由这一局给现成的答案才能结束，所以收尾完才撤下。
        ScreenStandIns.Current = this;
        try
        {
            (_run, _me) = RunStarter.Start(_loop, header.Seed, header.Ascension, character);
            // 登记成"本地玩家的选择器"：游戏走的是实机上本地玩家选牌的那一支（领选择编号、通知选择开始和结束），
            // 只是不建界面、改问这里。登记成另一种选择器时游戏整个跳过这些步骤，选择编号就与实机不同了。
            using (CardSelectCmd.UseSelector(_selector, localOnly: true))
            {
                Drive();
            }
        }
        finally
        {
            _source.Stopped();
            CombatManager.Instance.CombatEnded -= OnCombatEnded;
            CombatManager.Instance.CombatSetUp -= OnCombatSetUp;
            _encoder.StopWatching();
            if (manager.IsInProgress)
            {
                manager.CleanUp();
            }
            _loop.Drain();
            ScreenStandIns.Current = null;
        }
        _runtime.ThrowIfGameLoggedErrors("收尾");
        if (_vocabulary.UnknownLookups > 0)
        {
            throw new HostFailure(
                ExitCode.Unexpected,
                $"这一局里有 {_vocabulary.UnknownLookups} 次查不到词表编号，第一个是 {_vocabulary.FirstUnknown}：启动时的枚举漏了东西。");
        }

        Outcome outcome = _outcome!;
        _record.Outcome(outcome);
        return new RunResult(outcome, _record.ToBytes(), _lockstep == null ? null : Encoding.ASCII.GetBytes(_lockstep.ToString()));
    }

    private void Drive()
    {
        RunManager manager = RunManager.Instance;
        while (true)
        {
            Settle();
            if (_outcome != null)
            {
                return;
            }
            if (_me.Creature.IsDead)
            {
                End(EndReason.Death);
                return;
            }

            AbstractRoom? room = _run.CurrentRoom;
            if (room is CombatRoom)
            {
                if (_combatEnded)
                {
                    End(EndReason.CoverageEnd);
                    return;
                }
                BeforeEncoding();
                _encoder.EncodeCombat(_point, _run, _me);
            }
            else if (_traveled)
            {
                // 地图上的第一步没有走进战斗房间：后面的房间这个宿主构建还不会打。
                End(EndReason.CoverageEnd);
                return;
            }
            else if (room is EventRoom && manager.EventSynchronizer.GetLocalEvent() is { IsFinished: false } gameEvent)
            {
                BeforeEncoding();
                _encoder.EncodeEvent(_point, _run, _me, gameEvent);
            }
            else if (room is EventRoom or MapRoom)
            {
                BeforeEncoding();
                _encoder.EncodeMap(_point, _run, _me, TravelablePoints());
            }
            else
            {
                throw new HostFailure(ExitCode.Unexpected, $"开局之后停在了没料到的房间：{room?.GetType().Name ?? "没有房间"}。");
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

    // 抽队列，直到游戏在等玩家：动作队列空了、没有正在执行的动作；在战斗房间里还要等到轮到玩家出牌，或者战斗结束。
    private void Settle()
    {
        RunManager manager = RunManager.Instance;
        CombatManager combat = CombatManager.Instance;
        _loop.RunUntil(
            () => manager.ActionQueueSet.IsEmpty
                && manager.ActionExecutor.CurrentlyRunningAction == null
                && (_run.CurrentRoom is not CombatRoom || _combatEnded || ReadyForPlay(combat)),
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
                _loop.Run(manager.EventSynchronizer.AwaitPendingOptionTasks(), "事件选项执行完");
                break;
            case BindingKind.Travel:
                _traveled = true;
                manager.ActionQueueSynchronizer.RequestEnqueue(new VoteForMapCoordAction(
                    _me,
                    new MapLocation(_run.CurrentMapCoord, _run.CurrentActIndex),
                    new MapVote { coord = binding.MapPoint!.coord, mapGenerationCount = manager.MapSelectionSynchronizer.MapGenerationCount }));
                break;
            default:
                throw new HostFailure(ExitCode.Unexpected, $"这一种动作不该在这里执行：{binding.Label}");
        }
    }

    // 从当前地图点能走到哪些点：问游戏走地图用的同一个函数，再按行、列排序（它给的集合没有固定顺序）。
    private List<MapPoint> TravelablePoints()
    {
        MapPoint current = _run.CurrentMapPoint ?? throw new HostFailure(ExitCode.Unexpected, "还没有进任何地图点。");
        List<MapPoint> points = MapTravel.GetTravelablePointsFrom(_run, current).ToList();
        points.Sort(static (a, b) => a.coord.row != b.coord.row ? a.coord.row.CompareTo(b.coord.row) : a.coord.col.CompareTo(b.coord.col));
        return points;
    }

    /// <summary>
    /// 一步：装帧，截断前只有一个候选就自己走，否则问动作来源；记进对局记录。
    /// 选牌、选牌奖励、一组奖励和整包选牌是游戏在自己的一次调用里面等答案的，所以这里出了错不能直接抛：
    /// 记下来、给游戏一个现成的答案让那次调用返回，由最外层的循环再抛。触到步数上限时同样处理。
    /// 停下之后游戏里发生的事不进帧、对局记录和结局。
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
                _source.Auto(step, _frame, point);
                _autoStepsSinceLastFrame++;
            }
            else
            {
                chosen = _source.Choose(step, _frame, _assembler.KeptCandidates, point);
                _autoStepsSinceLastFrame = 0;
                _facts.Clear();
                _clientDecisions++;
            }
            _record.Step(step, auto, candidates.Length, chosen, frameHash, point.Bindings[chosen].Label);
            _steps++;
            _overflowFrames += overflow ? 1 : 0;
            _maxEntities = Math.Max(_maxEntities, point.Entities.Count);
            _maxCandidates = Math.Max(_maxCandidates, candidates.Length);
            return point.Bindings[chosen];
        }
        catch (FrameCapacityException e)
        {
            Fail(new HostFailure(ExitCode.FrameCapacity, $"第 {_steps} 步格式容量不足：{e.Message}"));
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

    private void Fail(HostFailure failure)
    {
        _failure ??= failure;
        _source.Stopped();
    }

    // 游戏自己做联机同步校验时用的整状态校验和：生物、各牌堆的顺序、整局和玩家的随机流都在里面
    // （玩家的随机流里游戏自己去掉了奖励和商店两条）。
    private uint StateChecksum()
    {
        return RunManager.Instance.ChecksumTracker.GenerateChecksum(NetFullCombatState.FromRun(_run, null));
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
            ReachedFinalBoss = false,
            OverflowFrames = _overflowFrames,
            MaxEntitiesBeforeTruncation = _maxEntities,
            MaxCandidatesBeforeTruncation = _maxCandidates,
            CrystalSphereEncounters = 0,
            CrystalSphereCurses = 0,
            ElitesFought = new int[Outcome.ActSlots],
            ElitesWon = new int[Outcome.ActSlots],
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

    private void OnCombatEnded(CombatRoom room)
    {
        _combatEnded = true;
    }

    private void OnCombatSetUp(CombatState state)
    {
        _encoder.WatchCombat(_me);
    }

    /// <summary>
    /// 游戏把一组奖励交给了奖励界面（实机分支，见 <see cref="ScreenStandIns" />）。游戏不等界面，交出奖励就去等这组奖励领完；
    /// 这里像玩家在界面上那样一次领一项，领完为止，允许跳过时可以带着没拿的离开。每次都等游戏空下来再问。
    /// 战斗和宝箱之后的奖励在界面上离开时点的是"继续"；这个构建在问到那一组之前就以覆盖终点结束了。
    /// </summary>
    void IPlayerAtScreens.RewardsShown(RewardsSet set)
    {
        _ = OfferRewards(set);
    }

    private async Task OfferRewards(RewardsSet set)
    {
        RewardsSetSynchronizer synchronizer = RunManager.Instance.RewardsSetSynchronizer;
        try
        {
            while (!synchronizer.IsRewardsSetCompleted(set))
            {
                await _loop.WhenIdle();
                BeforeEncoding();
                _encoder.EncodeRewards(_point, _run, _me, set);
                Binding binding = Decide(_point);
                if (binding.Kind != BindingKind.TakeReward || _failure != null || _outcome != null)
                {
                    synchronizer.SkipLocalRewardsSet();
                    return;
                }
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
            }
        }
        catch (Exception e)
        {
            // 没有人等这个任务：游戏在等这组奖励领完。出了错先记下来，再让这组奖励结束，免得游戏一直等；由最外层的循环报出来。
            Fail(e as HostFailure ?? new HostFailure(ExitCode.Unexpected, $"领奖励时游戏出错：{e}"));
            if (!synchronizer.IsRewardsSetCompleted(set))
            {
                synchronizer.SkipLocalRewardsSet();
            }
        }
    }

    /// <summary>整包选牌的界面打开了（实机分支）：几包里选一包，和别的决策同一个入口。</summary>
    async Task<int> IPlayerAtScreens.ChooseBundle(IReadOnlyList<IReadOnlyList<CardModel>> bundles)
    {
        await _loop.WhenIdle();
        BeforeEncoding();
        _encoder.EncodeBundles(_point, _run, _me, bundles);
        return Decide(_point).Index;
    }

    private void EndCardRewardScope()
    {
        _cardRewardScope?.Dispose();
        _cardRewardScope = null;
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
                session.BeforeEncoding();
                session._encoder.EncodeSelection(session._point, session._run, session._me, selection);
                Binding binding = session.Decide(session._point);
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

        public CardRewardSelection GetSelectedCardReward(IReadOnlyList<CardCreationResult> options, IReadOnlyList<CardRewardAlternative> alternatives)
        {
            session.EndCardRewardScope();
            session.BeforeEncoding();
            session._encoder.EncodeCardReward(session._point, session._run, session._me, options, alternatives);
            Binding binding = session.Decide(session._point);
            return binding.Kind == BindingKind.PickRewardAlternative
                ? new CardRewardSelection { alternative = alternatives[binding.Index] }
                : new CardRewardSelection { card = options[binding.Index].Card };
        }
    }
}
