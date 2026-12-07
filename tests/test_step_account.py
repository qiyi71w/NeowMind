"""全局训练计步、训练种子和批位：纯计算，不起进程。对着真宿主的计步验收在 tests/test_real_host_step_accounting.py。"""

import hashlib

import pytest

from neowmind.advantages import NextDecision, RunEnd
from neowmind.batch_slots import BatchSlot
from neowmind.host_protocol import EndReason, Receipt
from neowmind.step_account import AccountingError, AmbiguousStep, LedgerError, LedgerState, StepAccount, read_ledger, write_ledger
from neowmind.training_seeds import TrainingSeeds, stream_seed, training_ascension, training_seed

SEGMENT = 3
A, B = 1 << 32 | 1, 2 << 32 | 1


def account(target: int = 100, completed: int = 0) -> StepAccount:
    result = StepAccount(SEGMENT, target, completed)
    result.open_launch(A)
    result.open_launch(B)
    return result


def ledger(launch: int, run: int, completed: int, *, in_flight: bool = False, granted: int = 0) -> LedgerState:
    registered = completed + int(in_flight)
    return LedgerState(in_flight, SEGMENT, launch, run, completed, registered, granted, registered, completed)


def test_grants_never_let_completed_plus_outstanding_pass_the_target():
    steps = account(target=10, completed=7)
    steps.grant(A, 2)
    assert (steps.completed, steps.outstanding, steps.available) == (7, 2, 1)
    with pytest.raises(ValueError, match="只剩 1 步"):
        steps.grant(B, 2)
    steps.grant(B, 1)
    assert steps.available == 0
    steps.start_run(A, 5)
    assert steps.settle(Receipt(SEGMENT, A, 5, 2)) == 2
    # 完成的步从在途额度挪进已结算的步数，总和不变，仍然发不出新的额度。
    assert (steps.completed, steps.outstanding, steps.available) == (9, 1, 0)


def test_a_receipt_counts_once_however_often_and_wherever_it_arrives():
    steps = account()
    steps.grant(A, 10)
    steps.start_run(A, 1)
    receipt = Receipt(SEGMENT, A, 1, 4)
    assert steps.settle(receipt) == 4
    assert steps.settle(receipt) == 0
    # 同一步从帧和从账本各读到一次：只算一次。更早的回执迟到了也不倒扣。
    assert steps.settle(Receipt(SEGMENT, A, 1, 3)) == 0
    assert steps.settle(Receipt(SEGMENT, A, 1, 6)) == 2
    assert steps.completed == 6


def test_receipts_of_another_segment_an_earlier_run_or_a_closed_launch_add_nothing():
    steps = account()
    steps.grant(A, 10)
    steps.start_run(A, 1)
    steps.settle(Receipt(SEGMENT, A, 1, 3))
    steps.start_run(A, 2)
    assert steps.settle(Receipt(SEGMENT - 1, A, 2, 5)) == 0
    assert steps.settle(Receipt(SEGMENT, A, 1, 9)) == 0
    assert steps.settle(Receipt(SEGMENT, 9 << 32 | 1, 2, 5)) == 0
    steps.close_launch(A, ledger(A, 2, 0))
    assert steps.settle(Receipt(SEGMENT, A, 2, 4)) == 0
    assert steps.completed == 3


def test_a_host_cannot_report_more_steps_than_it_was_granted():
    steps = account()
    steps.grant(A, 2)
    steps.start_run(A, 1)
    with pytest.raises(AccountingError, match="多 1 步"):
        steps.settle(Receipt(SEGMENT, A, 1, 3))


def test_closing_a_launch_settles_its_ledger_and_reclaims_only_unused_quota():
    steps = account(target=20)
    steps.grant(A, 8)
    steps.start_run(A, 1)
    steps.settle(Receipt(SEGMENT, A, 1, 2))
    # 宿主在最后一帧之后又完成了 3 步才退出：凭账本补上这 3 步，剩下 3 步没用的额度收回。
    assert steps.close_launch(A, ledger(A, 1, 5, granted=8)) == (3, 3)
    assert (steps.completed, steps.outstanding, steps.available) == (5, 0, 15)
    # 同一份账本再送来、这次启动再结清一次，都不再加。
    assert steps.settle(ledger(A, 1, 5).receipt) == 0
    assert steps.close_launch(A, ledger(A, 1, 5)) == (0, 0)
    with pytest.raises(ValueError, match="已经结清"):
        steps.grant(A, 1)


def test_a_restarted_host_starts_from_its_own_ledger_and_old_receipts_stay_dead():
    steps = account()
    steps.grant(A, 4)
    steps.start_run(A, 1)
    steps.close_launch(A, ledger(A, 1, 4))
    restarted = 1 << 32 | 2
    steps.open_launch(restarted)
    steps.grant(restarted, 4)
    steps.start_run(restarted, 2)
    assert steps.settle(Receipt(SEGMENT, restarted, 2, 0)) == 0
    assert steps.settle(Receipt(SEGMENT, A, 1, 4)) == 0
    assert steps.completed == 4


def test_a_launch_that_died_with_a_step_in_flight_settles_only_the_steps_its_ledger_confirms():
    steps = account()
    steps.grant(A, 4)
    steps.start_run(A, 1)
    steps.settle(Receipt(SEGMENT, A, 1, 1))
    with pytest.raises(AmbiguousStep, match="第 3 步") as ambiguous:
        steps.close_launch(A, ledger(A, 1, 2, in_flight=True))
    # 账本里记下完成的第 2 步补上了。没法认定的那一步既没算成完成，额度也没收回。
    assert ambiguous.value.settled == 1
    assert (steps.completed, steps.outstanding) == (2, 2)


def test_a_launch_that_died_before_its_first_metered_run_only_returns_quota():
    steps = account()
    steps.grant(A, 4)
    assert steps.close_launch(A, LedgerState(False, 0, 0, 0, 0, 0, 0, 0, 0)) == (0, 4)
    assert (steps.completed, steps.outstanding) == (0, 0)


def test_a_ledger_that_cannot_be_read_is_an_error(tmp_path):
    with pytest.raises(LedgerError, match="读不出来"):
        read_ledger(tmp_path / "gone.ledger")


def test_ledger_file_round_trips_through_the_fixed_layout(tmp_path):
    state = LedgerState(True, SEGMENT, A, 77, 5, 6, 30, 21, 20)
    write_ledger(tmp_path / "a.ledger", state)
    data = (tmp_path / "a.ledger").read_bytes()
    assert len(data) == 64 and data[:4] == b"NWML"
    assert int.from_bytes(data[6:8], "little") == 1
    assert int.from_bytes(data[32:36], "little") == 5
    assert int.from_bytes(data[56:64], "little") == 20
    assert read_ledger(tmp_path / "a.ledger") == state
    assert state.receipt == Receipt(SEGMENT, A, 77, 5, 9)


def test_training_seeds_follow_the_published_rule():
    digest = hashlib.sha256(b"neowmind/training-seed/v1\ncontrol-1\n7").digest()
    alphabet = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    assert training_seed("control-1", 7) == "".join(alphabet[byte % 34] for byte in digest[:12])
    assert training_seed("control-1", 7) != training_seed("control-1", 8)
    assert training_seed("control-1", 7) != training_seed("control-2", 7)
    seeds = TrainingSeeds("control-1", count=7)
    assert seeds.take() == (7, training_seed("control-1", 7), training_ascension(training_seed("control-1", 7)))
    assert seeds.count == 8


def test_ascension_depends_only_on_the_seed_and_one_in_twenty_seeds_play_ascension_0():
    seed = training_seed("control-1", 0)
    value = int.from_bytes(hashlib.sha256(f"neowmind/training-ascension/v1\n{seed}".encode()).digest()[:8], "big")
    assert training_ascension(seed) == (0 if value < 2**64 // 20 else 10)
    # 两遍用同一个种子时进阶相同；20,000 个种子里进阶 0 的份额在 5% 上下（二项分布的 4 个标准差以内）。
    ascensions = [training_ascension(training_seed("share", index)) for index in range(20_000)]
    assert set(ascensions) == {0, 10}
    assert abs(ascensions.count(0) - 1_000) < 4 * (20_000 * 0.05 * 0.95) ** 0.5


def test_each_random_number_start_of_a_stream_has_its_own_fixed_string():
    # 公布的规则算出来的数：SHA-256 的前 8 个字节按大端读成整数，右移一位。
    assert stream_seed("neowmind/network-init/v1", "control-1") == 0xABABA335485D8122 >> 1 == 6185080125372940433
    assert stream_seed("neowmind/learner-shuffle/v1", "control-1") == 2201074906817471811
    assert stream_seed("neowmind/sampler-action/v1", "control-1") == 5747059472173548226
    assert stream_seed("neowmind/network-init/v1", "control-1") != stream_seed("neowmind/network-init/v1", "control-2")


STEP_BYTES = 16


def payload(tag: int) -> bytes:
    return bytes([tag]) * STEP_BYTES


def test_batch_slot_hands_each_host_its_rows_in_order_with_what_the_boundary_needs():
    slot = BatchSlot.create(f"neowmind-test-{id(object())}", rows=5, hosts=3, step_bytes=STEP_BYTES)
    try:
        slot.clear()
        values = tuple(float(index) for index in range(8))
        slot.append(payload(1), 2, 1, -0.5, values, (), None)
        slot.append(payload(2), 0, 0, -0.25, values, ((1, 0, 3), (2, 400, 0)), None)
        slot.append(payload(3), 2, 3, -1.5, values, ((1, 1, 18),), RunEnd(EndReason.STEP_LIMIT, 12, 80))
        slot.append(payload(4), 2, 0, -2.0, values, (), None)
        slot.append(payload(5), 0, 1, -0.75, values, (), RunEnd(EndReason.VICTORY, 40, 90))
        assert slot.full
        slot.set_host(0, claimed=3, next_decision=None)
        slot.set_host(2, claimed=0, next_decision=NextDecision(payload(9), tuple(-value for value in values)))

        first, second = slot.segments(5)

        assert [bytes(decision.payload) for decision in first.decisions] == [payload(2), payload(5)]
        assert (first.claimed, first.next_decision) == (3, None)
        assert first.decisions[0].facts == ((1, 0, 3), (2, 400, 0))
        assert first.decisions[1].end == RunEnd(EndReason.VICTORY, 40, 90)
        assert [bytes(decision.payload) for decision in second.decisions] == [payload(1), payload(3), payload(4)]
        assert [(decision.action, decision.log_prob) for decision in second.decisions] == [(1, -0.5), (3, -1.5), (0, -2.0)]
        assert second.decisions[1].end == RunEnd(EndReason.STEP_LIMIT, 12, 80) and second.decisions[1].facts == ((1, 1, 18),)
        assert second.decisions[0].values == values
        assert bytes(second.next_decision.payload) == payload(9) and second.next_decision.values[1] == -1.0
        del first, second
    finally:
        slot.close(unlink=True)


def test_batch_slot_drops_rows_and_keeps_the_rest_in_order():
    slot = BatchSlot.create(f"neowmind-test-{id(object())}", rows=6, hosts=2, step_bytes=STEP_BYTES)
    try:
        slot.clear()
        for tag, host in enumerate((0, 1, 1, 0, 1), start=1):
            slot.append(payload(tag), host, tag, -float(tag), (0.0,) * 8, (), None)
        slot.remove([True, True, False, True, False])
        assert slot.count == 3 and [slot.host_of(row) for row in range(3)] == [0, 1, 0]
        slot.append(payload(7), 1, 7, -7.0, (0.0,) * 8, (), RunEnd(EndReason.DEATH, 0, 80))
        slot.set_host(0, 0, NextDecision(payload(8), (0.0,) * 8))
        slot.set_host(1, 0, None)
        first, second = slot.segments(slot.count)
        assert [decision.action for decision in first.decisions] == [1, 4]
        assert [decision.action for decision in second.decisions] == [2, 7]
        del first, second
    finally:
        slot.close(unlink=True)
