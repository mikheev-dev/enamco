import logging
from collections.abc import Callable

import pytest

from expense_agent.models import NormalizedExpense, RawExpense, RowStatus
from expense_agent.state import BatchState, StateError


def suspicious(state: BatchState) -> None:
    state.mark_suspicious(1, "category is too long")


def batch(size: int = 1) -> BatchState:
    return BatchState([(number, RawExpense(description="x")) for number in range(1, size + 1)])


def new(state: BatchState) -> None:
    pass


def normalized(state: BatchState) -> None:
    state.set_normalized(1, NormalizedExpense())


def approved(state: BatchState) -> None:
    normalized(state)
    state.approve(1)


def rejected(state: BatchState) -> None:
    normalized(state)
    state.reject(1, ["no"])


def failed(state: BatchState) -> None:
    state.fail(1, "broken")


def test_rows_start_new_and_keep_their_numbers():
    state = BatchState([(21, RawExpense()), (22, RawExpense())])

    assert [(row.number, row.status) for row in state.rows] == [
        (21, RowStatus.NEW),
        (22, RowStatus.NEW),
    ]


def test_normalizing_stores_the_expense():
    state = batch()
    expense = NormalizedExpense(description="clean")

    state.set_normalized(1, expense)

    assert state.rows[0].status is RowStatus.NORMALIZED
    assert state.rows[0].expense == expense


def test_rejection_keeps_every_reason():
    state = batch()
    normalized(state)

    state.reject(1, ["first", "second"])

    assert state.rows[0].status is RowStatus.REJECTED
    assert state.rows[0].reasons == ["first", "second"]


@pytest.mark.parametrize(
    ("prepare", "action"),
    [
        (new, lambda s: s.approve(1)),
        (new, lambda s: s.reject(1, ["no"])),
        (normalized, lambda s: s.set_normalized(1, NormalizedExpense())),
        (approved, lambda s: s.reject(1, ["no"])),
        (approved, lambda s: s.record_error(1, "late")),
        (rejected, lambda s: s.approve(1)),
        (rejected, lambda s: s.fail(1, "late")),
        (failed, lambda s: s.set_normalized(1, NormalizedExpense())),
        (failed, lambda s: s.record_error(1, "late")),
        (failed, lambda s: s.mark_suspicious(1, "late")),
        (normalized, lambda s: s.mark_suspicious(1, "late")),
        (suspicious, lambda s: s.mark_suspicious(1, "again")),
        (suspicious, lambda s: s.set_normalized(1, NormalizedExpense())),
        (suspicious, lambda s: s.approve(1)),
        (suspicious, lambda s: s.reject(1, ["no"])),
        (suspicious, lambda s: s.record_error(1, "late")),
        (suspicious, lambda s: s.fail(1, "late")),
    ],
)
def test_illegal_transitions_raise_and_change_nothing(
    prepare: Callable[[BatchState], None], action: Callable[[BatchState], None]
):
    state = batch()
    prepare(state)
    before = (state.rows[0].status, state.rows[0].error_count, state.rows[0].error)

    with pytest.raises(StateError):
        action(state)

    assert (state.rows[0].status, state.rows[0].error_count, state.rows[0].error) == before


def test_unknown_row_number_raises():
    with pytest.raises(StateError):
        batch().approve(99)


def test_third_error_fails_the_row_with_the_last_message():
    state = batch()

    state.record_error(1, "first")
    state.record_error(1, "second")
    assert state.rows[0].status is RowStatus.NEW

    state.record_error(1, "third")

    row = state.rows[0]
    assert (row.status, row.error_count, row.error) == (RowStatus.FAILED, 3, "third")


def test_errors_are_counted_in_total_across_steps():
    state = batch()
    state.record_error(1, "normalize")
    normalized(state)
    state.record_error(1, "validate")
    state.record_error(1, "validate again")

    assert state.rows[0].status is RowStatus.FAILED


def test_fail_is_immediate_and_logs_no_message(caplog: pytest.LogCaptureFixture):
    state = batch()
    normalized(state)

    with caplog.at_level(logging.WARNING):
        state.fail(1, "secret detail")

    assert (state.rows[0].status, state.rows[0].error) == (RowStatus.FAILED, "secret detail")
    assert "Row 1" in caplog.text
    assert "secret detail" not in caplog.text


def test_fail_unfinished_leaves_finished_rows_alone():
    state = batch(4)
    for number in (2, 3, 4):
        state.set_normalized(number, NormalizedExpense())
    state.approve(3)
    state.reject(4, ["no"])

    state.fail_unfinished("turn limit")

    assert [row.status for row in state.rows] == [
        RowStatus.FAILED,
        RowStatus.FAILED,
        RowStatus.APPROVED,
        RowStatus.REJECTED,
    ]
    assert [row.error for row in state.rows] == ["turn limit", "turn limit", "", ""]


def test_counts_include_every_status():
    state = batch(4)
    state.set_normalized(2, NormalizedExpense())
    state.fail(3, "broken")
    state.mark_suspicious(4, "too long")

    assert state.counts() == {
        RowStatus.NEW: 1,
        RowStatus.NORMALIZED: 1,
        RowStatus.APPROVED: 0,
        RowStatus.REJECTED: 0,
        RowStatus.FAILED: 1,
        RowStatus.SUSPICIOUS: 1,
    }


def test_rows_can_be_selected_by_status():
    state = batch(3)
    state.set_normalized(2, NormalizedExpense())

    assert [row.number for row in state.rows_with_status(RowStatus.NEW)] == [1, 3]


def test_all_normalized_once_no_row_is_new():
    state = batch(2)
    state.set_normalized(1, NormalizedExpense())
    assert not state.is_all_normalized()

    state.fail(2, "broken")
    assert state.is_all_normalized()


def test_all_validated_once_every_row_is_final():
    state = batch(3)
    state.set_normalized(1, NormalizedExpense())
    state.set_normalized(2, NormalizedExpense())
    state.fail(3, "broken")
    state.approve(1)
    assert not state.is_all_validated()

    state.reject(2, ["no"])
    assert state.is_all_validated()


def test_marking_suspicious_keeps_the_reason_without_counting_an_error(
    caplog: pytest.LogCaptureFixture,
):
    state = batch()

    with caplog.at_level(logging.WARNING):
        state.mark_suspicious(1, "secret detail")

    row = state.rows[0]
    assert (row.status, row.reasons, row.error_count) == (
        RowStatus.SUSPICIOUS,
        ["secret detail"],
        0,
    )
    assert "Row 1" in caplog.text
    assert "secret detail" not in caplog.text


def test_fail_unfinished_leaves_suspicious_rows_alone():
    state = batch(2)
    state.mark_suspicious(1, "too long")

    state.fail_unfinished("turn limit")

    assert [row.status for row in state.rows] == [RowStatus.SUSPICIOUS, RowStatus.FAILED]


def test_suspicious_rows_count_as_normalized_and_validated():
    state = batch()

    state.mark_suspicious(1, "too long")

    assert state.is_all_normalized()
    assert state.is_all_validated()
