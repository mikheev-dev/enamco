"""Row statuses of the current batch. All status changes go through here."""

import logging
from collections import Counter
from collections.abc import Iterable, Sequence

from expense_agent.config import MAX_LOCAL_ERRORS
from expense_agent.models import ExpenseRow, NormalizedExpense, RawExpense, RowStatus

UNFINISHED = (RowStatus.NEW, RowStatus.NORMALIZED)

logger = logging.getLogger(__name__)


class StateError(Exception):
    """A status change that is not allowed."""


class BatchState:
    def __init__(self, rows: Iterable[tuple[int, RawExpense]]) -> None:
        self._rows = {number: ExpenseRow(number=number, raw=raw) for number, raw in rows}

    @property
    def rows(self) -> list[ExpenseRow]:
        return list(self._rows.values())

    def rows_with_status(self, status: RowStatus) -> list[ExpenseRow]:
        return [row for row in self._rows.values() if row.status is status]

    def set_normalized(self, number: int, expense: NormalizedExpense) -> None:
        row = self._row_in(number, RowStatus.NEW)
        row.expense = expense
        row.status = RowStatus.NORMALIZED

    def approve(self, number: int) -> None:
        self._row_in(number, RowStatus.NORMALIZED).status = RowStatus.APPROVED

    def reject(self, number: int, reasons: Sequence[str]) -> None:
        row = self._row_in(number, RowStatus.NORMALIZED)
        row.reasons = list(reasons)
        row.status = RowStatus.REJECTED

    def record_error(self, number: int, message: str) -> None:
        """Count an error that may be retried; the row fails on the last allowed one."""
        row = self._row_in(number, *UNFINISHED)
        row.error_count += 1
        row.error = message
        if row.error_count >= MAX_LOCAL_ERRORS:
            self.fail(number, message)

    def fail(self, number: int, message: str) -> None:
        """Give up on a row at once."""
        row = self._row_in(number, *UNFINISHED)
        row.error = message
        row.status = RowStatus.FAILED
        logger.warning("Row %d failed", number)

    def mark_suspicious(self, number: int, reason: str) -> None:
        """Exclude a row from all further handling, before anything is done with it."""
        row = self._row_in(number, RowStatus.NEW)
        row.reasons = [reason]
        row.status = RowStatus.SUSPICIOUS
        logger.warning("Row %d marked suspicious", number)

    def fail_unfinished(self, message: str) -> None:
        for row in self.rows:
            if row.status in UNFINISHED:
                self.fail(row.number, message)

    def counts(self) -> dict[RowStatus, int]:
        found = Counter(row.status for row in self._rows.values())
        return {status: found[status] for status in RowStatus}

    def is_all_normalized(self) -> bool:
        """No row is still NEW; failed rows count as done."""
        return not self.rows_with_status(RowStatus.NEW)

    def is_all_validated(self) -> bool:
        return all(row.status not in UNFINISHED for row in self._rows.values())

    def _row_in(self, number: int, *allowed: RowStatus) -> ExpenseRow:
        row = self._rows.get(number)
        if row is None:
            raise StateError(f"no row {number} in this batch")
        if row.status not in allowed:
            raise StateError(f"row {number} is {row.status}")
        return row
