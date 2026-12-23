"""The three tools of the agent loop and the order in which they may be used.

Tools take no arguments and answer only with counts and fixed text, so row data never
reaches the model that chooses them.
"""

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from expense_agent.guardrails import check_raw_values
from expense_agent.models import RawExpense, RowStatus
from expense_agent.normalizer import LocalError, Normalizer
from expense_agent.report import Report
from expense_agent.state import BatchState
from expense_agent.validation_client import ApiError, ValidationClient


def definition(name: str, description: str) -> dict[str, object]:
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    return {"name": name, "description": description, "input_schema": schema}


TOOL_DEFINITIONS = [
    definition(
        "normalize_batch",
        "Clean the dates, amounts and categories of the rows that are 'new'. Use it first on "
        "every batch, and again while any row is still 'new'.",
    ),
    definition(
        "validate_batch",
        "Send the 'normalized' rows to the validation API. Use it once no row is 'new', and "
        "again while any row is still 'normalized'.",
    ),
    definition(
        "next_batch",
        "Put this batch into the report and load the next one. Use it once no row is 'new' or "
        "'normalized'.",
    ),
]


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False
    batch_done: bool = False


class ExpenseTools:
    """The work on one file: the current batch and the report that collects finished ones."""

    def __init__(
        self,
        batches: Iterator[Sequence[tuple[int, RawExpense]]],
        report: Report,
        normalizer: Normalizer,
        validator: ValidationClient,
        categories: Sequence[str],
    ) -> None:
        self._batches = batches
        self._report = report
        self._normalizer = normalizer
        self._validator = validator
        self._categories = categories
        self.state: BatchState | None = None
        self._load()

    async def call(self, name: str) -> ToolResult:
        if self.state is None:
            return ToolResult("All batches are finished.", is_error=True)
        match name:
            case "normalize_batch":
                return await self._normalize_batch(self.state)
            case "validate_batch":
                return await self._validate_batch(self.state)
            case "next_batch":
                return self._next_batch(self.state)
        return ToolResult("There is no such tool.", is_error=True)

    def status_counts(self) -> str:
        counts = self.state.counts() if self.state else {}
        return f"Rows by status: {json.dumps(counts)}"

    def finish_batch(self) -> None:
        """Move the current rows, all finished, to the report and read the next ones."""
        self._report.add(self.state.rows)
        self._load()

    def _load(self) -> None:
        rows = next(self._batches, None)
        self.state = None if rows is None else BatchState(rows)

    def _done(self) -> ToolResult:
        return ToolResult(f"Step finished. {self.status_counts()}")

    def _refuse(self, missing: str) -> ToolResult:
        return ToolResult(f"Refused: {missing} {self.status_counts()}", is_error=True)

    async def _normalize_batch(self, state: BatchState) -> ToolResult:
        for row in state.rows_with_status(RowStatus.NEW):
            if reason := check_raw_values(row.raw):
                state.mark_suspicious(row.number, reason)

        if rows := state.rows_with_status(RowStatus.NEW):
            outcomes = await self._normalizer.normalize(rows, self._categories)
            for number, outcome in outcomes.items():
                if isinstance(outcome, LocalError):
                    state.record_error(number, outcome.message)
                else:
                    state.set_normalized(number, outcome)
        return self._done()

    async def _validate_batch(self, state: BatchState) -> ToolResult:
        if not state.is_all_normalized():
            return self._refuse("some rows are not normalized yet.")

        rows = state.rows_with_status(RowStatus.NORMALIZED)
        outcomes = await self._validator.validate_batch([row.expense for row in rows])
        for row, outcome in zip(rows, outcomes, strict=True):
            if isinstance(outcome, ApiError):
                record = state.record_error if outcome.retryable else state.fail
                record(row.number, str(outcome))
            elif outcome.approved:
                state.approve(row.number)
            else:
                state.reject(row.number, outcome.reasons)
        return self._done()

    def _next_batch(self, state: BatchState) -> ToolResult:
        if not state.is_all_normalized():
            return self._refuse("some rows are not normalized yet.")
        if not state.is_all_validated():
            return self._refuse("some rows are not validated yet.")
        self.finish_batch()
        return ToolResult("The batch is finished.", batch_done=True)
