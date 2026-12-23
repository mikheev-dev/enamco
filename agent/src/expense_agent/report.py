"""Collects finished rows and renders the Markdown report described in the task README."""

from collections.abc import Iterable
from datetime import datetime
from decimal import Decimal

from expense_agent.config import MAX_FIELD_LENGTH
from expense_agent.guardrails import CHECKED_FIELDS
from expense_agent.models import ExpenseRow, RawExpense, RowStatus

STATUS_LABELS = {
    RowStatus.APPROVED: "Approved",
    RowStatus.REJECTED: "Rejected",
    RowStatus.FAILED: "Failed",
    RowStatus.SUSPICIOUS: "Suspicious",
}


def escape(text: str) -> str:
    """Keep untrusted text on one line and inside its table cell."""
    one_line = " ".join(text.splitlines())
    return one_line.replace("\\", "\\\\").replace("|", "\\|")


def cell(text: str) -> str:
    return escape(text) or "-"


def money(amount: Decimal) -> str:
    sign = "-" if amount < 0 else ""
    return f"{sign}${abs(amount):.2f}"


def cut(text: str) -> str:
    return text if len(text) <= MAX_FIELD_LENGTH else f"{text[:MAX_FIELD_LENGTH]}\u2026"


def original_values(row: ExpenseRow) -> RawExpense:
    """The source text as it may be shown: suspicious values are not repeated in full."""
    if row.status is not RowStatus.SUSPICIOUS:
        return row.raw
    return row.raw.model_copy(update={name: cut(getattr(row.raw, name)) for name in CHECKED_FIELDS})


def amount_cell(row: ExpenseRow) -> str:
    """The amount as money, or the original text when it could not be read."""
    if row.expense is None or row.expense.amount is None:
        return cell(original_values(row).amount)
    return money(row.expense.amount)


def detail_line(row: ExpenseRow) -> str:
    values = row.expense or original_values(row)
    cells = [
        str(row.number),
        cell(values.date),
        cell(values.description),
        amount_cell(row),
        cell(values.category),
        cell(values.invoice_reference),
        STATUS_LABELS[row.status],
    ]
    return f"| {' | '.join(cells)} |"


def issue_line(row: ExpenseRow) -> str:
    values = row.expense or original_values(row)
    if row.status is RowStatus.FAILED:
        problem = row.error
    else:
        problem = "; ".join(row.reasons) or "rejected without a reason"
    description = escape(values.description) or "(no description)"
    title = f"#{row.number} - {description} ({amount_cell(row)})"
    return f"- **{title}:** {escape(problem)}"


class Report:
    def __init__(self, source_file: str) -> None:
        self._source_file = source_file
        self._rows: list[ExpenseRow] = []

    @property
    def rows(self) -> list[ExpenseRow]:
        return list(self._rows)

    def add(self, rows: Iterable[ExpenseRow]) -> None:
        """Take over a finished batch, all of it or nothing."""
        batch = list(rows)
        for row in batch:
            if row.status not in STATUS_LABELS:
                raise ValueError(f"row {row.number} is not finished: {row.status}")
        self._rows.extend(batch)

    def render(self, processed: datetime) -> str:
        source = escape(self._source_file)
        lines = [
            f"# Expense Report: {source}",
            "",
            f"**Processed:** {processed:%Y-%m-%d %H:%M:%S}",
            f"**Source file:** {source}",
            "",
            *self._summary_lines(),
            "",
            "## Expense Details",
            "",
            "| # | Date | Description | Amount | Category | Invoice | Status |",
            "|---|------|-------------|--------|----------|---------|--------|",
            *map(detail_line, self._rows),
            "",
            "## Issues",
            "",
            *self._issue_lines(),
        ]
        return "\n".join(lines) + "\n"

    def _with_status(self, status: RowStatus) -> list[ExpenseRow]:
        return [row for row in self._rows if row.status is status]

    def _summary_lines(self) -> list[str]:
        approved = self._with_status(RowStatus.APPROVED)
        # Statuses outside the README format get a line only when they occur.
        extra_lines = [
            f"| {STATUS_LABELS[status]} | {len(rows)} |"
            for status in (RowStatus.FAILED, RowStatus.SUSPICIOUS)
            if (rows := self._with_status(status))
        ]
        total = sum(
            (row.expense.amount for row in approved if row.expense and row.expense.amount),
            Decimal(0),
        )
        return [
            "## Summary",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total Expenses | {len(self._rows)} |",
            f"| Approved | {len(approved)} |",
            f"| Rejected | {len(self._with_status(RowStatus.REJECTED))} |",
            *extra_lines,
            f"| Total Approved Amount | {money(total)} |",
        ]

    def _issue_lines(self) -> list[str]:
        if not self._rows:
            return ["No expenses found in this file."]
        issues = [issue_line(row) for row in self._rows if row.status is not RowStatus.APPROVED]
        return issues or ["No issues found. All expenses were approved."]
