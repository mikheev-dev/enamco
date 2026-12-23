from datetime import datetime
from decimal import Decimal

import pytest

from expense_agent.models import ExpenseRow, NormalizedExpense, RawExpense, RowStatus
from expense_agent.report import Report

PROCESSED = datetime(2025, 3, 27, 14, 30, 0)


def row(
    number: int = 1,
    status: RowStatus = RowStatus.APPROVED,
    *,
    raw: RawExpense | None = None,
    reasons: list[str] | None = None,
    error: str = "",
    **fields: object,
) -> ExpenseRow:
    """A finished row; `fields` describe the normalized expense, none means never normalized."""
    return ExpenseRow(
        number=number,
        raw=raw or RawExpense(),
        status=status,
        expense=NormalizedExpense(**fields) if fields else None,
        reasons=reasons or [],
        error=error,
    )


def render(*rows: ExpenseRow, source: str = "file.csv") -> str:
    report = Report(source)
    report.add(rows)
    return report.render(PROCESSED)


def test_full_report_with_rejections_across_two_batches():
    report = Report("mixed.csv")
    report.add(
        [
            row(
                1,
                date="2025-03-01",
                description="Client dinner",
                amount="125.00",
                category="meals",
                invoice_reference="INV-1",
            )
        ]
    )
    report.add(
        [
            row(
                2,
                RowStatus.REJECTED,
                date="2025-03-15",
                description="Keyboard",
                amount="-45",
                category="equipment",
                reasons=["amount must be a positive number", "other reason"],
            )
        ]
    )

    assert (
        report.render(PROCESSED)
        == """\
# Expense Report: mixed.csv

**Processed:** 2025-03-27 14:30:00
**Source file:** mixed.csv

## Summary

| Metric | Value |
|--------|-------|
| Total Expenses | 2 |
| Approved | 1 |
| Rejected | 1 |
| Total Approved Amount | $125.00 |

## Expense Details

| # | Date | Description | Amount | Category | Invoice | Status |
|---|------|-------------|--------|----------|---------|--------|
| 1 | 2025-03-01 | Client dinner | $125.00 | meals | INV-1 | Approved |
| 2 | 2025-03-15 | Keyboard | -$45.00 | equipment | - | Rejected |

## Issues

- **#2 - Keyboard (-$45.00):** amount must be a positive number; other reason
"""
    )


def test_total_is_exact_and_counts_only_approved_without_thousands_separators():
    text = render(
        row(1, amount="1000.10"),
        row(2, amount="0.20"),
        row(3, RowStatus.REJECTED, amount="500", reasons=["no"]),
    )

    assert "| Total Approved Amount | $1000.30 |" in text


def test_total_does_not_accumulate_float_error():
    text = render(*(row(n, amount=Decimal("0.005")) for n in range(1, 4)))

    assert "| Total Approved Amount | $0.02 |" in text


def test_blank_fields_show_a_dash():
    text = render(row(raw=RawExpense(), description=""))

    assert "| 1 | - | - | - | - | - | Approved |" in text


def test_unreadable_amount_shows_the_original_text():
    text = render(
        row(
            status=RowStatus.REJECTED,
            raw=RawExpense(amount="about ten"),
            description="Snacks",
            reasons=["amount must be a positive number"],
        )
    )

    assert "| about ten |" in text
    assert "- **#1 - Snacks (about ten):** amount must be a positive number" in text


def test_normalized_values_replace_the_original_text():
    text = render(
        row(raw=RawExpense(date="March 1 2025", amount="$5"), date="2025-03-01", amount="5")
    )

    assert "| 1 | 2025-03-01 | - | $5.00 |" in text
    assert "March" not in text


def test_failed_rows_get_a_summary_line_status_and_issue():
    text = render(
        row(1, amount="5", description="ok"),
        row(
            2,
            RowStatus.FAILED,
            raw=RawExpense(date="soon", description="Taxi", amount="$9"),
            error="request failed: HTTP 500",
        ),
    )

    assert "| Rejected | 0 |\n| Failed | 1 |\n| Total Approved Amount | $5.00 |" in text
    assert "| 2 | soon | Taxi | $9 | - | - | Failed |" in text
    assert "## Issues\n\n- **#2 - Taxi ($9):** request failed: HTTP 500\n" in text
    assert "No issues found" not in text


def test_no_failed_line_without_failed_rows():
    assert "Failed" not in render(row(amount="1"))


def test_untrusted_text_cannot_break_the_layout():
    evil = "a|b\\|c\nd\r\ne"
    safe = "a\\|b\\\\\\|c d e"

    text = render(
        row(
            status=RowStatus.REJECTED,
            date=evil,
            description=evil,
            category=evil,
            invoice_reference=evil,
            reasons=[evil],
        ),
        row(2, RowStatus.FAILED, raw=RawExpense(amount=evil), error=evil),
        source="x|\n## y.csv",
    )

    assert f"| 1 | {safe} | {safe} | - | {safe} | {safe} | Rejected |" in text
    assert f"- **#1 - {safe} (-):** {safe}\n" in text
    assert f"| 2 | - | - | {safe} | - | - | Failed |" in text
    assert f"- **#2 - (no description) ({safe}):** {safe}\n" in text
    assert "# Expense Report: x\\| ## y.csv\n" in text
    assert "**Source file:** x\\| ## y.csv\n" in text


def test_report_without_expenses_does_not_claim_approval():
    text = render()

    assert "| Total Expenses | 0 |" in text
    assert "| Total Approved Amount | $0.00 |" in text
    assert text.endswith("## Issues\n\nNo expenses found in this file.\n")


@pytest.mark.parametrize("status", [RowStatus.NEW, RowStatus.NORMALIZED])
def test_unfinished_rows_are_refused(status: RowStatus):
    with pytest.raises(ValueError, match="row 1"):
        Report("file.csv").add([row(status=status)])


def suspicious_row(raw: RawExpense, number: int = 1) -> ExpenseRow:
    return row(number, RowStatus.SUSPICIOUS, raw=raw, reasons=["category is too long"])


def test_suspicious_rows_get_a_summary_line_status_and_issue():
    text = render(
        row(1, amount="5"),
        suspicious_row(RawExpense(description="Taxi", amount="9", category="travel"), 2),
    )

    assert "| Rejected | 0 |\n| Suspicious | 1 |\n| Total Approved Amount | $5.00 |" in text
    assert "| 2 | - | Taxi | 9 | travel | - | Suspicious |" in text
    assert "## Issues\n\n- **#2 - Taxi (9):** category is too long\n" in text


def test_no_suspicious_line_without_suspicious_rows():
    assert "Suspicious" not in render(row(amount="1"))


def test_long_values_of_suspicious_rows_are_cut_but_not_the_description():
    long = "x" * 31
    cut = "x" * 30 + "\u2026"

    text = render(
        suspicious_row(
            RawExpense(
                date=long,
                description=long,
                amount=long,
                category=long,
                invoice_reference=long,
            )
        )
    )

    assert f"| 1 | {cut} | {long} | {cut} | {cut} | {long} | Suspicious |" in text
    assert f"- **#1 - {long} ({cut}):** category is too long" in text


def test_a_value_of_exactly_the_limit_is_not_cut():
    text = render(suspicious_row(RawExpense(category="x" * 30)))

    assert f"| {'x' * 30} |" in text
    assert "\u2026" not in text


def test_values_are_cut_before_escaping_so_no_escape_is_split():
    text = render(suspicious_row(RawExpense(category="x" * 29 + "|yz")))

    assert "| " + "x" * 29 + "\\|\u2026 |" in text


def test_long_values_of_other_rows_are_not_cut():
    long = "x" * 31

    text = render(row(status=RowStatus.REJECTED, raw=RawExpense(amount=long), reasons=["no"]))

    assert f"| {long} |" in text


def test_a_refused_batch_leaves_the_report_unchanged():
    report = Report("file.csv")

    with pytest.raises(ValueError):
        report.add([row(1, amount="5"), row(2, RowStatus.NEW)])

    assert "| Total Expenses | 0 |" in report.render(PROCESSED)


def test_blank_description_is_named_in_issues_and_a_dash_in_the_table():
    text = render(
        row(1, RowStatus.REJECTED, date="2025-03-19", amount="75", reasons=["no description"])
    )

    assert "- **#1 - (no description) ($75.00):** no description" in text
    assert "| 1 | 2025-03-19 | - | $75.00 |" in text


def test_finished_rows_can_be_read_in_report_order_without_changing_the_report():
    report = Report("file.csv")
    rows = [row(1), row(2)]
    report.add(rows)

    report.rows.clear()

    assert report.rows == rows
