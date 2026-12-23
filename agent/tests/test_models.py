from decimal import Decimal

import pytest
from pydantic import ValidationError

from expense_agent.models import ExpenseRow, NormalizedExpense, RawExpense, RowStatus


def test_raw_expense_fields_default_to_blank_strings():
    raw = RawExpense()

    assert (raw.date, raw.description, raw.amount, raw.category, raw.invoice_reference) == ("",) * 5


def test_normalized_amount_is_an_exact_decimal():
    expense = NormalizedExpense(amount="0.10")

    assert expense.amount == Decimal("0.10")


def test_normalized_amount_may_be_missing():
    assert NormalizedExpense().amount is None


@pytest.mark.parametrize("amount", ["NaN", "Infinity"])
def test_normalized_amount_must_be_finite(amount: str):
    with pytest.raises(ValidationError):
        NormalizedExpense(amount=amount)


def test_row_starts_new_without_errors():
    row = ExpenseRow(number=1, raw=RawExpense())

    assert row.status is RowStatus.NEW
    assert row.expense is None
    assert row.error_count == 0
    assert row.reasons == []
