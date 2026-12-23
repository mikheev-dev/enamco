import pytest

from expense_agent.guardrails import CHECKED_FIELDS, check_raw_values
from expense_agent.models import RawExpense


def test_checked_fields_are_those_sent_to_claude():
    assert CHECKED_FIELDS == ("date", "amount", "category")


@pytest.mark.parametrize("field", ["date", "amount", "category"])
def test_30_characters_are_accepted_and_31_are_not(field: str):
    assert check_raw_values(RawExpense(**{field: "x" * 30})) is None
    reason = check_raw_values(RawExpense(**{field: "x" * 31}))

    assert reason == f"{field} is longer than 30 characters"


def test_surrounding_whitespace_does_not_count():
    assert check_raw_values(RawExpense(category=f"  {'x' * 30}  ")) is None


def test_other_fields_may_be_long():
    raw = RawExpense(description="d" * 500, invoice_reference="i" * 500)

    assert check_raw_values(raw) is None
