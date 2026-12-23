"""Checks on raw values, run before anything is sent to Claude or the validation API."""

from expense_agent.config import MAX_FIELD_LENGTH
from expense_agent.models import RawExpense

# The fields that are sent to Claude.
CHECKED_FIELDS = ("date", "amount", "category")


def check_length(raw: RawExpense) -> str | None:
    """A long value in a short field may be an attempt at prompt injection."""
    for name in CHECKED_FIELDS:
        if len(getattr(raw, name).strip()) > MAX_FIELD_LENGTH:
            return f"{name} is longer than {MAX_FIELD_LENGTH} characters"
    return None


def check_raw_values(raw: RawExpense) -> str | None:
    """Why the row must not be processed, or None."""
    return check_length(raw)
