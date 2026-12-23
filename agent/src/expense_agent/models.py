"""Data passed between the reader, the state, the API client and the report."""

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel


class RawExpense(BaseModel):
    """One CSV row as text, exactly as found apart from surrounding whitespace."""

    date: str = ""
    description: str = ""
    amount: str = ""
    category: str = ""
    invoice_reference: str = ""


class NormalizedExpense(BaseModel):
    """What is sent to the validation API. `amount` is None when blank or unreadable."""

    date: str = ""
    description: str = ""
    amount: Decimal | None = None
    category: str = ""
    invoice_reference: str = ""


class RowStatus(StrEnum):
    NEW = "new"
    NORMALIZED = "normalized"
    APPROVED = "approved"
    REJECTED = "rejected"
    FAILED = "failed"
    SUSPICIOUS = "suspicious"


@dataclass
class ExpenseRow:
    """A row and its progress. Only `BatchState` changes it."""

    number: int
    raw: RawExpense
    status: RowStatus = RowStatus.NEW
    expense: NormalizedExpense | None = None
    error_count: int = 0
    error: str = ""
    reasons: list[str] = field(default_factory=list)
