"""Phase 1 end to end: sample file -> real validation API -> report, without Claude."""

from datetime import datetime
from itertools import batched
from pathlib import Path

import httpx2
import pytest

from expense_agent.config import BATCH_SIZE, Settings
from expense_agent.csv_reader import open_expense_file, read_rows
from expense_agent.models import NormalizedExpense
from expense_agent.report import Report
from expense_agent.state import BatchState
from expense_agent.validation_client import ApiError, ValidationClient

SAMPLE = Path(__file__).parents[2] / "sample-data" / "simple-report.csv"

EXPECTED = """\
# Expense Report: simple-report.csv

**Processed:** 2025-03-27 14:30:00
**Source file:** simple-report.csv

## Summary

| Metric | Value |
|--------|-------|
| Total Expenses | 5 |
| Approved | 5 |
| Rejected | 0 |
| Total Approved Amount | $839.49 |

## Expense Details

| # | Date | Description | Amount | Category | Invoice | Status |
|---|------|-------------|--------|----------|---------|--------|
| 1 | 2025-03-01 | Office chair | $249.99 | equipment | INV-2025-001 | Approved |
| 2 | 2025-03-03 | Team lunch | $42.50 | meals | - | Approved |
| 3 | 2025-03-05 | Flight to NYC | $389.00 | travel | INV-2025-002 | Approved |
| 4 | 2025-03-10 | Notion subscription | $8.00 | software | - | Approved |
| 5 | 2025-03-12 | Python training course | $150.00 | training | INV-2025-003 | Approved |

## Issues

No issues found. All expenses were approved.
"""


@pytest.mark.integration
async def test_simple_sample_produces_the_readme_report():
    url = Settings.model_fields["api_server_url"].default
    report = Report(SAMPLE.name)

    async with httpx2.AsyncClient(base_url=url) as http:
        client = ValidationClient(http)
        await client.wait_until_ready()
        assert "equipment" in await client.categories()

        with open_expense_file(SAMPLE) as file:
            for rows in batched(read_rows(file), BATCH_SIZE, strict=False):
                state = BatchState(rows)
                for row in state.rows:
                    state.set_normalized(row.number, NormalizedExpense(**row.raw.model_dump()))
                normalized = state.rows
                outcomes = await client.validate_batch([row.expense for row in normalized])
                for row, outcome in zip(normalized, outcomes, strict=True):
                    assert not isinstance(outcome, ApiError), outcome
                    if outcome.approved:
                        state.approve(row.number)
                    else:
                        state.reject(row.number, outcome.reasons)
                report.add(state.rows)

    assert report.render(datetime(2025, 3, 27, 14, 30)) == EXPECTED
