"""Evaluation with the real Claude and the real validation API.

    uv run pytest -m e2e -s -rs

Each file in `expected/` names an input CSV, taken from `files/` or else from `sample-data/`,
and holds one line per input row, in order: status, normalized date, amount and category, and a
distinctive part of each reason (several are separated by `|`). A blank amount means that none
is sent to the API. Fields of suspicious rows are not normalized, so they are not compared.

The expectations are worked out by hand from the rules of the agent and of the API.
"""

import csv
from collections.abc import AsyncIterator, Iterator
from decimal import Decimal
from pathlib import Path

import anthropic
import httpx2
import pytest
from pydantic import ValidationError

from expense_agent.agent import ExpenseAgent
from expense_agent.config import Settings
from expense_agent.llm_client import LlmClient, TokenUsage
from expense_agent.models import ExpenseRow, RowStatus
from expense_agent.validation_client import ApiError, ValidationClient

HERE = Path(__file__).parent
SAMPLES = HERE.parents[2] / "sample-data"
CASES = sorted(path.name for path in (HERE / "expected").glob("*.csv"))
FIELDS = ("status", "date", "amount", "category", "reasons")


def report_line(text: str) -> None:
    print(text)  # noqa: T201


def matches(field: str, expected: str, row: ExpenseRow) -> bool:
    if field == "status":
        return row.status == expected
    if field == "reasons":
        wanted = expected.split("|") if expected else []
        return len(row.reasons) == len(wanted) and all(
            any(part in reason for reason in row.reasons) for part in wanted
        )
    if row.status is RowStatus.SUSPICIOUS:
        return True
    if row.expense is None:
        return False
    if field == "amount":
        return row.expense.amount == (Decimal(expected) if expected else None)
    return getattr(row.expense, field) == expected


@pytest.fixture(scope="module")
def totals() -> Iterator[dict[str, list[int]]]:
    """Right and total answers per field, over all files."""
    found = {field: [0, 0] for field in FIELDS}
    yield found
    summary = ", ".join(f"{name} {right}/{total}" for name, (right, total) in found.items())
    report_line(f"\nAll files: {summary}")


@pytest.fixture
async def services() -> AsyncIterator[tuple[ExpenseAgent, LlmClient]]:
    try:
        settings = Settings()
    except ValidationError:
        pytest.skip("e2e needs ANTHROPIC_API_KEY in the environment or in .env")
    key = settings.anthropic_api_key.get_secret_value()
    async with (
        anthropic.AsyncAnthropic(api_key=key) as claude,
        httpx2.AsyncClient(base_url=settings.api_server_url) as http,
    ):
        validator = ValidationClient(http)
        try:
            await validator.wait_until_ready(deadline_seconds=5)
        except ApiError:
            pytest.skip(f"e2e needs the validation API at {settings.api_server_url}")
        llm = LlmClient(claude)
        agent = ExpenseAgent(
            llm,
            validator,
            loop_model=settings.loop_model,
            normalizer_model=settings.normalizer_model,
        )
        yield agent, llm


def usage_line(model: str, used: TokenUsage) -> str:
    return (
        f"  tokens {model}: calls={used.calls} input={used.input_tokens} "
        f"output={used.output_tokens}"
    )


@pytest.mark.e2e
@pytest.mark.parametrize("name", CASES)
async def test_file_is_processed_as_expected(
    name: str, services: tuple[ExpenseAgent, LlmClient], totals: dict[str, list[int]]
):
    agent, llm = services
    with (HERE / "expected" / name).open(encoding="utf-8", newline="") as file:
        expected = list(csv.DictReader(file))
    source = HERE / "files" / name
    if not source.exists():
        source = SAMPLES / name

    rows = (await agent.run(source)).rows

    assert len(rows) == len(expected)
    wrong = []
    scores = []
    for field in FIELDS:
        right = 0
        for row, wanted in zip(rows, expected, strict=True):
            if matches(field, wanted[field], row):
                right += 1
            else:
                got = row.status if field == "status" else getattr(row.expense, field, None)
                if field == "reasons":
                    got = row.reasons or row.error
                wrong.append(f"row {row.number} {field}: expected {wanted[field]!r}, got {got!r}")
        totals[field][0] += right
        totals[field][1] += len(rows)
        scores.append(f"{field} {right}/{len(rows)}")

    report_line(f"\n{name}: {', '.join(scores)}")
    for model, used in llm.usage.items():
        report_line(usage_line(model, used))
    assert not wrong, "\n".join(wrong)
