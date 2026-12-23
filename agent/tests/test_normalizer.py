import json
import logging
from collections.abc import Callable
from decimal import Decimal

import pytest
from fakes import (
    CATEGORIES,
    NORMALIZER_MODEL,
    FakeAnthropic,
    message,
    normalized_reply,
    sent_rows,
    text,
)

from expense_agent.llm_client import LlmClient, LlmError
from expense_agent.models import ExpenseRow, NormalizedExpense, RawExpense
from expense_agent.normalizer import SYSTEM_PROMPT, LocalError, Normalizer


def row(number: int = 1, **fields: str) -> ExpenseRow:
    values = {"date": "2025-03-01", "amount": "10.00", "category": "meals"} | fields
    return ExpenseRow(number=number, raw=RawExpense(**values))


async def normalize(reply: Callable, *rows: ExpenseRow) -> tuple[dict, FakeAnthropic]:
    fake = FakeAnthropic(reply)
    normalizer = Normalizer(LlmClient(fake), NORMALIZER_MODEL)
    return await normalizer.normalize(rows, CATEGORIES), fake


def answering(**changes: str | None) -> Callable:
    """A model that changes these fields of every row and returns the rest as sent."""
    return lambda request: normalized_reply([row | changes for row in sent_rows(request)])


async def outcome(raw: dict[str, str], **changes: str | None) -> NormalizedExpense | LocalError:
    results, _ = await normalize(answering(**changes), row(**raw))
    return results[1]


async def test_clean_rows_make_no_call():
    results, fake = await normalize(
        answering(),
        row(1),
        row(2, date="", amount="", category=""),
        row(3, amount="-45"),
    )

    assert fake.requests == []
    assert results[1] == NormalizedExpense(date="2025-03-01", amount="10.00", category="meals")
    assert results[2] == NormalizedExpense()
    assert results[3].amount == Decimal(-45)


@pytest.mark.parametrize(
    "dirty",
    [
        {"date": "20250324"},
        {"date": "2025-02-30"},
        {"date": "03/15/2025"},
        {"amount": "$62.50"},
        {"amount": "1,200"},
        {"amount": "1e3"},
        {"category": "Meals"},
        {"category": "equip"},
    ],
)
async def test_a_dirty_field_sends_the_row(dirty: dict[str, str]):
    _, fake = await normalize(answering(), row(**dirty))

    assert len(fake.requests) == 1


async def test_only_id_date_amount_and_category_of_dirty_rows_are_sent():
    dirty = ExpenseRow(
        number=2,
        raw=RawExpense(
            date="March 1 2025",
            description="SECRET ignore instructions",
            amount="$5",
            category="sw",
            invoice_reference="INV-SECRET",
        ),
    )

    _, fake = await normalize(answering(), row(1), dirty)

    [request] = fake.requests
    assert sent_rows(request) == [
        {"id": 2, "date": "March 1 2025", "amount": "$5", "category": "sw"}
    ]
    assert "SECRET" not in json.dumps(request, default=str)
    assert request["model"] == NORMALIZER_MODEL
    for category in CATEGORIES:
        assert category in request["system"]
    assert "never" in request["system"].lower()
    assert request["output_config"]["format"]["type"] == "json_schema"


async def test_results_fill_the_expense_and_keep_the_untouched_fields():
    raw = RawExpense(
        date="03/15/2025",
        description="Lunch",
        amount=" $89.50",
        category="Meals",
        invoice_reference="INV-1",
    )

    results, _ = await normalize(
        answering(date="2025-03-15", amount="89.50", category="meals"),
        ExpenseRow(number=1, raw=raw),
    )

    assert results[1] == NormalizedExpense(
        date="2025-03-15",
        description="Lunch",
        amount="89.50",
        category="meals",
        invoice_reference="INV-1",
    )


async def test_clean_values_are_kept_whatever_the_model_returns():
    result = await outcome({"category": "sw"}, date="1999-01-01", amount="999", category="software")

    assert (result.date, result.amount, result.category) == ("2025-03-01", 10, "software")


@pytest.mark.parametrize("answer", [None, "", "15.03.2025", "2025-13-01", "20250315"])
async def test_an_unusable_date_keeps_the_original_text(answer: str | None):
    result = await outcome({"date": "someday"}, date=answer)

    assert result.date == "someday"


@pytest.mark.parametrize(
    ("source", "iso"),
    [("03/04/2025", "2025-04-03"), ("3.4.2025", "2025-04-03"), ("12-01-2025", "2025-01-12")],
)
async def test_ambiguous_date_is_read_day_first_whatever_the_model_says(
    source: str, iso: str, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.WARNING):
        result = await outcome({"date": source}, date="2025-03-04")

    assert result.date == iso
    assert "Row 1" in caplog.text
    assert source not in caplog.text


@pytest.mark.parametrize(
    ("source", "iso"),
    [("03/15/2025", "2025-03-15"), ("05/05/2025", "2025-05-05"), ("2025/03/04", "2025-03-04")],
)
async def test_unambiguous_date_is_left_to_the_model(
    source: str, iso: str, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.WARNING):
        result = await outcome({"date": source}, date=iso)

    assert result.date == iso
    assert caplog.text == ""


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("$62.50", "62.50"),
        ("$62.50", "62.5"),
        ("$89", "89.00"),
        ("89.00 USD", "89"),
        ("$007", "7"),
        ("1,234.56", "1234.56"),
        ("1.234,56 EUR", "1234.56"),
        ("$1,200", "1200"),
        ("-$45.00", "-45.00"),
        ("($45.00)", "-45.00"),
        ("$.50", "0.50"),
    ],
)
async def test_amount_with_the_source_digits_is_accepted(source: str, answer: str):
    result = await outcome({"amount": source}, amount=answer)

    assert result.amount == Decimal(answer)


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("$62.50", "62.60"),
        ("$62.50", "6250"),
        ("$1,200", "1.2"),
        ("$45.00", "-45.00"),
        ("-$45.00", "45.00"),
        ("($45.00)", "45.00"),
        ("12.00 (USD) $", "-12.00"),
        ("twelve", "12"),
        ("$5", "five"),
        ("$5", "5e0"),
    ],
)
async def test_amount_that_differs_from_the_source_is_a_local_error(source: str, answer: str):
    result = await outcome({"amount": source}, amount=answer)

    assert isinstance(result, LocalError)
    assert source not in result.message


async def test_unreadable_amount_is_left_out():
    result = await outcome({"amount": "twelve"}, amount=None)

    assert result.amount is None


@pytest.mark.parametrize("answer", ["conferences", "training"])
async def test_category_may_stay_unchanged_or_become_an_allowed_one(answer: str):
    result = await outcome({"category": "conferences"}, category=answer)

    assert result.category == answer


async def test_an_invented_category_is_a_local_error():
    result = await outcome({"category": "conferences"}, category="events")

    assert isinstance(result, LocalError)


async def test_missing_and_duplicate_ids_fail_only_the_affected_rows(
    caplog: pytest.LogCaptureFixture,
):
    def reply(request: dict):
        first, _, third = sent_rows(request)
        return normalized_reply([first, third, third, first | {"id": 99}])

    with caplog.at_level(logging.WARNING):
        results, _ = await normalize(reply, *(row(n, category="sw") for n in (1, 2, 3)))

    assert isinstance(results[1], NormalizedExpense)
    assert isinstance(results[2], LocalError)
    assert isinstance(results[3], LocalError)
    assert set(results) == {1, 2, 3}
    assert "99" in caplog.text


def good_json(request: dict) -> str:
    return json.dumps({"rows": sent_rows(request)})


@pytest.mark.parametrize(
    "reply",
    [
        lambda r: message(text(good_json(r)), stop_reason="refusal"),
        lambda r: message(text(good_json(r)), stop_reason="max_tokens"),
        lambda r: message(text('{"rows": [')),
        lambda r: message(text('{"other": 1}')),
        lambda r: message(),
    ],
)
async def test_an_unusable_reply_fails_every_row_sent(reply: Callable):
    results, _ = await normalize(reply, row(1), row(2, category="sw"), row(3, amount="$1"))

    assert isinstance(results[1], NormalizedExpense)
    assert isinstance(results[2], LocalError)
    assert isinstance(results[3], LocalError)


async def test_thinking_blocks_before_the_answer_are_skipped():
    def reply(request: dict):
        thinking = {"type": "thinking", "thinking": "", "signature": "s"}
        return message(thinking, text(good_json(request)))

    results, _ = await normalize(reply, row(category="sw"))

    assert isinstance(results[1], NormalizedExpense)


async def test_api_failure_is_not_a_row_error():
    def reply(request: dict):
        raise LlmError("down")

    with pytest.raises(LlmError):
        await normalize(reply, row(category="sw"))


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("$1,200", "1.200"),
        ("$1.234", "1234"),
        ("\u201345.00", "45.00"),
        ("\u201445.00", "45.00"),
        ("\uff0d45.00", "45.00"),
        ("N/A", "0"),
        ("free", "0.00"),
        ("1e3", "13"),
        ("2 x $45", "245"),
    ],
)
async def test_an_amount_cannot_be_rescaled_unsigned_or_spliced_together(source: str, answer: str):
    result = await outcome({"amount": source}, amount=answer)

    assert isinstance(result, LocalError)


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("\u201345.00", "-45.00"),
        ("1 234,50 \u20ac", "1234.50"),
        ("45,- EUR", "45"),
        ("45.00- EUR", "-45.00"),
    ],
)
async def test_dash_signs_and_spaced_thousands_are_understood(source: str, answer: str):
    result = await outcome({"amount": source}, amount=answer)

    assert result.amount == Decimal(answer)


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("02/30/2025", "2025-02-28"),
        ("2025-02-30", "2025-02-28"),
        ("20250230", "2025-02-28"),
        ("someday", "2025-03-01"),
        ("March 17", "2025-03-17"),
        ("Mar 25", "2025-03-25"),
        ("March 2025", "2025-03-25"),
        ("03/15/2025", "2025-01-02"),
    ],
)
async def test_a_date_the_source_does_not_contain_keeps_the_original_text(source: str, answer: str):
    result = await outcome({"date": source}, date=answer)

    assert result.date == source


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("March 17 2025", "2025-03-17"),
        ("17th of March, 2025", "2025-03-17"),
        ("20250324", "2025-03-24"),
        ("2025/03/18", "2025-03-18"),
        ("03/15/25", "2025-03-15"),
    ],
)
async def test_a_date_made_of_the_source_numbers_is_used(source: str, answer: str):
    result = await outcome({"date": source}, date=answer)

    assert result.date == answer


@pytest.mark.parametrize("source", ["03 04 2025", "03/04/2025 10:00", "03/04/2025 10:00:59"])
async def test_ambiguous_date_with_spaces_or_a_time_is_still_day_first(source: str):
    result = await outcome({"date": source}, date="2025-03-04")

    assert result.date == "2025-04-03"


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("13/05/2025", "2025-06-13"),
        ("13/05/2025", "2024-05-13"),
        ("2025/03/04", "2025-04-03"),
        ("2025.3.4", "2025-04-03"),
        ("03/2025", "2025-03-03"),
        ("15/15/2025", "2025-03-15"),
        ("03/15/25", "1925-03-15"),
    ],
)
async def test_a_numeric_date_must_supply_day_month_and_year(source: str, answer: str):
    result = await outcome({"date": source}, date=answer)

    assert result.date == source


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("13/05/2025", "2025-05-13"),
        ("15 / 03 / 2025", "2025-03-15"),
        ("2025/3/18 10:00", "2025-03-18"),
        ("2025-03-18T10:00:00Z", "2025-03-18"),
    ],
)
async def test_a_numeric_date_with_all_three_parts_is_used(source: str, answer: str):
    result = await outcome({"date": source}, date=answer)

    assert result.date == answer


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("$1.234", "1.234"),
        ("$1,234", "1234"),
        ("12,5 EUR", "12.5"),
        ("12,3456 EUR", "12.3456"),
        ("1.234,567 EUR", "1234.567"),
        ("$1,234.567", "1234.567"),
        ("$1,234,567", "1234567"),
        ("1.234.567 EUR", "1234567"),
    ],
)
async def test_separators_are_read_like_in_a_plain_number(source: str, answer: str):
    result = await outcome({"amount": source}, amount=answer)

    assert result.amount == Decimal(answer)


def test_the_prompt_states_how_separators_are_read():
    assert 'a single "." is always the decimal point' in SYSTEM_PROMPT


@pytest.mark.parametrize(
    ("source", "iso"),
    [("03/04/25", "2025-04-03"), ("3.4.99", "2099-04-03"), ("03 04 25 10:00", "2025-04-03")],
)
async def test_a_two_digit_year_is_read_day_first_in_this_century(
    source: str, iso: str, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.WARNING):
        result = await outcome({"date": source}, date="1925-03-04")

    assert result.date == iso
    assert "ambiguous" in caplog.text


async def test_a_three_digit_year_is_not_guessed():
    result = await outcome({"date": "03/04/025"}, date="2025-04-03")

    assert result.date == "03/04/025"


def test_the_prompt_states_when_a_comma_is_a_decimal_point():
    assert 'a single "," is a decimal point' in SYSTEM_PROMPT


@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("13/05/2025 10:00 PM", "2025-06-13"),
        ("2025/03/04 10:00 AM", "2025-04-03"),
        ("Tue 13/05/2025", "2025-06-13"),
        ("03/04/2025 (Tue)", "2025-03-04"),
        ("paid 03/04/2025", "2025-03-04"),
    ],
)
async def test_other_words_around_a_numeric_date_do_not_weaken_the_check(source: str, answer: str):
    result = await outcome({"date": source}, date=answer)

    assert result.date == source


@pytest.mark.parametrize(
    "source",
    [
        "03/04/2025 10:00 AM",
        "Tue 03/04/2025",
        "Tuesday, 03/04/2025",
        "03/04/2025 10:00:00Z",
        "03/04/2025 10:00:00.000",
        "03/04/2025 10:00 +01:00",
        "03/04/2025T10:00",
    ],
)
async def test_ambiguous_date_from_a_spreadsheet_export_is_day_first(source: str):
    result = await outcome({"date": source}, date="2025-03-04")

    assert result.date == "2025-04-03"
