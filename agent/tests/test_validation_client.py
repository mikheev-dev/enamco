import asyncio
import json
import logging
import time
from collections.abc import Callable
from decimal import Decimal

import httpx2
import pytest
from aiolimiter import AsyncLimiter
from tenacity import wait_none

from expense_agent.models import NormalizedExpense
from expense_agent.validation_client import ApiError, ValidationClient, Verdict

APPROVED = {"status": "approved", "reasons": None}


def client_for(handler: Callable, **kwargs: object) -> ValidationClient:
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), base_url="http://api")
    options = {"retry_wait": wait_none(), "limiter": AsyncLimiter(1000, 1)} | kwargs
    return ValidationClient(http, **options)


def replies(*outcomes: httpx2.Response | Exception) -> tuple[Callable, list[httpx2.Request]]:
    """A handler giving the outcomes in turn, the last one forever; also records requests."""
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        outcome = outcomes[min(len(requests), len(outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return httpx2.Response(outcome.status_code, content=outcome.content)

    return handler, requests


def ok(body: object) -> httpx2.Response:
    return httpx2.Response(200, json=body)


def expense(description: str = "Chair", **fields: object) -> NormalizedExpense:
    return NormalizedExpense(description=description, **fields)


async def test_each_expense_is_posted_on_its_own_with_a_numeric_amount():
    handler, requests = replies(ok(APPROVED))

    await client_for(handler).validate_batch(
        [
            expense(
                date="2025-03-01",
                amount="249.99",
                category="equipment",
                invoice_reference="INV-1",
            ),
            expense("Tea", amount="3"),
        ]
    )

    assert [(r.method, r.url.path) for r in requests] == [("POST", "/api/expenses/validate")] * 2
    assert json.loads(requests[0].content) == {
        "date": "2025-03-01",
        "description": "Chair",
        "amount": 249.99,
        "category": "equipment",
        "invoice_reference": "INV-1",
    }
    assert json.loads(requests[1].content)["description"] == "Tea"


async def test_missing_amount_is_left_out_of_the_request():
    handler, requests = replies(ok(APPROVED))

    await client_for(handler).validate_batch([expense()])

    assert "amount" not in json.loads(requests[0].content)


async def test_zero_amount_is_still_sent():
    handler, requests = replies(ok(APPROVED))

    await client_for(handler).validate_batch([expense(amount=Decimal(0))])

    assert json.loads(requests[0].content)["amount"] == 0


@pytest.mark.parametrize(
    ("body", "verdict"),
    [
        (APPROVED, Verdict(approved=True, reasons=[])),
        (
            {"status": "rejected", "reasons": ["a", "b"]},
            Verdict(approved=False, reasons=["a", "b"]),
        ),
        ({"status": "rejected", "reasons": None}, Verdict(approved=False, reasons=[])),
    ],
)
async def test_response_becomes_a_verdict(body: dict, verdict: Verdict):
    handler, _ = replies(ok(body))

    assert await client_for(handler).validate_batch([expense()]) == [verdict]


async def test_outcomes_follow_input_order_not_completion_order():
    async def handler(request: httpx2.Request) -> httpx2.Response:
        description = json.loads(request.content)["description"]
        await asyncio.sleep(0.03 if description == "slow" else 0)
        return ok({"status": "rejected", "reasons": [description]})

    outcomes = await client_for(handler).validate_batch([expense("slow"), expense("fast")])

    assert [o.reasons for o in outcomes] == [["slow"], ["fast"]]


@pytest.mark.parametrize(
    "failure",
    [
        httpx2.Response(500),
        httpx2.Response(503),
        httpx2.Response(429),
        httpx2.ConnectError("refused"),
        httpx2.ReadTimeout("slow"),
        httpx2.RemoteProtocolError("dropped"),
    ],
)
async def test_temporary_failures_are_retried(failure: httpx2.Response | Exception):
    handler, requests = replies(failure, ok(APPROVED))

    outcomes = await client_for(handler).validate_batch([expense()])

    assert outcomes == [Verdict(approved=True, reasons=[])]
    assert len(requests) == 2


@pytest.mark.parametrize("failure", [httpx2.Response(502), httpx2.ConnectError("refused")])
async def test_gives_up_after_three_attempts_with_a_retryable_error(
    failure: httpx2.Response | Exception,
):
    handler, requests = replies(failure)

    [outcome] = await client_for(handler).validate_batch([expense()])

    assert isinstance(outcome, ApiError)
    assert outcome.retryable
    assert len(requests) == 3


@pytest.mark.parametrize("status", [400, 404, 405, 302])
async def test_permanent_failures_are_not_retried(status: int):
    handler, requests = replies(httpx2.Response(status))

    [outcome] = await client_for(handler).validate_batch([expense()])

    assert isinstance(outcome, ApiError)
    assert not outcome.retryable
    assert str(status) in str(outcome)
    assert len(requests) == 1


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(200, content=b"<html>"),
        ok({"reasons": None}),
        ok({"status": "maybe", "reasons": None}),
        ok({"status": "rejected", "reasons": "text"}),
        ok([]),
    ],
)
async def test_malformed_response_is_a_permanent_error(response: httpx2.Response):
    handler, requests = replies(response)

    [outcome] = await client_for(handler).validate_batch([expense()])

    assert isinstance(outcome, ApiError)
    assert not outcome.retryable
    assert len(requests) == 1


async def test_one_failing_row_does_not_affect_the_others():
    def handler(request: httpx2.Request) -> httpx2.Response:
        if json.loads(request.content)["description"] == "bad":
            return httpx2.Response(400)
        return ok(APPROVED)

    outcomes = await client_for(handler).validate_batch(
        [expense("first"), expense("bad"), expense("last")]
    )

    assert [type(o) for o in outcomes] == [Verdict, ApiError, Verdict]


async def test_amount_too_large_for_json_fails_only_its_row():
    handler, requests = replies(ok(APPROVED))

    outcomes = await client_for(handler).validate_batch([expense(amount="1e400"), expense()])

    assert isinstance(outcomes[0], ApiError)
    assert not outcomes[0].retryable
    assert outcomes[1] == Verdict(approved=True, reasons=[])
    assert len(requests) == 1


async def test_no_more_than_five_requests_are_in_flight():
    running = peak = 0

    async def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return ok(APPROVED)

    await client_for(handler).validate_batch([expense()] * 12)

    assert peak == 5


async def test_every_attempt_passes_the_rate_limiter():
    class CountingLimiter(AsyncLimiter):
        acquired = 0

        async def acquire(self, amount: float = 1) -> None:
            self.acquired += 1
            await super().acquire(amount)

    limiter = CountingLimiter(1000, 1)
    handler, _ = replies(httpx2.Response(500), ok(APPROVED))

    await client_for(handler, limiter=limiter).validate_batch([expense()])

    assert limiter.acquired == 2


async def test_default_limit_spaces_requests_a_tenth_of_a_second_apart():
    handler, _ = replies(ok(APPROVED))
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), base_url="http://api")
    client = ValidationClient(http)
    started = time.monotonic()

    await client.validate_batch([expense()] * 4)

    assert time.monotonic() - started >= 0.29


async def test_retry_is_logged_without_expense_contents(caplog: pytest.LogCaptureFixture):
    handler, _ = replies(httpx2.Response(500), ok(APPROVED))

    with caplog.at_level(logging.WARNING):
        await client_for(handler).validate_batch([expense("secret lunch")])

    assert "Retrying" in caplog.text
    assert "secret lunch" not in caplog.text


async def test_categories_are_fetched_with_retries():
    handler, requests = replies(httpx2.Response(503), ok({"categories": ["meals", "travel"]}))

    assert await client_for(handler).categories() == ["meals", "travel"]
    assert [(r.method, r.url.path) for r in requests] == [("GET", "/api/categories")] * 2


@pytest.mark.parametrize("body", [{}, {"categories": []}, {"categories": "meals"}])
async def test_unusable_categories_raise(body: dict):
    handler, _ = replies(ok(body))

    with pytest.raises(ApiError):
        await client_for(handler).categories()


async def test_waits_until_the_api_is_healthy():
    handler, requests = replies(
        httpx2.ConnectError("refused"), httpx2.Response(503), ok({"status": "ok"})
    )

    await client_for(handler).wait_until_ready(deadline_seconds=1, interval=0)

    assert [r.url.path for r in requests] == ["/api/health"] * 3


async def test_waiting_for_health_has_a_deadline():
    handler, _ = replies(httpx2.ConnectError("refused"))

    with pytest.raises(ApiError) as raised:
        await client_for(handler).wait_until_ready(deadline_seconds=0.05, interval=0.01)

    assert raised.value.retryable


async def test_a_hanging_health_check_does_not_outlive_the_deadline():
    async def handler(request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(10)
        return ok({"status": "ok"})

    started = time.monotonic()
    with pytest.raises(ApiError):
        await client_for(handler).wait_until_ready(deadline_seconds=0.05)

    assert time.monotonic() - started < 1


async def test_text_that_cannot_be_encoded_fails_only_its_row():
    handler, requests = replies(ok(APPROVED))

    outcomes = await client_for(handler).validate_batch([expense(category="\ud800"), expense()])

    assert isinstance(outcomes[0], ApiError)
    assert not outcomes[0].retryable
    assert outcomes[1] == Verdict(approved=True, reasons=[])
    assert len(requests) == 1
