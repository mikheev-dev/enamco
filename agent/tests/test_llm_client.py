import logging

import anthropic
import httpx2
import pytest
from fakes import FakeAnthropic, message, text

from expense_agent.llm_client import LlmClient, LlmError, TokenUsage


def usage_reply(request: dict):
    return message(
        text("hi"),
        input_tokens=10,
        output_tokens=3,
        cache_creation_input_tokens=5,
        cache_read_input_tokens=7,
    )


async def test_request_is_passed_through_and_the_response_returned():
    fake = FakeAnthropic(usage_reply)

    response = await LlmClient(fake).create(model="m", max_tokens=5, messages=[])

    assert response.content[0].text == "hi"
    assert fake.requests == [{"model": "m", "max_tokens": 5, "messages": []}]


async def test_usage_accumulates_per_model_including_cache_tokens():
    llm = LlmClient(FakeAnthropic(usage_reply))

    for model in ("a", "a", "b"):
        await llm.create(model=model, max_tokens=5, messages=[])

    assert llm.usage == {
        "a": TokenUsage(
            calls=2, input_tokens=20, output_tokens=6, cache_write_tokens=10, cache_read_tokens=14
        ),
        "b": TokenUsage(
            calls=1, input_tokens=10, output_tokens=3, cache_write_tokens=5, cache_read_tokens=7
        ),
    }


async def test_missing_cache_counts_are_zero():
    llm = LlmClient(FakeAnthropic(lambda _: message(input_tokens=1, output_tokens=2)))

    await llm.create(model="a", max_tokens=5, messages=[])

    assert llm.usage["a"] == TokenUsage(calls=1, input_tokens=1, output_tokens=2)


async def test_usage_is_logged_per_model_and_reset(caplog: pytest.LogCaptureFixture):
    llm = LlmClient(FakeAnthropic(usage_reply))
    await llm.create(model="a", max_tokens=5, messages=[])

    with caplog.at_level(logging.INFO):
        llm.log_usage("file.csv")
    llm.reset_usage()

    assert "file.csv" in caplog.text
    assert "a: calls=1 input=10 output=3 cache_write=5 cache_read=7" in caplog.text
    assert llm.usage == {}


def sdk_client(status: int) -> tuple[anthropic.AsyncAnthropic, list]:
    seen = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if status == 0:
            raise httpx2.ConnectError("secret detail", request=request)
        error = {"type": "error", "error": {"type": "x", "message": "echoed row data"}}
        return httpx2.Response(status, json=error)

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return anthropic.AsyncAnthropic(api_key="k", http_client=http, max_retries=0), seen


@pytest.mark.parametrize(
    ("status", "name"),
    [
        (401, "AuthenticationError"),
        (429, "RateLimitError"),
        (500, "InternalServerError"),
        (0, "APIConnectionError"),
    ],
)
async def test_api_failures_become_one_project_exception(status: int, name: str):
    client, _ = sdk_client(status)

    with pytest.raises(LlmError, match=name) as raised:
        await LlmClient(client).create(
            model="m", max_tokens=5, messages=[{"role": "user", "content": "x"}]
        )

    assert "echoed row data" not in str(raised.value)
    assert "secret detail" not in str(raised.value)
