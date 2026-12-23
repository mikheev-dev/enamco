"""A stand-in for the Anthropic SDK client: scripted replies, recorded requests."""

import copy
import json
from collections.abc import Callable
from types import SimpleNamespace

import httpx2
from aiolimiter import AsyncLimiter
from anthropic.types import Message
from tenacity import wait_none

from expense_agent.validation_client import ValidationClient

LOOP_MODEL = "loop-model"
NORMALIZER_MODEL = "normalizer-model"
CATEGORIES = ["travel", "meals", "office_supplies", "software", "equipment", "training", "other"]


def message(*blocks: dict, stop_reason: str = "end_turn", **usage: int) -> Message:
    return Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": list(blocks),
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0} | usage,
        }
    )


def text(value: str) -> dict:
    return {"type": "text", "text": value}


def tool_use(name: str, block_id: str = "toolu_1") -> dict:
    return {"type": "tool_use", "id": block_id, "name": name, "input": {}}


class FakeAnthropic:
    """`reply` gets the request arguments and returns a Message or raises."""

    def __init__(self, reply: Callable[[dict], Message]) -> None:
        self.requests: list[dict] = []
        self._reply = reply
        self.messages = SimpleNamespace(create=self._create)

    async def _create(self, **request: object) -> Message:
        # Snapshot: the caller keeps appending to its message list.
        self.requests.append(copy.deepcopy(request))
        return self._reply(self.requests[-1])

    def requests_for(self, model: str) -> list[dict]:
        return [request for request in self.requests if request["model"] == model]


def sent_rows(request: dict) -> list[dict]:
    """The rows in a normalizer request."""
    return json.loads(request["messages"][0]["content"])


def normalized_reply(rows: list[dict], **usage: int) -> Message:
    return message(text(json.dumps({"rows": rows})), **usage)


def echo_normalizer(request: dict) -> Message:
    """Returns every row unchanged."""
    return normalized_reply(sent_rows(request))


class FakeApi:
    """The validation API behind a mock transport; approves everything unless told otherwise."""

    def __init__(self, verdict: Callable[[dict], httpx2.Response] | None = None) -> None:
        self.posted: list[dict] = []
        self.category_reads = 0
        self._verdict = verdict or (lambda _: verdict_reply())
        self.client = ValidationClient(
            httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle), base_url="http://api"),
            retry_wait=wait_none(),
            limiter=AsyncLimiter(1000, 1),
        )

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/health":
            return httpx2.Response(200, json={"status": "ok"})
        if request.url.path == "/api/categories":
            self.category_reads += 1
            return httpx2.Response(200, json={"categories": CATEGORIES})
        self.posted.append(json.loads(request.content))
        return self._verdict(self.posted[-1])


def verdict_reply(*reasons: str) -> httpx2.Response:
    status = "rejected" if reasons else "approved"
    return httpx2.Response(200, json={"status": status, "reasons": list(reasons) or None})
