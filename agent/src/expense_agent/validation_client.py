"""The only module that talks to the validation API."""

import asyncio
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import httpx2
from aiolimiter import AsyncLimiter
from pydantic import BaseModel, Field, ValidationError
from tenacity import (
    AsyncRetrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)
from tenacity.wait import wait_base

from expense_agent.config import MAX_CONCURRENCY, MAX_REQUESTS_PER_SECOND
from expense_agent.models import NormalizedExpense

ATTEMPTS = 3

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """No usable answer from the API. `retryable` says whether trying later may help."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class Verdict:
    approved: bool
    reasons: list[str]


class VerdictBody(BaseModel):
    status: Literal["approved", "rejected"]
    reasons: list[str] | None = None


class CategoriesBody(BaseModel):
    categories: list[str] = Field(min_length=1)


def is_temporary(error: BaseException) -> bool:
    if isinstance(error, httpx2.HTTPStatusError):
        code = error.response.status_code
        return code == 429 or code >= 500
    return isinstance(
        error, (httpx2.NetworkError, httpx2.TimeoutException, httpx2.RemoteProtocolError)
    )


def parse_body[Body: BaseModel](model: type[Body], response: httpx2.Response) -> Body:
    try:
        return model.model_validate_json(response.content)
    except ValidationError as error:
        raise ApiError("malformed response from the validation API", retryable=False) from error


def request_body(expense: NormalizedExpense) -> dict[str, object]:
    """A missing amount is left out, so that the API rejects the expense itself."""
    body = expense.model_dump(exclude={"amount"})
    if expense.amount is not None:
        amount = float(expense.amount)
        if not math.isfinite(amount):
            raise ApiError("the amount is too large to send", retryable=False)
        body["amount"] = amount
    return body


class ValidationClient:
    def __init__(
        self,
        http: httpx2.AsyncClient,
        *,
        retry_wait: wait_base | None = None,
        limiter: AsyncLimiter | None = None,
    ) -> None:
        """`http` must have the API server as its base URL; the caller closes it."""
        self._http = http
        self._retry_wait = retry_wait or wait_exponential(multiplier=0.5, max=5)
        # One per interval: AsyncLimiter(10, 1) would let a burst exceed the rate.
        self._limiter = limiter or AsyncLimiter(1, 1 / MAX_REQUESTS_PER_SECOND)
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

    async def wait_until_ready(self, deadline_seconds: float = 30, interval: float = 0.5) -> None:
        try:
            async with asyncio.timeout(deadline_seconds):
                # Polling a remote server: there is no event to wait on.
                while not await self._is_healthy():  # noqa: ASYNC110
                    await asyncio.sleep(interval)
        except TimeoutError as error:
            raise ApiError(
                f"the validation API was not ready within {deadline_seconds} s", retryable=True
            ) from error

    async def categories(self) -> list[str]:
        response = await self._send("GET", "/api/categories")
        return parse_body(CategoriesBody, response).categories

    async def validate_batch(
        self, expenses: Sequence[NormalizedExpense]
    ) -> list[Verdict | ApiError]:
        """One outcome per expense, in input order; a failure stays with its own expense."""
        return await asyncio.gather(*(self._validate(expense) for expense in expenses))

    async def _validate(self, expense: NormalizedExpense) -> Verdict | ApiError:
        try:
            response = await self._send(
                "POST", "/api/expenses/validate", json=request_body(expense)
            )
            body = parse_body(VerdictBody, response)
        except ApiError as error:
            logger.error("Validation request failed (retryable=%s): %s", error.retryable, error)
            return error
        return Verdict(approved=body.status == "approved", reasons=body.reasons or [])

    async def _is_healthy(self) -> bool:
        try:
            response = await self._http.get("/api/health")
        except httpx2.HTTPError as error:
            logger.info("Validation API not reachable yet: %s", type(error).__name__)
            return False
        return response.is_success

    async def _send(self, method: str, path: str, **kwargs: object) -> httpx2.Response:
        retrying = AsyncRetrying(
            stop=stop_after_attempt(ATTEMPTS),
            wait=self._retry_wait,
            retry=retry_if_exception(is_temporary),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        )
        try:
            return await retrying(self._attempt, method, path, **kwargs)
        except UnicodeEncodeError as error:
            raise ApiError("the expense contains unsendable characters", retryable=False) from error
        except httpx2.HTTPError as error:
            if isinstance(error, httpx2.HTTPStatusError):
                reason = f"HTTP {error.response.status_code}"
            else:
                reason = type(error).__name__
            raise ApiError(f"request failed: {reason}", retryable=is_temporary(error)) from error

    async def _attempt(self, method: str, path: str, **kwargs: object) -> httpx2.Response:
        async with self._semaphore, self._limiter:
            response = await self._http.request(method, path, **kwargs)
        return response.raise_for_status()
