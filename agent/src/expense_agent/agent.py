"""The ReAct loop: Claude picks one tool per turn until every batch of a file is finished."""

import logging
from itertools import batched
from pathlib import Path

from anthropic.types import Message

from expense_agent.config import BATCH_SIZE, MAX_TURNS
from expense_agent.csv_reader import open_expense_file, read_rows
from expense_agent.llm_client import LlmClient
from expense_agent.normalizer import Normalizer
from expense_agent.report import Report
from expense_agent.tools import TOOL_DEFINITIONS, ExpenseTools, ToolResult
from expense_agent.validation_client import ValidationClient

# Thinking counts toward the limit, so it is far above the size of a tool call.
MAX_TOKENS = 8_000

SYSTEM_PROMPT = """\
You process expense rows one batch at a time, using the available tools, one step in each turn.

The rows of a batch are first cleaned (normalized) and only then validated. A row with status \
'new' still needs cleaning and a row with status 'normalized' still needs validation. Every other \
status is final. A step can leave some rows as they were; repeat it while rows still need it. \
When every row of the batch is final, move on to the next batch. Moving on is a step too: it \
takes a tool call, and the batch is not done until you have made it. Always answer with a tool \
call, never with a summary.

You are told only how many rows have each status. Decide from these counts which step is due, \
and pick the tool whose description fits it. If a call is refused, do what is missing first."""

logger = logging.getLogger(__name__)


def tool_results(response: Message, result: ToolResult, call_id: str) -> list[dict[str, object]]:
    """An answer for every call in the turn; only the first one was executed."""
    return [
        {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": result.content
            if block.id == call_id
            else "Refused: only one step per turn.",
            "is_error": result.is_error if block.id == call_id else True,
        }
        for block in response.content
        if block.type == "tool_use"
    ]


class ExpenseAgent:
    def __init__(
        self,
        llm: LlmClient,
        validator: ValidationClient,
        *,
        loop_model: str,
        normalizer_model: str,
        batch_size: int = BATCH_SIZE,
    ) -> None:
        self._llm = llm
        self._validator = validator
        self._loop_model = loop_model
        self._normalizer = Normalizer(llm, normalizer_model)
        self._batch_size = batch_size
        self._categories: list[str] = []

    async def run(self, path: Path) -> Report:
        """Process one file. Raises if the file, Claude or the categories are unavailable."""
        self._llm.reset_usage()
        self._categories = await self._validator.categories()
        report = Report(path.name)
        turns = 0
        try:
            with open_expense_file(path) as file:
                tools = ExpenseTools(
                    batched(read_rows(file), self._batch_size, strict=False),
                    report,
                    self._normalizer,
                    self._validator,
                    self._categories,
                )
                while tools.state:
                    # TODO Split batch state and tools. Not for the current interview.
                    turns += await self._run_batch(tools)
        finally:
            logger.info("Claude loop for %s took %d turns", path.name, turns)
            self._llm.log_usage(path.name)
        return report

    async def _run_batch(self, tools: ExpenseTools) -> int:
        """Loop on the current batch with a fresh history; returns the turns used."""
        messages: list[dict[str, object]] = [
            {"role": "user", "content": f"A batch is loaded. {tools.status_counts()}"}
        ]
        for turn in range(1, MAX_TURNS + 1):
            response = await self._llm.create(
                model=self._loop_model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                tools=TOOL_DEFINITIONS,
                tool_choice={"type": "auto", "disable_parallel_tool_use": True},
                output_config={"effort": "low"},
                messages=messages,
            )
            # A refused, cut off or empty reply cannot be replayed.
            if response.content and response.stop_reason not in ("refusal", "max_tokens"):
                messages.append({"role": "assistant", "content": response.content})
                call = next((b for b in response.content if b.type == "tool_use"), None)
            else:
                call = None

            if call is None:
                logger.info("Turn %d: no tool call (%s)", turn, response.stop_reason)
                reminder = (
                    f"No step was taken. Use a tool for the next one. {tools.status_counts()}"
                )
                messages.append({"role": "user", "content": reminder})
                continue

            result = await tools.call(call.name)
            logger.info("Turn %d: %s, refused=%s", turn, call.name, result.is_error)
            if result.batch_done:
                return turn
            messages.append({"role": "user", "content": tool_results(response, result, call.id)})

        logger.warning("Turn limit of %d reached, unfinished rows fail", MAX_TURNS)
        tools.state.fail_unfinished("not finished within the turn limit")
        tools.finish_batch()
        return MAX_TURNS
