"""`python -m expense_agent` watches the drop zone until SIGTERM or SIGINT.

`python -m expense_agent <csv path> --output-dir <dir>` processes one file and exits.
"""

import argparse
import asyncio
import contextlib
import logging
import signal
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import anthropic
import httpx2
from pydantic import ValidationError

from expense_agent.agent import ExpenseAgent
from expense_agent.config import POLL_SECONDS, Settings
from expense_agent.csv_reader import CsvFormatError
from expense_agent.listener import Listener, write_report
from expense_agent.llm_client import LlmClient, LlmError
from expense_agent.report import Report
from expense_agent.validation_client import ApiError, ValidationClient

# Their debug output contains request bodies, and so row data.
QUIET_LOGGERS = ("anthropic", "httpx", "httpx2", "httpcore", "httpcore2")

logger = logging.getLogger("expense_agent")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="expense_agent",
        description="Validate expense CSV files and write their reports. "
        "Without arguments, watch the drop zone.",
    )
    parser.add_argument("csv_path", type=Path, nargs="?")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if (args.csv_path is None) != (args.output_dir is None):
        parser.error("a CSV path and --output-dir are only used together")
    return args


def configure_logging() -> None:
    log_format = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_format)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


@contextlib.asynccontextmanager
async def connect(settings: Settings) -> AsyncIterator[tuple[ExpenseAgent, ValidationClient]]:
    """One Claude client and one HTTP client for as long as the context lasts."""
    key = settings.anthropic_api_key.get_secret_value()
    async with (
        anthropic.AsyncAnthropic(api_key=key) as claude,
        httpx2.AsyncClient(base_url=settings.api_server_url) as http,
    ):
        validator = ValidationClient(http)
        agent = ExpenseAgent(
            LlmClient(claude),
            validator,
            loop_model=settings.loop_model,
            normalizer_model=settings.normalizer_model,
        )
        yield agent, validator


async def process_file(settings: Settings, csv_path: Path) -> Report:
    """Run the agent on one file."""
    async with connect(settings) as (agent, validator):
        await validator.wait_until_ready()
        return await agent.run(csv_path)


async def serve(settings: Settings) -> None:
    """Watch the drop zone until a stop signal arrives."""
    async with connect(settings) as (agent, validator):
        listener = Listener(
            settings.drop_zone_dir,
            settings.output_dir,
            agent.run,
            validator.wait_until_ready,
            poll_seconds=POLL_SECONDS,
        )
        service = asyncio.create_task(listener.run())
        loop = asyncio.get_running_loop()
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(signum, service.cancel)
        with contextlib.suppress(asyncio.CancelledError):
            await service
        logger.info("Stopped")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging()
    try:
        settings = Settings()
    except ValidationError as error:
        fields = ", ".join(str(part) for item in error.errors() for part in item["loc"])
        logger.error("Missing or invalid settings: %s", fields)
        return 1

    if args.csv_path is None:
        try:
            asyncio.run(serve(settings))
        except OSError as error:
            logger.error("Could not watch %s: %s", settings.drop_zone_dir, error)
            return 1
        return 0

    try:
        report = asyncio.run(process_file(settings, args.csv_path))
        report_path = write_report(report, args.csv_path, args.output_dir)
    except (ApiError, CsvFormatError, LlmError, OSError) as error:
        logger.error("Could not process %s: %s", args.csv_path.name, error)
        return 1
    logger.info("Report written to %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
