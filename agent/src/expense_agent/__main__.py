"""One-shot run: `python -m expense_agent <csv path> --output-dir <dir>`."""

import argparse
import asyncio
import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import anthropic
import httpx2
from pydantic import ValidationError

from expense_agent.agent import ExpenseAgent
from expense_agent.config import Settings
from expense_agent.csv_reader import CsvFormatError
from expense_agent.llm_client import LlmClient, LlmError
from expense_agent.report import Report
from expense_agent.validation_client import ApiError, ValidationClient

# Their debug output contains request bodies, and so row data.
QUIET_LOGGERS = ("anthropic", "httpx", "httpx2", "httpcore", "httpcore2")

logger = logging.getLogger("expense_agent")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="expense_agent", description="Validate one expense CSV and write its report."
    )
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def configure_logging() -> None:
    log_format = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_format)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


async def process_file(settings: Settings, csv_path: Path) -> Report:
    """Run the agent on one file."""
    key = settings.anthropic_api_key.get_secret_value()
    async with (
        anthropic.AsyncAnthropic(api_key=key) as claude,
        httpx2.AsyncClient(base_url=settings.api_server_url) as http,
    ):
        validator = ValidationClient(http)
        await validator.wait_until_ready()
        agent = ExpenseAgent(
            LlmClient(claude),
            validator,
            loop_model=settings.loop_model,
            normalizer_model=settings.normalizer_model,
        )
        return await agent.run(csv_path)


def save_report(report: Report, csv_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{csv_path.stem}-report.md"
    report_path.write_text(report.render(datetime.now()), encoding="utf-8")
    return report_path


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging()
    try:
        settings = Settings()
    except ValidationError as error:
        fields = ", ".join(str(part) for item in error.errors() for part in item["loc"])
        logger.error("Missing or invalid settings: %s", fields)
        return 1

    try:
        report = asyncio.run(process_file(settings, args.csv_path))
        report_path = save_report(report, args.csv_path, args.output_dir)
    except (ApiError, CsvFormatError, LlmError, OSError) as error:
        logger.error("Could not process %s: %s", args.csv_path.name, error)
        return 1
    logger.info("Report written to %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
