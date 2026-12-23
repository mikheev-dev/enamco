"""Polls the drop zone, processes new and updated files and saves their reports."""

import asyncio
import logging
import os
import tempfile
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from expense_agent.config import MAX_FILE_ATTEMPTS, POLL_SECONDS
from expense_agent.csv_reader import CsvFormatError
from expense_agent.llm_client import LlmError
from expense_agent.report import Report
from expense_agent.validation_client import ApiError

# Their messages never contain row values, so they can be logged.
EXPECTED_ERRORS = (ApiError, CsvFormatError, LlmError, OSError)

logger = logging.getLogger(__name__)


def report_path(csv_path: Path, output_dir: Path) -> Path:
    return output_dir / f"{csv_path.stem}-report.md"


def write_report(report: Report, csv_path: Path, output_dir: Path) -> Path:
    """Replace the report in one step, so that a half-written one is never seen."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = report_path(csv_path, output_dir)
    handle, name = tempfile.mkstemp(dir=output_dir, prefix=".", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(report.render(datetime.now()))
        # mkstemp makes the file private; a report is meant to be read on the host.
        temporary.chmod(0o644)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


@dataclass(frozen=True)
class FileVersion:
    """What tells two states of a file apart."""

    size: int
    modified_ns: int


def file_version(path: Path) -> FileVersion | None:
    """None if there is no such file (any more)."""
    try:
        found = path.stat()
    except OSError:
        return None
    return FileVersion(found.st_size, found.st_mtime_ns)


class Listener:
    def __init__(
        self,
        drop_zone: Path,
        output_dir: Path,
        process: Callable[[Path], Awaitable[Report]],
        wait_for_api: Callable[[], Awaitable[None]],
        *,
        poll_seconds: float = POLL_SECONDS,
    ) -> None:
        self._drop_zone = drop_zone
        self._output_dir = output_dir
        self._process = process
        self._wait_for_api = wait_for_api
        self._poll_seconds = poll_seconds
        self._seen: dict[Path, FileVersion] = {}
        # Guards against a file dated in the future, which stays newer than its report.
        self._reported: dict[Path, FileVersion] = {}
        self._failures: dict[Path, tuple[FileVersion, int]] = {}

    async def run(self) -> None:
        """Poll until cancelled."""
        self._drop_zone.mkdir(parents=True, exist_ok=True)
        logger.info("Watching %s", self._drop_zone)
        while True:
            await self.poll()
            await asyncio.sleep(self._poll_seconds)

    async def poll(self) -> None:
        """Look once and process the due files one after another."""
        try:
            due = self._due_files()
        except OSError as error:
            logger.error("Cannot list %s: %s", self._drop_zone, type(error).__name__)
            return
        for path, version in due:
            try:
                await self._wait_for_api()
            except ApiError as error:
                logger.warning("Not starting %s yet: %s", path.name, error)
                return
            if file_version(path) == version:
                await self._handle(path, version)

    def _due_files(self) -> list[tuple[Path, FileVersion]]:
        """CSV files that need a report and have not changed since the previous poll."""
        current = {}
        for path in sorted(self._drop_zone.iterdir()):
            if path.name.startswith(".") or path.suffix.lower() != ".csv" or not path.is_file():
                continue
            if version := file_version(path):
                current[path] = version
        previous, self._seen = self._seen, current
        return [
            (path, version)
            for path, version in current.items()
            if previous.get(path) == version and self._needs_report(path, version)
        ]

    def _needs_report(self, path: Path, version: FileVersion) -> bool:
        if self._failures.get(path) == (version, MAX_FILE_ATTEMPTS):
            return False
        report = file_version(report_path(path, self._output_dir))
        if report is None:
            return True
        return version.modified_ns > report.modified_ns and self._reported.get(path) != version

    async def _handle(self, path: Path, version: FileVersion) -> None:
        logger.info("Processing %s", path.name)
        try:
            report = await self._process(path)
            if file_version(path) != version:
                logger.info("%s changed while processed, report discarded", path.name)
                return
            target = write_report(report, path, self._output_dir)
        except EXPECTED_ERRORS as error:
            if file_version(path) is None:
                logger.info("%s was removed", path.name)
                return
            logger.error("Could not process %s: %s", path.name, error)
            self._count_failure(path, version)
        except Exception as error:
            # The message may quote row values, so only the kind and the place are logged.
            frames = "".join(traceback.format_tb(error.__traceback__))
            logger.error(
                "Unexpected %s while processing %s\n%s", type(error).__name__, path.name, frames
            )
            self._count_failure(path, version)
        else:
            self._reported[path] = version
            self._failures.pop(path, None)
            logger.info("Report written to %s", target)

    def _count_failure(self, path: Path, version: FileVersion) -> None:
        failed_version, count = self._failures.get(path, (version, 0))
        count = count + 1 if failed_version == version else 1
        self._failures[path] = (version, count)
        if count == MAX_FILE_ATTEMPTS:
            logger.error(
                "Giving up on %s after %d attempts until it changes or the service restarts",
                path.name,
                count,
            )
