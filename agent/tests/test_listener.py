import asyncio
import logging
import os
import stat
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from expense_agent import listener as listener_module
from expense_agent.csv_reader import CsvFormatError
from expense_agent.listener import Listener, write_report
from expense_agent.llm_client import LlmError
from expense_agent.report import Report
from expense_agent.validation_client import ApiError

SECOND = 1_000_000_000


class Service:
    """A listener over temporary directories with a recording stand-in for the agent."""

    def __init__(self, root: Path) -> None:
        self.drop_zone = root / "drop-zone"
        self.output = root / "output"
        self.drop_zone.mkdir()
        self.processed: list[str] = []
        self.api_checks = 0
        self.on_process: Callable[[Path], None] = lambda _: None
        self.api_error: ApiError | None = None
        self.listener = Listener(self.drop_zone, self.output, self.process, self.wait_for_api)

    async def process(self, path: Path) -> Report:
        self.processed.append(path.name)
        self.on_process(path)
        return Report(path.name)

    async def wait_for_api(self) -> None:
        self.api_checks += 1
        if self.api_error:
            raise self.api_error

    def put(self, name: str, content: str = "data", *, age: int = 100) -> Path:
        """A file last modified `age` seconds ago."""
        path = self.drop_zone / name
        path.write_text(content, encoding="utf-8")
        modified = time.time_ns() - age * SECOND
        os.utime(path, ns=(modified, modified))
        return path

    async def polls(self, count: int = 2) -> list[str]:
        """The files processed during `count` polls."""
        before = len(self.processed)
        for _ in range(count):
            await self.listener.poll()
        return self.processed[before:]

    def reports(self) -> list[str]:
        return sorted(p.name for p in self.output.iterdir()) if self.output.exists() else []


@pytest.fixture
def service(tmp_path: Path) -> Service:
    return Service(tmp_path)


def fail_with(error: BaseException) -> Callable[[Path], None]:
    def fail(_: Path) -> None:
        raise error

    return fail


async def test_a_new_file_is_processed_once_it_is_stable(service: Service):
    service.put("trip.csv")

    assert await service.polls(1) == []
    assert await service.polls(1) == ["trip.csv"]
    assert service.reports() == ["trip-report.md"]


async def test_an_unchanged_file_is_not_processed_again(service: Service):
    service.put("trip.csv")
    await service.polls()

    assert await service.polls(3) == []


async def test_a_restart_does_not_process_a_reported_file_again(service: Service):
    service.put("trip.csv")
    await service.polls()
    restarted = Listener(service.drop_zone, service.output, service.process, service.wait_for_api)

    await restarted.poll()
    await restarted.poll()

    assert service.processed == ["trip.csv"]


async def test_an_updated_file_is_processed_again(service: Service):
    service.put("trip.csv")
    await service.polls()

    service.put("trip.csv", "new data", age=-10)

    assert await service.polls() == ["trip.csv"]


async def test_a_deleted_report_is_made_again(service: Service):
    service.put("trip.csv")
    await service.polls()

    (service.output / "trip-report.md").unlink()

    assert await service.polls() == ["trip.csv"]


async def test_a_file_dated_in_the_future_is_processed_only_once(service: Service):
    service.put("trip.csv", age=-3600)

    assert await service.polls(5) == ["trip.csv"]


async def test_a_file_still_being_copied_waits_until_it_stops_changing(service: Service):
    service.put("trip.csv", "da", age=100)
    assert await service.polls(1) == []
    service.put("trip.csv", "data, more", age=100)
    assert await service.polls(1) == []
    service.put("trip.csv", "data, more", age=90)
    assert await service.polls(1) == []

    assert await service.polls(1) == ["trip.csv"]


async def test_only_visible_csv_files_are_picked_up(service: Service):
    service.put("b.CSV")
    service.put("a.csv")
    service.put(".hidden.csv")
    service.put("notes.txt")
    (service.drop_zone / "folder.csv").mkdir()

    assert await service.polls() == ["a.csv", "b.CSV"]


async def test_a_file_changed_while_processed_gives_no_report_until_the_next_run(
    service: Service,
):
    service.put("trip.csv")

    def change_once(path: Path) -> None:
        service.on_process = lambda _: None
        service.put(path.name, "changed", age=50)

    service.on_process = change_once
    await service.polls()
    assert service.reports() == []

    assert await service.polls() == ["trip.csv"]
    assert service.reports() == ["trip-report.md"]


async def test_a_file_removed_while_processed_gives_no_report(service: Service):
    service.put("trip.csv")
    service.on_process = Path.unlink

    await service.polls()

    assert service.reports() == []


async def test_a_file_that_vanishes_before_reading_is_not_an_error(
    service: Service, caplog: pytest.LogCaptureFixture
):
    service.put("trip.csv")

    def vanish(path: Path) -> None:
        path.unlink()
        path.open()

    service.on_process = vanish
    await service.polls()

    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []


@pytest.mark.parametrize(
    "error",
    [
        CsvFormatError("bad"),
        LlmError("down"),
        ApiError("down", retryable=True),
        PermissionError("denied"),
        RuntimeError("surprise"),
    ],
)
async def test_a_failing_file_is_tried_3_times_and_stops_nothing_else(
    service: Service, error: Exception, caplog: pytest.LogCaptureFixture
):
    service.put("bad.csv")
    service.put("good.csv")

    def fail_bad(path: Path) -> None:
        if path.name == "bad.csv":
            raise error

    service.on_process = fail_bad

    processed = await service.polls(8)

    assert processed.count("bad.csv") == 3
    assert processed.count("good.csv") == 1
    assert service.reports() == ["good-report.md"]
    assert sum("Giving up on bad.csv" in r.getMessage() for r in caplog.records) == 1


async def test_a_changed_file_gets_3_new_attempts(service: Service):
    service.put("trip.csv")
    service.on_process = fail_with(CsvFormatError("bad"))
    await service.polls(6)

    service.put("trip.csv", "other data", age=50)

    assert len(await service.polls(6)) == 3


async def test_the_message_of_an_unexpected_error_is_not_logged(
    service: Service, caplog: pytest.LogCaptureFixture
):
    service.put("trip.csv")
    service.on_process = fail_with(ValueError("SECRET row value"))

    await service.polls()

    assert "SECRET" not in caplog.text
    assert "ValueError" in caplog.text
    assert "test_listener.py" in caplog.text


async def test_cancellation_is_not_treated_as_a_failure(service: Service):
    service.put("trip.csv")
    service.on_process = fail_with(asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await service.polls()

    assert service.reports() == []


async def test_waiting_for_the_api_is_not_an_attempt(service: Service):
    service.put("trip.csv")
    service.api_error = ApiError("not ready", retryable=True)

    assert await service.polls(6) == []
    assert service.api_checks == 5

    service.api_error = None
    service.on_process = fail_with(LlmError("down"))
    assert len(await service.polls(6)) == 3


async def test_a_missing_drop_zone_does_not_stop_the_service(
    service: Service, caplog: pytest.LogCaptureFixture
):
    service.drop_zone.rmdir()

    await service.polls(1)

    assert "FileNotFoundError" in caplog.text


async def test_run_creates_the_drop_zone_and_keeps_polling(service: Service):
    service.drop_zone.rmdir()
    listener = Listener(
        service.drop_zone, service.output, service.process, service.wait_for_api, poll_seconds=0
    )
    task = asyncio.create_task(listener.run())
    await asyncio.sleep(0)
    service.put("trip.csv")

    async with asyncio.timeout(5):
        while not service.reports():  # noqa: ASYNC110
            await asyncio.sleep(0.01)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


def test_report_is_written_into_a_new_directory_and_readable_by_others(tmp_path: Path):
    path = write_report(Report("trip.csv"), tmp_path / "trip.csv", tmp_path / "new" / "out")

    assert path == tmp_path / "new" / "out" / "trip-report.md"
    assert path.read_text(encoding="utf-8").startswith("# Expense Report: trip.csv")
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    assert list(path.parent.iterdir()) == [path]


def test_a_failed_write_keeps_the_old_report_and_leaves_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    old = tmp_path / "trip-report.md"
    old.write_text("old", encoding="utf-8")

    def refuse(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(listener_module.os, "replace", refuse)

    with pytest.raises(OSError):
        write_report(Report("trip.csv"), tmp_path / "trip.csv", tmp_path)

    assert list(tmp_path.iterdir()) == [old]
    assert old.read_text(encoding="utf-8") == "old"
