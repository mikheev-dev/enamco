import asyncio
import logging
import os
import signal
from contextlib import nullcontext
from pathlib import Path

import pytest
from fakes import FakeAnthropic, FakeApi, message, tool_use

from expense_agent import __main__ as cli
from expense_agent.llm_client import LlmError

CSV = "date,description,amount,category,invoice_reference\n2025-03-01,Lunch,10,meals,\n"


def play_the_three_tools(request: dict):
    steps = ("normalize_batch", "validate_batch", "next_batch")
    return message(tool_use(steps[(len(request["messages"]) - 1) // 2]), stop_reason="tool_use")


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeAnthropic, FakeApi]:
    claude, api = FakeAnthropic(play_the_three_tools), FakeApi()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(cli.anthropic, "AsyncAnthropic", lambda **_: nullcontext(claude))
    monkeypatch.setattr(cli, "ValidationClient", lambda _: api.client)
    return claude, api


def csv_file(tmp_path: Path, content: str = CSV) -> Path:
    path = tmp_path / "trip.csv"
    path.write_text(content, encoding="utf-8")
    return path


def errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


def test_writes_the_report_next_to_the_name_of_the_input(tmp_path: Path, fakes):
    out = tmp_path / "new" / "out"

    code = cli.main([str(csv_file(tmp_path)), "--output-dir", str(out)])

    assert code == 0
    assert "| Approved | 1 |" in (out / "trip-report.md").read_text(encoding="utf-8")


def test_request_loggers_are_quiet(tmp_path: Path, fakes):
    cli.main([str(csv_file(tmp_path)), "--output-dir", str(tmp_path)])

    for name in ("anthropic", "httpx", "httpx2"):
        assert logging.getLogger(name).getEffectiveLevel() >= logging.WARNING


@pytest.mark.parametrize("content", [None, "wrong,columns\n1,2\n"])
def test_a_missing_or_malformed_file_gives_one_line_and_exit_code_1(
    tmp_path: Path, fakes, caplog: pytest.LogCaptureFixture, content: str | None
):
    path = tmp_path / "trip.csv" if content is None else csv_file(tmp_path, content)

    code = cli.main([str(path), "--output-dir", str(tmp_path)])

    assert code == 1
    [line] = errors(caplog)
    assert "trip.csv" in line
    assert "\n" not in line
    assert not (tmp_path / "trip-report.md").exists()


def test_claude_failure_gives_exit_code_1(tmp_path: Path, fakes, caplog: pytest.LogCaptureFixture):
    def down(request: dict):
        raise LlmError("Claude request failed: AuthenticationError (HTTP 401)")

    fakes[0]._reply = down

    code = cli.main([str(csv_file(tmp_path)), "--output-dir", str(tmp_path)])

    assert code == 1
    assert "HTTP 401" in errors(caplog)[0]


def test_missing_key_is_named_without_a_traceback(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    code = cli.main([str(csv_file(tmp_path)), "--output-dir", str(tmp_path)])

    assert code == 1
    [line] = errors(caplog)
    assert "anthropic_api_key" in line.lower()


def test_both_arguments_are_required(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit):
        cli.main(["trip.csv"])

    assert "--output-dir" in capsys.readouterr().err


def test_output_dir_without_a_file_is_refused(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit):
        cli.main(["--output-dir", "out"])

    assert "--output-dir" in capsys.readouterr().err


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    drop_zone, out = tmp_path / "drop-zone", tmp_path / "output"
    drop_zone.mkdir()
    monkeypatch.setenv("DROP_ZONE_DIR", str(drop_zone))
    monkeypatch.setenv("OUTPUT_DIR", str(out))
    monkeypatch.setattr(cli, "POLL_SECONDS", 0.01)
    return drop_zone, out


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_stops_the_service_without_a_partial_report(
    fakes, folders: tuple[Path, Path], signum: signal.Signals
):
    drop_zone, out = folders
    csv_file(drop_zone)

    async def hang(**_: object):
        os.kill(os.getpid(), signum)
        await asyncio.Event().wait()

    fakes[0].messages.create = hang

    assert cli.main([]) == 0
    assert list(out.glob("*")) == []


def test_the_service_processes_files_with_one_client_each(
    fakes, folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
):
    drop_zone, out = folders
    for name in ("a.csv", "b.csv"):
        (drop_zone / name).write_text(CSV, encoding="utf-8")
    clients = []
    monkeypatch.setattr(
        cli.anthropic,
        "AsyncAnthropic",
        lambda **_: clients.append(None) or nullcontext(fakes[0]),
    )

    def play(request: dict):
        reply = play_the_three_tools(request)
        if (out / "a-report.md").exists() and reply.content[0].name == "next_batch":
            asyncio.get_running_loop().call_later(0.1, os.kill, os.getpid(), signal.SIGTERM)
        return reply

    fakes[0]._reply = play

    assert cli.main([]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["a-report.md", "b-report.md"]
    assert len(clients) == 1
