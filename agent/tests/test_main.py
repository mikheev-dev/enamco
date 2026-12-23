import logging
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
