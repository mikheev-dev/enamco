from pathlib import Path

import pytest
from pydantic import ValidationError

from expense_agent import config
from expense_agent.config import Settings


def test_defaults_apply_when_only_the_key_is_set(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    settings = Settings()

    assert settings.loop_model == "claude-haiku-5-5"
    assert settings.normalizer_model == "claude-haiku-5-5"
    assert settings.api_server_url == "http://localhost:8080"
    assert settings.drop_zone_dir == Path("../drop-zone")
    assert settings.output_dir == Path("../output")


def test_key_is_not_revealed_by_repr(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    settings = Settings()

    assert "test-key" not in repr(settings)
    assert settings.anthropic_api_key.get_secret_value() == "test-key"


@pytest.mark.parametrize("key", [None, ""])
def test_missing_or_empty_key_fails_naming_the_field(
    monkeypatch: pytest.MonkeyPatch, key: str | None
):
    if key is not None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", key)

    with pytest.raises(ValidationError, match="anthropic_api_key"):
        Settings()


def test_environment_wins_over_env_file_and_unknown_keys_are_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    env_file = tmp_path / "settings.env"
    env_file.write_text(
        "ANTHROPIC_API_KEY=file-key\n"
        "LOOP_MODEL=file-loop\n"
        "NORMALIZER_MODEL=file-normalizer\n"
        "UNRELATED=1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("NORMALIZER_MODEL", "env-normalizer")

    settings = Settings(_env_file=env_file)

    assert settings.anthropic_api_key.get_secret_value() == "file-key"
    assert settings.loop_model == "file-loop"
    assert settings.normalizer_model == "env-normalizer"


def test_tests_are_isolated_from_the_real_env_file():
    assert Settings.model_config["env_file"] is None


def test_limits():
    assert config.BATCH_SIZE == 20
    assert config.MAX_LOCAL_ERRORS == 3
    assert config.MAX_CONCURRENCY == 5
    assert config.MAX_REQUESTS_PER_SECOND == 10
    assert config.MAX_FIELD_LENGTH == 30
    assert config.MAX_TURNS == 10
    assert config.MAX_FILE_ATTEMPTS == 3
    assert config.POLL_SECONDS == 3


def test_directories_come_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("DROP_ZONE_DIR", "/app/drop-zone")
    monkeypatch.setenv("OUTPUT_DIR", "/app/output")

    settings = Settings()

    assert (settings.drop_zone_dir, settings.output_dir) == (
        Path("/app/drop-zone"),
        Path("/app/output"),
    )
