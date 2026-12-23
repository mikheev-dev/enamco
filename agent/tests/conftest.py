import pytest

from expense_agent.config import Settings


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never read the developer's `.env` or shell configuration."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in ("ANTHROPIC_API_KEY", "LOOP_MODEL", "NORMALIZER_MODEL", "API_SERVER_URL"):
        monkeypatch.delenv(name, raising=False)
