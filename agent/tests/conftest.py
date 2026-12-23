import pytest

from expense_agent.config import Settings


@pytest.fixture(autouse=True)
def isolate_settings(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never read the developer's `.env` or shell configuration.

    The evaluation is the exception: it calls the real Claude.
    """
    if request.node.get_closest_marker("e2e"):
        return
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
