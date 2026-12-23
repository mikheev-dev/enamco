"""Settings from the environment (or `.env`) and fixed limits."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BATCH_SIZE = 20
MAX_LOCAL_ERRORS = 3
MAX_CONCURRENCY = 5
MAX_REQUESTS_PER_SECOND = 10
MAX_FIELD_LENGTH = 30
MAX_TURNS = 10
POLL_SECONDS = 3
MAX_FILE_ATTEMPTS = 3


class Settings(BaseSettings):
    """Environment variables win over `.env`, which sits in the repo root, one level up."""

    model_config = SettingsConfigDict(env_file="../.env", extra="ignore", hide_input_in_errors=True)

    anthropic_api_key: SecretStr = Field(min_length=1)
    loop_model: str = "claude-haiku-5-5"
    normalizer_model: str = "claude-haiku-5-5"
    api_server_url: str = "http://localhost:8080"
    # Relative to `agent/` for local runs; the Dockerfile sets the container's paths.
    drop_zone_dir: Path = Path("../drop-zone")
    output_dir: Path = Path("../output")
