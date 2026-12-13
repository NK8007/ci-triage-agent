"""Provider profile configuration."""

from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderProfileName(StrEnum):
    """Available provider profiles."""

    FAKE = "fake"
    LOCAL = "local"
    API = "api"
    SELFHOSTED = "selfhosted"


class CheckpointBackend(StrEnum):
    """Available graph checkpoint storage."""

    SQLITE = "sqlite"
    POSTGRES = "postgres"


class EmbeddingRuntimeName(StrEnum):
    """Approved embedding runtimes."""

    SENTENCE_TRANSFORMERS = "sentence-transformers"
    TEI = "tei"


class FakeProfile(BaseModel):
    """Deterministic profile used by tests and ordinary CI."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: ProviderProfileName = ProviderProfileName.FAKE


class OpenAICompatibleProfile(BaseModel):
    """Configuration shared by OpenAI-compatible chat providers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_key: SecretStr | None = None
    timeout_seconds: float = Field(default=60.0, gt=0)
    context_window: int = Field(default=32_768, gt=0)
    max_output_tokens: int = Field(default=2_048, gt=0)
    supports_tool_calling: bool = False
    supports_structured_output: bool = False


class TeiProfile(BaseModel):
    """Connection settings for a TEI 1.10.1 embedding server."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = Field(min_length=1)
    api_key: SecretStr | None = None
    timeout_seconds: float = Field(default=30.0, gt=0)


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="CTA_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    profile: ProviderProfileName = ProviderProfileName.FAKE
    embedding_runtime: EmbeddingRuntimeName = EmbeddingRuntimeName.SENTENCE_TRANSFORMERS
    tei: TeiProfile = Field(default_factory=lambda: TeiProfile(base_url="http://localhost:8080"))
    fake: FakeProfile = Field(default_factory=FakeProfile)
    local: OpenAICompatibleProfile = Field(
        default_factory=lambda: OpenAICompatibleProfile(
            base_url="http://localhost:11434/v1",
            model="qwen3:4b",
        )
    )
    api: OpenAICompatibleProfile | None = None
    selfhosted: OpenAICompatibleProfile | None = None
    github_token: SecretStr | None = None
    checkpoint_backend: CheckpointBackend = CheckpointBackend.SQLITE
    database_url: SecretStr | None = None
    tracing_enabled: bool = False
    mlflow_tracking_uri: str | None = None
    mlflow_experiment: str = "ci-triage-agent"
    input_cost_per_million_tokens: float = Field(default=0.0, ge=0.0)
    output_cost_per_million_tokens: float = Field(default=0.0, ge=0.0)
    judge: OpenAICompatibleProfile | None = None
    model_eval_max_cases: int = Field(default=30, ge=1)
    model_eval_max_judge_cost_usd: float = Field(default=1.0, gt=0.0)
    model_eval_judge_input_cost_per_million_tokens: float = Field(default=0.0, ge=0.0)
    model_eval_judge_output_cost_per_million_tokens: float = Field(default=0.0, ge=0.0)
    index_dir: Path = Path("data/index")
    mcp_database_path: Path = Path(".cta/mcp.sqlite")
    mcp_http_host: str = "127.0.0.1"
    mcp_http_port: int = Field(default=8001, ge=1, le=65535)
    mcp_http_path: str = "/mcp"
    mcp_session_idle_timeout: float = Field(default=1800.0, gt=0)
    supervisor_enabled: bool = False
    supervisor_max_steps: int = Field(default=2, ge=1, le=10)
    supervisor_timeout_seconds: float = Field(default=120.0, gt=0)

    @model_validator(mode="after")
    def validate_selected_profile(self) -> Self:
        """Require configuration for profiles that do not have a built-in default."""
        if self.profile is ProviderProfileName.API and self.api is None:
            raise ValueError("the api profile requires api configuration")
        if self.profile is ProviderProfileName.SELFHOSTED and self.selfhosted is None:
            raise ValueError("the selfhosted profile requires selfhosted configuration")
        if self.checkpoint_backend is CheckpointBackend.POSTGRES and self.database_url is None:
            raise ValueError("the postgres checkpoint backend requires database_url")
        if (
            self.judge is not None
            and self.model_eval_judge_input_cost_per_million_tokens
            + self.model_eval_judge_output_cost_per_million_tokens
            <= 0
        ):
            raise ValueError("judge configuration requires non-zero token pricing")
        return self

    @property
    def active_profile(self) -> FakeProfile | OpenAICompatibleProfile:
        """Return the configuration for the selected provider profile."""
        match self.profile:
            case ProviderProfileName.FAKE:
                return self.fake
            case ProviderProfileName.LOCAL:
                return self.local
            case ProviderProfileName.API:
                if self.api is None:
                    raise RuntimeError("api profile was not configured")
                return self.api
            case ProviderProfileName.SELFHOSTED:
                if self.selfhosted is None:
                    raise RuntimeError("selfhosted profile was not configured")
                return self.selfhosted
