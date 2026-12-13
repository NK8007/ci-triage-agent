import pytest
from pydantic import SecretStr, ValidationError

from ci_triage_agent.config import (
    CheckpointBackend,
    EmbeddingRuntimeName,
    OpenAICompatibleProfile,
    ProviderProfileName,
    Settings,
)


def test_default_settings_select_fake_profile() -> None:
    settings = Settings()

    assert settings.profile is ProviderProfileName.FAKE
    assert settings.active_profile is settings.fake


def test_local_profile_has_openai_compatible_defaults() -> None:
    settings = Settings(profile=ProviderProfileName.LOCAL)

    assert settings.active_profile is settings.local
    assert settings.local.base_url == "http://localhost:11434/v1"
    assert settings.local.model == "qwen3:4b"


def test_judge_requires_non_zero_token_pricing() -> None:
    with pytest.raises(ValidationError, match="non-zero token pricing"):
        Settings(
            judge=OpenAICompatibleProfile(
                base_url="https://judge.example/v1",
                model="judge-model",
            )
        )


def test_embedding_runtime_is_independent_from_chat_profile() -> None:
    settings = Settings(
        profile=ProviderProfileName.FAKE,
        embedding_runtime=EmbeddingRuntimeName.TEI,
    )

    assert settings.profile is ProviderProfileName.FAKE
    assert settings.embedding_runtime is EmbeddingRuntimeName.TEI


def test_api_profile_requires_configuration() -> None:
    with pytest.raises(ValidationError, match="the api profile requires api configuration"):
        Settings(profile=ProviderProfileName.API)


def test_configured_api_profile_is_active() -> None:
    settings = Settings(
        profile=ProviderProfileName.API,
        api=OpenAICompatibleProfile(
            base_url="https://api.example.test/v1",
            model="triage-model",
            api_key=SecretStr("secret"),
        ),
    )

    assert settings.active_profile is settings.api
    assert settings.api is not None
    assert settings.api.api_key is not None
    assert settings.api.api_key.get_secret_value() == "secret"


def test_selected_profile_can_come_from_prefixed_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CTA_PROFILE", "local")

    settings = Settings()

    assert settings.active_profile is settings.local


@pytest.mark.parametrize("profile", [ProviderProfileName.API, ProviderProfileName.SELFHOSTED])
def test_remote_profiles_require_explicit_configuration(
    profile: ProviderProfileName,
) -> None:
    with pytest.raises(ValidationError, match=f"the {profile.value} profile requires"):
        Settings(profile=profile)


def test_default_checkpoint_backend_is_sqlite() -> None:
    assert Settings().checkpoint_backend is CheckpointBackend.SQLITE


def test_postgres_checkpoint_requires_database_url() -> None:
    with pytest.raises(ValidationError, match="requires database_url"):
        Settings(checkpoint_backend=CheckpointBackend.POSTGRES)
