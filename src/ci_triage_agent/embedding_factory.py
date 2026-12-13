"""Factory for the two approved Nomic embedding runtimes."""

from ci_triage_agent.config import EmbeddingRuntimeName, Settings
from ci_triage_agent.embeddings import (
    EmbeddingsProvider,
    SentenceTransformersEmbeddings,
    TeiConfiguration,
    TeiEmbeddings,
)


def create_embeddings(settings: Settings) -> EmbeddingsProvider:
    """Create one embedding adapter without coupling it to the chat profile."""
    if settings.embedding_runtime is EmbeddingRuntimeName.SENTENCE_TRANSFORMERS:
        return SentenceTransformersEmbeddings()
    return TeiEmbeddings(
        TeiConfiguration(
            base_url=settings.tei.base_url,
            timeout_seconds=settings.tei.timeout_seconds,
            api_key=settings.tei.api_key.get_secret_value() if settings.tei.api_key else None,
        )
    )
