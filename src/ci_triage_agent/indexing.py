"""Validated data contracts and token-aware chunking for the RAG index."""

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

MODEL_ID: Literal["nomic-ai/nomic-embed-text-v1.5"] = "nomic-ai/nomic-embed-text-v1.5"
MODEL_REVISION: Literal["e9b6763023c676ca8431644204f50c2b100d9aab"] = (
    "e9b6763023c676ca8431644204f50c2b100d9aab"
)
DOCUMENT_PREFIX: Literal["search_document: "] = "search_document: "
QUERY_PREFIX: Literal["search_query: "] = "search_query: "


class Tokenizer(Protocol):
    """Tokenizer behavior required by deterministic chunking."""

    def encode(self, text: str) -> list[int]:
        """Encode text into model token IDs."""

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode model token IDs into text."""


class DocumentSource(BaseModel):
    """Provenance and licensing metadata for an indexed document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    repository: str = Field(pattern=r"^[^/]+/[^/]+$")
    url: str = Field(pattern=r"^https?://")
    source_type: str = Field(min_length=1)
    license: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    path: str | None = Field(default=None, min_length=1)


class IndexDocument(BaseModel):
    """One source document before token-aware chunking."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source: DocumentSource
    content_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_content_digest(self) -> Self:
        """Ensure the digest identifies the exact indexed text."""
        expected = sha256_text(self.text)
        if self.content_digest != expected:
            raise ValueError("content_digest does not match document text")
        return self

    @classmethod
    def create(
        cls,
        *,
        document_id: str,
        title: str,
        text: str,
        source: DocumentSource,
    ) -> "IndexDocument":
        """Create a document and compute its content digest."""
        return cls(
            document_id=document_id,
            title=title,
            text=text,
            source=source,
            content_digest=sha256_text(text),
        )


class TextChunk(BaseModel):
    """A token-bounded chunk ready for embedding."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    index: int = Field(ge=0)
    text: str = Field(min_length=1)
    token_count: int = Field(gt=0)
    source: DocumentSource


class IndexManifest(BaseModel):
    """Versioned contract for one complete vector index."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    model_id: Literal["nomic-ai/nomic-embed-text-v1.5"] = MODEL_ID
    model_revision: Literal["e9b6763023c676ca8431644204f50c2b100d9aab"] = MODEL_REVISION
    runtime: Literal["sentence-transformers", "tei"]
    runtime_version: str = Field(min_length=1)
    dimension: Literal[768] = 768
    normalization: Literal["l2"] = "l2"
    document_prefix: Literal["search_document: "] = DOCUMENT_PREFIX
    query_prefix: Literal["search_query: "] = QUERY_PREFIX
    max_input_tokens: Literal[2048] = 2048
    chunk_tokens: Literal[1536] = 1536
    chunk_overlap_tokens: Literal[192] = 192
    corpus_version: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_runtime_version(self) -> Self:
        """Pin the production TEI runtime to the accepted version."""
        if self.runtime == "tei" and self.runtime_version != "1.10.1":
            raise ValueError("TEI runtime_version must be 1.10.1")
        return self


def sha256_text(text: str) -> str:
    """Return the normalized content hash used by document and corpus versions."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def corpus_version(documents: Sequence[IndexDocument]) -> str:
    """Build one stable digest over document content and source metadata."""
    if not documents:
        raise ValueError("corpus must contain at least one document")
    document_ids = [document.document_id for document in documents]
    if len(document_ids) != len(set(document_ids)):
        raise ValueError("corpus document_id values must be unique")
    digest = hashlib.sha256()
    for document in sorted(documents, key=lambda item: item.document_id):
        payload = (
            document.document_id,
            document.content_digest,
            json.dumps(document.source.model_dump(mode="json"), sort_keys=True),
        )
        digest.update("\0".join(payload).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def chunk_document(
    document: IndexDocument,
    tokenizer: Tokenizer,
    *,
    chunk_tokens: int = 1536,
    overlap_tokens: int = 192,
) -> tuple[TextChunk, ...]:
    """Split a document on model token boundaries, preferring semantic breaks."""
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must be between zero and chunk_tokens")

    token_ids = tokenizer.encode(document.text)
    if not token_ids:
        raise ValueError("document text must produce at least one token")
    preferred_boundaries = _preferred_token_boundaries(document.text, tokenizer)

    chunks: list[TextChunk] = []
    start = 0
    while start < len(token_ids):
        hard_end = min(start + chunk_tokens, len(token_ids))
        end = hard_end
        if hard_end < len(token_ids):
            semantic_end = next(
                (
                    boundary
                    for boundary in reversed(preferred_boundaries)
                    if start + 1 <= boundary <= hard_end
                ),
                None,
            )
            if semantic_end is not None and semantic_end - start >= overlap_tokens + 1:
                end = semantic_end

        chunk_text = tokenizer.decode(token_ids[start:end]).strip()
        if not chunk_text:
            raise ValueError("tokenizer produced an empty chunk")
        chunks.append(
            TextChunk(
                chunk_id=f"{document.document_id}:{len(chunks)}",
                document_id=document.document_id,
                index=len(chunks),
                text=chunk_text,
                token_count=end - start,
                source=document.source,
            )
        )
        if end == len(token_ids):
            break
        start = end - overlap_tokens

    return tuple(chunks)


def _preferred_token_boundaries(text: str, tokenizer: Tokenizer) -> tuple[int, ...]:
    matches = tuple(
        match.start()
        for match in re.finditer(r"(?:\n\s*\n|(?m:^#{1,6}\s))", text)
        if match.start() > 0
    )
    boundaries = {len(tokenizer.encode(text[:offset])) for offset in matches}
    return tuple(sorted(boundary for boundary in boundaries if boundary > 0))
