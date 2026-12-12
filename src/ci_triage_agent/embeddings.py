"""Embedding adapters for the versioned RAG index."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import MethodType, TracebackType
from typing import Literal, Protocol, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field

from ci_triage_agent.indexing import (
    DOCUMENT_PREFIX,
    MODEL_ID,
    MODEL_REVISION,
    QUERY_PREFIX,
)

Embedding = tuple[float, ...]


class SentenceTransformerLike(Protocol):
    """Subset of the Sentence Transformers model API used by the adapter."""

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> Sequence[Sequence[float]]:
        """Encode text with the configured model."""


ModelLoader = Callable[[str, str], SentenceTransformerLike]


class _NomicAttentionModel(Protocol):
    dtype: object


class EmbeddingsProvider(Protocol):
    """Provider-neutral embedding contract."""

    def embed_documents(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Embed document text with the document prefix."""

    def embed_queries(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Embed query text with the query prefix."""


class TeiInfo(BaseModel):
    """Minimal TEI server metadata required by the embedding contract."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    model_id: str
    model_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    version: str
    max_input_length: int = Field(gt=0)


class TeiEmbeddingsError(RuntimeError):
    """A safe TEI transport or contract error."""


@dataclass(frozen=True)
class TeiConfiguration:
    """Connection configuration for the independently hosted TEI runtime."""

    base_url: str
    timeout_seconds: float = 30.0
    api_key: str | None = None


class SentenceTransformersEmbeddings:
    """Validated local Sentence Transformers embedding adapter."""

    dimension = 768
    norm_tolerance = 1e-5
    runtime: Literal["sentence-transformers"] = "sentence-transformers"

    def __init__(
        self,
        *,
        batch_size: int = 16,
        model_loader: ModelLoader | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self._model_loader = model_loader
        self._model: SentenceTransformerLike | None = None

    def embed_documents(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Embed document chunks using the pinned Nomic document prefix."""
        return self._embed(texts, DOCUMENT_PREFIX)

    def embed_queries(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Embed retrieval queries using the pinned Nomic query prefix."""
        return self._embed(texts, QUERY_PREFIX)

    @property
    def runtime_version(self) -> str:
        """Return the installed Sentence Transformers version."""
        from importlib.metadata import version

        return version("sentence-transformers")

    def _embed(self, texts: Sequence[str], prefix: str) -> tuple[Embedding, ...]:
        if not texts:
            return ()
        if any(not text.strip() for text in texts):
            raise ValueError("embedding input must not contain blank text")

        rows = self._get_model().encode(
            [prefix + text for text in texts],
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if len(rows) != len(texts):
            raise ValueError("embedding model returned an unexpected row count")
        return tuple(_validate_vector(row) for row in rows)

    def _get_model(self) -> SentenceTransformerLike:
        if self._model is None:
            loader = self._model_loader or _load_sentence_transformer
            self._model = loader(MODEL_ID, MODEL_REVISION)
        return self._model


class TeiEmbeddings:
    """Validated HTTP adapter for TEI 1.10.1."""

    runtime: Literal["tei"] = "tei"
    runtime_version = "1.10.1"

    def __init__(
        self,
        configuration: TeiConfiguration,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not configuration.base_url.strip():
            raise ValueError("TEI base_url must not be blank")
        if configuration.timeout_seconds <= 0:
            raise ValueError("TEI timeout_seconds must be positive")
        headers = {"Content-Type": "application/json"}
        if configuration.api_key:
            headers["Authorization"] = f"Bearer {configuration.api_key}"
        self._client = httpx.Client(
            base_url=configuration.base_url.rstrip("/"),
            timeout=configuration.timeout_seconds,
            headers=headers,
            transport=transport,
        )
        self._validated = False

    def close(self) -> None:
        """Close the reusable HTTP client."""
        self._client.close()

    def __enter__(self) -> "TeiEmbeddings":
        self._client.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._client.__exit__(exc_type, exc_value, traceback)

    def embed_documents(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Embed document chunks using the approved TEI runtime."""
        return self._embed(texts, DOCUMENT_PREFIX)

    def embed_queries(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Embed retrieval queries using the approved TEI runtime."""
        return self._embed(texts, QUERY_PREFIX)

    def validate_runtime(self) -> TeiInfo:
        """Validate TEI version, model and maximum input length."""
        try:
            response = self._client.get("/info")
            response.raise_for_status()
            info = TeiInfo.model_validate_json(response.content)
        except (httpx.HTTPError, ValueError) as exc:
            raise TeiEmbeddingsError("TEI runtime info is unavailable or invalid") from exc
        if info.version != self.runtime_version:
            raise TeiEmbeddingsError(
                f"TEI runtime must be {self.runtime_version}, got {info.version}"
            )
        if info.model_id != MODEL_ID:
            raise TeiEmbeddingsError(f"TEI model must be {MODEL_ID}, got {info.model_id}")
        if info.model_sha != MODEL_REVISION:
            raise TeiEmbeddingsError(
                f"TEI model revision must be {MODEL_REVISION}, got {info.model_sha}"
            )
        if info.max_input_length < 2048:
            raise TeiEmbeddingsError("TEI max_input_length must be at least 2048")
        self._validated = True
        return info

    def _embed(self, texts: Sequence[str], prefix: str) -> tuple[Embedding, ...]:
        if not texts:
            return ()
        if any(not text.strip() for text in texts):
            raise ValueError("embedding input must not contain blank text")
        if not self._validated:
            self.validate_runtime()
        try:
            response = self._client.post(
                "/embed",
                json={"inputs": [prefix + text for text in texts], "normalize": True},
            )
            response.raise_for_status()
            rows = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise TeiEmbeddingsError("TEI embedding request failed") from exc
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise TeiEmbeddingsError("TEI returned an unexpected row count")
        return tuple(_validate_vector(row) for row in rows)


def _validate_vector(row: Sequence[float]) -> Embedding:
    try:
        vector = tuple(float(value) for value in row)
    except (TypeError, ValueError) as exc:
        raise ValueError("embedding vector must contain numeric values") from exc
    if len(vector) != 768:
        raise ValueError(f"embedding dimension must be 768, got {len(vector)}")
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("embedding vector must contain only finite values")
    norm = math.sqrt(sum(value * value for value in vector))
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=1e-5):
        raise ValueError(f"embedding vector must be L2 normalized, got norm {norm}")
    return vector


def _load_sentence_transformer(model_id: str, revision: str) -> SentenceTransformerLike:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_id,
        revision=revision,
        trust_remote_code=True,
    )
    for module in model.modules():
        if module.__class__.__name__ == "NomicBertModel" and not hasattr(
            module, "get_extended_attention_mask"
        ):
            module.get_extended_attention_mask = MethodType(_nomic_extended_attention_mask, module)
    return cast("SentenceTransformerLike", model)


def _nomic_extended_attention_mask(
    self: object,
    attention_mask: object,
    input_shape: tuple[int, ...],
    device: object = None,
    dtype: object = None,
) -> object:
    import torch

    model = cast("_NomicAttentionModel", self)
    mask = cast("torch.Tensor", attention_mask)
    mask_dtype = cast("torch.dtype | None", dtype) or cast("torch.dtype", model.dtype)
    if mask.dim() == 3:
        extended_mask = mask[:, None, :, :]
    elif mask.dim() == 2:
        extended_mask = mask[:, None, None, :]
    else:
        raise ValueError(
            f"Wrong shape for input_ids (shape {input_shape}) or attention_mask "
            f"(shape {mask.shape})"
        )
    return (1.0 - extended_mask.to(dtype=mask_dtype)) * torch.finfo(mask_dtype).min
