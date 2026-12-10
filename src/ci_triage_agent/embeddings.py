"""Embedding adapters for the versioned RAG index."""

import math
from collections.abc import Callable, Sequence
from types import MethodType
from typing import Protocol, cast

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


class SentenceTransformersEmbeddings:
    """Validated local Sentence Transformers embedding adapter."""

    dimension = 768
    norm_tolerance = 1e-5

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
        return tuple(self._validate_vector(row) for row in rows)

    def _get_model(self) -> SentenceTransformerLike:
        if self._model is None:
            loader = self._model_loader or _load_sentence_transformer
            self._model = loader(MODEL_ID, MODEL_REVISION)
        return self._model

    def _validate_vector(self, row: Sequence[float]) -> Embedding:
        vector = tuple(float(value) for value in row)
        if len(vector) != self.dimension:
            raise ValueError(f"embedding dimension must be {self.dimension}, got {len(vector)}")
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("embedding vector must contain only finite values")
        norm = math.sqrt(sum(value * value for value in vector))
        if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=self.norm_tolerance):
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
