"""Embeddings through the OpenAI-compatible API (Gemini: model gemini-embedding-001, same AI Studio key).

gemini-embedding-001 is trained with Matryoshka representation learning: a 3072-dim vector can be cut to its first
768 values. Only the full 3072-dim output comes normalized, so every vector is L2-normalized here; search then uses
cosine distance on unit vectors.
"""

import math
from typing import Protocol

import openai

from app.db.types import VECTOR_DIMENSIONS
from app.llm import LlmNotConfigured, LlmRateLimited, LlmUnavailable


class Embedder(Protocol):
    model_name: str

    @property
    def enabled(self) -> bool: ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


def fit(vector: list[float], dimensions: int = VECTOR_DIMENSIONS) -> list[float]:
    """Cuts a Matryoshka vector to `dimensions` and normalizes it to unit length."""
    if len(vector) < dimensions:
        raise LlmUnavailable(f"Embedding has {len(vector)} dimensions, expected at least {dimensions}")
    head = vector[:dimensions]
    norm = math.sqrt(sum(v * v for v in head))
    if norm == 0:
        raise LlmUnavailable("Embedding is a zero vector")
    return [v / norm for v in head]


def ordered(data: list) -> list:
    """Embeddings in input order. Gemini's OpenAI-compatible endpoint leaves `index` empty (None) and returns them
    in input order already; OpenAI sets `index`, which may not match the list order."""
    if any(getattr(d, "index", None) is None for d in data):
        return list(data)
    return sorted(data, key=lambda d: d.index)


class OpenAICompatibleEmbedder:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0):
        self.model_name = model
        self._client = openai.AsyncOpenAI(base_url=base_url or None, api_key=api_key or "not-set", timeout=timeout,
                                          max_retries=1) if model else None
        self._send_dimensions = True

    @property
    def enabled(self) -> bool:
        return self._client is not None

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if self._client is None:
            raise LlmNotConfigured("EMBEDDING_MODEL is not set")
        if not texts:
            return []
        try:
            response = await self._create(texts)
        except openai.RateLimitError as exc:
            raise LlmRateLimited(str(exc)) from exc
        except openai.APIError as exc:
            raise LlmUnavailable(str(exc)) from exc
        data = ordered(response.data)
        if len(data) != len(texts):
            raise LlmUnavailable(f"Got {len(data)} embeddings for {len(texts)} texts")
        return [fit(list(d.embedding)) for d in data]

    async def _create(self, texts: list[str]):
        if self._send_dimensions:
            try:
                return await self._client.embeddings.create(model=self.model_name, input=texts, dimensions=VECTOR_DIMENSIONS)
            except openai.BadRequestError:
                # Some OpenAI-compatible providers reject `dimensions`; take the full vector and cut it in fit().
                self._send_dimensions = False
        return await self._client.embeddings.create(model=self.model_name, input=texts)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
