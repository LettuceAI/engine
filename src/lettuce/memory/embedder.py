"""Sentence-transformer embedding pipeline.

Wraps model loading and provides sync/async batch encoding for memories,
conversation turns, and queries.
"""

from __future__ import annotations

import asyncio
from functools import lru_cache

import numpy as np
import structlog

log = structlog.get_logger()

# Lazy-loaded global to avoid re-loading the model
_model = None
_model_name = None


def _get_model(model_name: str):
    global _model, _model_name
    if _model is None or _model_name != model_name:
        from sentence_transformers import SentenceTransformer

        log.info("loading_embedding_model", model=model_name)
        _model = SentenceTransformer(model_name)
        _model_name = model_name
    return _model


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            model = _get_model(self.model_name)
            self._dimension = model.get_sentence_embedding_dimension()
        return self._dimension

    def warmup(self) -> None:
        """Eagerly load the model so it's ready before first use."""
        _get_model(self.model_name)
        _ = self.dimension

    def embed_sync(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts synchronously. Returns shape (n, dim)."""
        if not texts:
            return np.empty((0, self.dimension))
        model = _get_model(self.model_name)
        return model.encode(texts, show_progress_bar=False, convert_to_numpy=True)

    async def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts asynchronously (runs in thread pool)."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed_sync, texts)

    async def embed_single(self, text: str) -> list[float]:
        """Embed a single text, returning a flat list of floats (for ChromaDB)."""
        result = await self.embed([text])
        return result[0].tolist()
