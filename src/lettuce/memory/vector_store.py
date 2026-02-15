"""ChromaDB wrapper for memory embeddings.

Each character gets its own collection. Supports insert, query with metadata filters,
and deletion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import chromadb
import structlog

from .embedder import Embedder

log = structlog.get_logger()


@dataclass
class VectorResult:
    id: str
    content: str
    metadata: dict[str, Any]
    distance: float


class VectorStore:
    def __init__(self, persist_dir: str, embedder: Embedder):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._embedder = embedder
        self._collections: dict[str, chromadb.Collection] = {}

    def _get_collection(self, character_slug: str) -> chromadb.Collection:
        if character_slug not in self._collections:
            self._collections[character_slug] = self._client.get_or_create_collection(
                name=f"memories_{character_slug}",
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[character_slug]

    async def add(
        self,
        character_slug: str,
        memory_id: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        embedding: list[float] | None = None,
    ) -> None:
        """Add a memory to the vector store."""
        collection = self._get_collection(character_slug)

        if embedding is None:
            embedding = await self._embedder.embed_single(content)

        # ChromaDB metadata values must be str, int, float, or bool
        clean_meta = {}
        if metadata:
            for k, v in metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    clean_meta[k] = v
                elif v is not None:
                    clean_meta[k] = str(v)

        collection.upsert(
            ids=[memory_id],
            documents=[content],
            embeddings=[embedding],
            metadatas=[clean_meta] if clean_meta else None,
        )
        log.debug("vector_store_add", character=character_slug, memory_id=memory_id)

    async def query(
        self,
        character_slug: str,
        query_text: str,
        n_results: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[VectorResult]:
        """Query the vector store for similar memories."""
        collection = self._get_collection(character_slug)

        if collection.count() == 0:
            return []

        query_embedding = await self._embedder.embed_single(query_text)

        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, collection.count()),
        }
        if where:
            kwargs["where"] = where

        results = collection.query(**kwargs)

        items = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                items.append(
                    VectorResult(
                        id=doc_id,
                        content=results["documents"][0][i] if results["documents"] else "",
                        metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                        distance=results["distances"][0][i] if results["distances"] else 0.0,
                    )
                )
        return items

    async def delete(self, character_slug: str, memory_ids: list[str]) -> None:
        """Delete memories from the vector store."""
        if not memory_ids:
            return
        collection = self._get_collection(character_slug)
        collection.delete(ids=memory_ids)

    def count(self, character_slug: str) -> int:
        """Get the number of memories stored for a character."""
        collection = self._get_collection(character_slug)
        return collection.count()
