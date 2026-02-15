"""Hybrid memory retrieval: dense (ChromaDB) + sparse (BM25) + graph + RRF.

Combines multiple retrieval signals into a single ranked list using
Reciprocal Rank Fusion. Includes recency boost and random surfacing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import structlog
from rank_bm25 import BM25Okapi

from .models import Memory
from .vector_store import VectorStore
from .sqlite_store import SQLiteMemoryStore
from ..knowledge.graph import KnowledgeGraph

log = structlog.get_logger()


@dataclass
class RetrievalConfig:
    max_results: int = 15
    dense_weight: float = 0.5
    bm25_weight: float = 0.3
    graph_weight: float = 0.2
    recency_boost_hours: float = 2.0
    random_surface_probability: float = 0.05
    rrf_k: int = 60  # RRF constant


class HybridRetriever:
    def __init__(
        self,
        vector_store: VectorStore,
        sqlite_store: SQLiteMemoryStore,
        knowledge_graph: KnowledgeGraph,
        character_slug: str,
        config: RetrievalConfig | None = None,
    ):
        self._vector_store = vector_store
        self._sqlite_store = sqlite_store
        self._graph = knowledge_graph
        self._slug = character_slug
        self._config = config or RetrievalConfig()

        # BM25 corpus — rebuilt periodically
        self._bm25: BM25Okapi | None = None
        self._bm25_memories: list[Memory] = []

    async def build_bm25_index(self) -> None:
        """Build/rebuild the BM25 index from all memories."""
        all_memories = await self._sqlite_store.get_all_memories(limit=5000)
        if not all_memories:
            self._bm25 = None
            self._bm25_memories = []
            return

        tokenized = [m.content.lower().split() for m in all_memories]
        self._bm25 = BM25Okapi(tokenized)
        self._bm25_memories = all_memories
        log.debug("bm25_index_built", corpus_size=len(all_memories))

    async def retrieve(
        self,
        query: str,
        entities: list[str] | None = None,
        max_results: int | None = None,
    ) -> list[Memory]:
        """Retrieve memories using hybrid search with RRF fusion."""
        n = max_results or self._config.max_results

        # Run retrieval signals in parallel conceptually (all are fast)
        dense_results = await self._dense_retrieve(query, n * 2)
        bm25_results = self._bm25_retrieve(query, n * 2)
        graph_results = self._graph_retrieve(entities or [], n)

        # Reciprocal Rank Fusion
        scores: dict[str, float] = {}
        k = self._config.rrf_k

        # Dense scores
        for rank, mem in enumerate(dense_results):
            rrf = 1.0 / (k + rank + 1)
            scores[mem.id] = scores.get(mem.id, 0) + self._config.dense_weight * rrf

        # BM25 scores
        for rank, mem in enumerate(bm25_results):
            rrf = 1.0 / (k + rank + 1)
            scores[mem.id] = scores.get(mem.id, 0) + self._config.bm25_weight * rrf

        # Graph scores
        for rank, mem in enumerate(graph_results):
            rrf = 1.0 / (k + rank + 1)
            scores[mem.id] = scores.get(mem.id, 0) + self._config.graph_weight * rrf

        # Recency boost
        now = datetime.now(timezone.utc)
        all_memories = {m.id: m for m in dense_results + bm25_results + graph_results}
        for mem_id, mem in all_memories.items():
            hours_ago = (now - mem.last_accessed).total_seconds() / 3600
            if hours_ago < self._config.recency_boost_hours:
                recency_bonus = 0.1 * (1 - hours_ago / self._config.recency_boost_hours)
                scores[mem_id] = scores.get(mem_id, 0) + recency_bonus

        # Sort by RRF score
        ranked_ids = sorted(scores.keys(), key=lambda mid: scores[mid], reverse=True)

        # Build result list
        results = []
        for mem_id in ranked_ids[:n]:
            if mem_id in all_memories:
                mem = all_memories[mem_id]
                mem.relevance_score = scores[mem_id]
                results.append(mem)

        # Random surfacing — small chance to include an unexpected memory
        if (
            random.random() < self._config.random_surface_probability
            and self._bm25_memories
        ):
            random_mem = random.choice(self._bm25_memories)
            if random_mem.id not in {m.id for m in results}:
                random_mem.relevance_score = 0.01
                results.append(random_mem)
                log.debug("random_memory_surfaced", memory_id=random_mem.id)

        # Update access counts
        for mem in results:
            mem.access_count += 1
            mem.last_accessed = now
            await self._sqlite_store.update_memory(mem)

        return results

    async def _dense_retrieve(self, query: str, n: int) -> list[Memory]:
        """Dense retrieval via ChromaDB."""
        vector_results = await self._vector_store.query(self._slug, query, n_results=n)

        memories = []
        for vr in vector_results:
            mem = await self._sqlite_store.get_memory(vr.id)
            if mem and not mem.is_contradicted:
                memories.append(mem)

        return memories

    def _bm25_retrieve(self, query: str, n: int) -> list[Memory]:
        """Sparse retrieval via BM25."""
        if self._bm25 is None or not self._bm25_memories:
            return []

        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)

        ranked_indices = np.argsort(scores)[::-1][:n]
        return [
            self._bm25_memories[i]
            for i in ranked_indices
            if scores[i] > 0 and not self._bm25_memories[i].is_contradicted
        ]

    def _graph_retrieve(self, entities: list[str], n: int) -> list[Memory]:
        """Graph-based retrieval: find entities → get related memories."""
        if not entities:
            return []

        # Get all related entity names from the graph
        related_names = set()
        for entity in entities:
            related = self._graph.get_related(entity, max_depth=2)
            for r in related:
                display = r.get("display_name", r["entity"])
                related_names.add(display.lower())
            if self._graph.has_entity(entity):
                related_names.add(entity.lower())

        if not related_names:
            return []

        # Filter BM25 memories that mention related entities
        matching = []
        for mem in self._bm25_memories:
            content_lower = mem.content.lower()
            if any(name in content_lower for name in related_names):
                if not mem.is_contradicted:
                    matching.append(mem)

        return matching[:n]
