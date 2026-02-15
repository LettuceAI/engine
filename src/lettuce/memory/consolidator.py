"""Memory consolidation — decay, clustering, merging, pruning.

Background processes:
1. Ebbinghaus forgetting curve: importance *= e^(-lambda * hours_since_access)
2. HDBSCAN clustering over memory embeddings: merge similar memories
3. Graph-based consistency validation
4. Conversation summarization: compress old turn histories
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import structlog

from .models import Memory, MemoryType, MemorySource
from .vector_store import VectorStore
from .sqlite_store import SQLiteMemoryStore
from .embedder import Embedder

log = structlog.get_logger()


class MemoryConsolidator:
    def __init__(
        self,
        sqlite_store: SQLiteMemoryStore,
        vector_store: VectorStore,
        embedder: Embedder,
        character_slug: str,
        decay_lambda: float = 0.01,
        min_importance: float = 0.05,
    ):
        self._sqlite = sqlite_store
        self._vector = vector_store
        self._embedder = embedder
        self._slug = character_slug
        self._decay_lambda = decay_lambda
        self._min_importance = min_importance

    async def run_decay(self) -> dict[str, int]:
        """Apply forgetting curve to all memories."""
        now = datetime.now(timezone.utc)
        memories = await self._sqlite.get_all_memories(limit=5000)

        decayed = 0
        pruned = 0

        for mem in memories:
            hours = (now - mem.last_accessed).total_seconds() / 3600
            # Ebbinghaus: importance *= e^(-lambda * hours)
            # Accessed memories decay slower (spaced repetition effect)
            effective_lambda = self._decay_lambda / max(1, mem.access_count * 0.5)
            new_importance = mem.importance * np.exp(-effective_lambda * hours)

            if new_importance < self._min_importance:
                # Memory has faded below threshold — mark for pruning
                await self._sqlite.delete_memory(mem.id)
                await self._vector.delete(self._slug, [mem.id])
                pruned += 1
            elif abs(new_importance - mem.importance) > 0.01:
                mem.importance = float(new_importance)
                await self._sqlite.update_memory(mem)
                decayed += 1

        log.info("memory_decay_complete", decayed=decayed, pruned=pruned)
        return {"decayed": decayed, "pruned": pruned}

    async def run_clustering(self) -> dict[str, int]:
        """Cluster similar memories and merge duplicates."""
        memories = await self._sqlite.get_all_memories(limit=2000)
        if len(memories) < 10:
            return {"merged": 0}

        # Embed all memories
        texts = [m.content for m in memories]
        embeddings = await self._embedder.embed(texts)

        # Use HDBSCAN for clustering
        try:
            from sklearn.cluster import HDBSCAN

            clusterer = HDBSCAN(min_cluster_size=3, metric="cosine")
            labels = clusterer.fit_predict(embeddings)
        except Exception:
            # Fallback: no clustering available
            return {"merged": 0}

        # Find clusters with multiple memories
        from collections import Counter

        cluster_counts = Counter(labels)
        merged = 0

        for cluster_id, count in cluster_counts.items():
            if cluster_id == -1 or count < 3:
                continue

            # Get memories in this cluster
            cluster_memories = [
                memories[i] for i, label in enumerate(labels) if label == cluster_id
            ]

            # Keep the highest-importance memory, merge others into it
            cluster_memories.sort(key=lambda m: m.importance, reverse=True)
            primary = cluster_memories[0]

            for secondary in cluster_memories[1:]:
                # Only merge if very similar (same cluster) and lower importance
                if secondary.importance < primary.importance * 0.5:
                    # Boost primary's importance slightly
                    primary.importance = min(1.0, primary.importance + 0.05)
                    primary.access_count += secondary.access_count
                    await self._sqlite.delete_memory(secondary.id)
                    await self._vector.delete(self._slug, [secondary.id])
                    merged += 1

            await self._sqlite.update_memory(primary)

        log.info("memory_clustering_complete", merged=merged)
        return {"merged": merged}

    async def run_full_consolidation(self) -> dict[str, int]:
        """Run all consolidation steps."""
        decay_result = await self.run_decay()
        cluster_result = await self.run_clustering()
        return {**decay_result, **cluster_result}
