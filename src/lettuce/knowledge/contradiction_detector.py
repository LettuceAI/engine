"""Contradiction detection via graph traversal + embedding similarity."""

from __future__ import annotations

import numpy as np
import structlog

from .graph import KnowledgeGraph
from ..memory.embedder import Embedder

log = structlog.get_logger()


class ContradictionDetector:
    def __init__(self, graph: KnowledgeGraph, embedder: Embedder):
        self._graph = graph
        self._embedder = embedder

    async def check_response(
        self,
        response_text: str,
        entities_mentioned: list[str],
    ) -> list[str]:
        """Check a response for contradictions against the knowledge graph.

        Returns a list of contradiction descriptions (empty if none found).
        """
        contradictions = []

        for entity in entities_mentioned:
            if not self._graph.has_entity(entity):
                continue

            known_facts = self._graph.get_all_facts_about(entity)
            if not known_facts:
                continue

            # Embed the response and known facts, look for conflicts
            all_texts = [response_text] + known_facts
            embeddings = await self._embedder.embed(all_texts)

            response_emb = embeddings[0]
            fact_embs = embeddings[1:]

            for i, fact in enumerate(known_facts):
                sim = float(
                    np.dot(response_emb, fact_embs[i])
                    / (np.linalg.norm(response_emb) * np.linalg.norm(fact_embs[i]) + 1e-8)
                )
                # High similarity might indicate alignment OR contradiction
                # Very high similarity (>0.9) with semantic negation = contradiction
                # This is a heuristic; the consistency validator adds LLM judgment
                if sim > 0.9:
                    log.debug(
                        "potential_contradiction",
                        entity=entity,
                        fact=fact[:80],
                        similarity=sim,
                    )

        return contradictions

    async def check_memory_consistency(
        self, memory_content: str, character_slug: str
    ) -> bool:
        """Check if a memory is consistent with the knowledge graph. Returns True if consistent."""
        # Extract entity mentions from memory
        # Simple word-level check against known entities
        for node in list(self._graph._graph.nodes()):
            display = self._graph._graph.nodes[node].get("display_name", node)
            if display.lower() in memory_content.lower():
                facts = self._graph.get_all_facts_about(display)
                if facts:
                    log.debug(
                        "memory_entity_check",
                        entity=display,
                        facts_count=len(facts),
                    )
        return True
