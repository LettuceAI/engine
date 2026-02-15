"""Canonical facts backed by knowledge graph.

Stores verified facts and provides contradiction checking via graph traversal
plus embedding similarity for fuzzy matching.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from .graph import KnowledgeGraph
from ..memory.embedder import Embedder

log = structlog.get_logger()


@dataclass
class Fact:
    subject: str
    predicate: str
    object: str
    confidence: float = 1.0
    source: str = ""

    def as_text(self) -> str:
        return f"{self.subject} {self.predicate} {self.object}"


@dataclass
class ContradictionResult:
    is_contradiction: bool = False
    existing_fact: str = ""
    new_fact: str = ""
    explanation: str = ""


class FactStore:
    def __init__(self, graph: KnowledgeGraph, embedder: Embedder):
        self._graph = graph
        self._embedder = embedder
        self._canonical_facts: list[Fact] = []

    def add_fact(self, fact: Fact) -> ContradictionResult:
        """Add a fact, checking for contradictions first."""
        # Check graph for direct contradictions
        graph_contradictions = self._graph.find_contradictions(
            fact.subject, fact.predicate, fact.object
        )

        if graph_contradictions:
            return ContradictionResult(
                is_contradiction=True,
                existing_fact=graph_contradictions[0],
                new_fact=fact.as_text(),
                explanation=f"Graph contradiction: {graph_contradictions[0]}",
            )

        # Store in graph
        self._graph.add_entity(fact.subject, "concept")
        if fact.predicate and fact.object:
            self._graph.add_entity(fact.object, "concept")
            self._graph.add_relationship(
                fact.subject,
                fact.object,
                fact.predicate,
                {"confidence": str(fact.confidence), "source": fact.source},
            )

        self._canonical_facts.append(fact)
        return ContradictionResult(is_contradiction=False)

    async def check_statement(self, statement: str) -> ContradictionResult:
        """Check if a statement contradicts known facts using embedding similarity."""
        if not self._canonical_facts:
            return ContradictionResult(is_contradiction=False)

        # Embed the statement and all known facts
        fact_texts = [f.as_text() for f in self._canonical_facts]
        all_texts = [statement] + fact_texts
        embeddings = await self._embedder.embed(all_texts)

        statement_emb = embeddings[0]
        fact_embs = embeddings[1:]

        # Check cosine similarity — high similarity to a contradicting fact
        import numpy as np

        for i, fact in enumerate(self._canonical_facts):
            sim = float(
                np.dot(statement_emb, fact_embs[i])
                / (np.linalg.norm(statement_emb) * np.linalg.norm(fact_embs[i]) + 1e-8)
            )
            # If very similar but contains negation or opposite, it might contradict
            # For now, we only flag exact graph contradictions — embedding check is
            # a secondary signal for the consistency validator
            if sim > 0.85:
                log.debug(
                    "high_similarity_fact",
                    statement=statement[:80],
                    fact=fact.as_text()[:80],
                    similarity=sim,
                )

        return ContradictionResult(is_contradiction=False)

    def get_facts_about(self, entity: str) -> list[str]:
        """Get all known facts about an entity."""
        return self._graph.get_all_facts_about(entity)

    @property
    def fact_count(self) -> int:
        return len(self._canonical_facts)
