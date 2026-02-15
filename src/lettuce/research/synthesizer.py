"""LLM extracts structured facts from raw scrapes.

Takes raw scraped content and produces:
1. Structured facts (subject/predicate/object)
2. Entity extractions (via spaCy)
3. Memory-ready summaries
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from ..llm.backend import LLMBackend, CompletionRequest, Message
from ..knowledge.graph import KnowledgeGraph
from ..knowledge.fact_store import Fact, FactStore
from ..nlp.pipeline import NLPPipeline

log = structlog.get_logger()

SYNTHESIS_SYSTEM = """You extract structured facts from text about a character or topic.

Output one fact per line in the format:
SUBJECT | PREDICATE | OBJECT

Examples:
Sherlock Holmes | lives_at | 221B Baker Street
Sherlock Holmes | is_friend_of | Dr. John Watson
221B Baker Street | located_in | London

Rules:
- Only output facts explicitly stated or strongly implied in the text
- Use simple, consistent predicates (is_a, lives_at, works_at, friend_of, enemy_of, located_in, happened_in, etc.)
- Normalize names consistently
- Skip trivial or overly specific facts
- Maximum 20 facts per response"""


@dataclass
class SynthesisResult:
    facts: list[Fact]
    entities_found: int
    facts_added: int
    contradictions: int


class ResearchSynthesizer:
    def __init__(
        self,
        backend: LLMBackend,
        fact_store: FactStore,
        knowledge_graph: KnowledgeGraph,
        nlp: NLPPipeline,
    ):
        self._backend = backend
        self._fact_store = fact_store
        self._graph = knowledge_graph
        self._nlp = nlp

    async def synthesize(
        self, content: str, character_name: str, source: str = ""
    ) -> SynthesisResult:
        """Extract facts from raw content and add to knowledge graph."""
        # 1. LLM extracts structured facts
        prompt = (
            f"Extract facts relevant to {character_name} from this text:\n\n"
            f"{content[:3000]}"
        )

        request = CompletionRequest(
            system=SYNTHESIS_SYSTEM,
            messages=[Message(role="user", content=prompt)],
            max_tokens=512,
            temperature=0.3,
        )

        response = await self._backend.complete(request)

        # 2. Parse facts from LLM output
        facts = []
        for line in response.content.split("\n"):
            line = line.strip()
            if "|" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) == 3:
                facts.append(
                    Fact(
                        subject=parts[0],
                        predicate=parts[1],
                        object=parts[2],
                        source=source,
                    )
                )

        # 3. Add facts to fact store (checks for contradictions)
        added = 0
        contradictions = 0
        for fact in facts:
            result = self._fact_store.add_fact(fact)
            if result.is_contradiction:
                contradictions += 1
                log.warning(
                    "fact_contradiction",
                    fact=fact.as_text(),
                    existing=result.existing_fact,
                )
            else:
                added += 1

        # 4. NLP entity extraction from raw content
        entities = await self._nlp.extract_entities(content[:3000])
        for entity in entities:
            self._graph.add_entity(entity.text, entity.label.lower())

        log.info(
            "research_synthesized",
            source=source,
            facts_extracted=len(facts),
            facts_added=added,
            contradictions=contradictions,
            entities=len(entities),
        )

        return SynthesisResult(
            facts=facts,
            entities_found=len(entities),
            facts_added=added,
            contradictions=contradictions,
        )

    async def generate_followup_queries(
        self, facts: list[str], character_name: str
    ) -> list[str]:
        """Ask the LLM to suggest follow-up search queries based on extracted facts."""
        if not facts:
            return []

        facts_text = "\n".join(f"- {f}" for f in facts[:20])
        prompt = (
            f"Given these facts about {character_name}'s world:\n{facts_text}\n\n"
            "Suggest 3-5 search queries that would help me learn more about "
            "the people, places, and events mentioned. "
            "Output one query per line, nothing else."
        )

        request = CompletionRequest(
            system="You suggest focused web search queries to deepen knowledge on a topic.",
            messages=[Message(role="user", content=prompt)],
            max_tokens=256,
            temperature=0.7,
        )

        response = await self._backend.complete(request)
        queries = [
            line.strip().lstrip("0123456789.-) ")
            for line in response.content.split("\n")
            if line.strip() and len(line.strip()) > 5
        ]
        return queries[:5]
