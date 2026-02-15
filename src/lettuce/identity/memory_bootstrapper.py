"""Generates full backstory + memories from minimal character input.

Takes a minimal seed (e.g., "jazz pianist, 1950s Harlem") and:
1. Expands into full biography via LLM
2. Generates layered memories (formative, experiential, personal, sensory, knowledge)
3. Extracts entities via spaCy → loads into knowledge graph
4. Ensures internal consistency via graph validation
"""

from __future__ import annotations

import structlog

from .character import Character
from ..llm.backend import LLMBackend, CompletionRequest, Message
from ..memory.generator import MemoryGenerator
from ..memory.models import MemoryType, MemorySource, Memory
from ..memory.vector_store import VectorStore
from ..memory.sqlite_store import SQLiteMemoryStore
from ..knowledge.graph import KnowledgeGraph
from ..nlp.pipeline import NLPPipeline

log = structlog.get_logger()

BOOTSTRAP_SYSTEM = """You are a character biography generator. Given a minimal character seed,
you generate a detailed, internally consistent biography.

Rules:
- Write in SECOND PERSON describing the character ("You are...", "You grew up...")
- Be specific: real place names, realistic timelines, specific details
- Include: full name, hometown, family, education/training, key life events, personality, appearance
- Make it feel like a real person, not a fictional archetype
- Keep it to 400-600 words
- Include enough detail for memory generation but don't overwrite — leave room for mystery"""

MEMORY_CATEGORIES = [
    ("formative", "childhood, upbringing, education, and early formative experiences", MemoryType.EPISODIC),
    ("defining moments", "pivotal life experiences, turning points, and key events", MemoryType.EPISODIC),
    ("personal", "personal relationships, family, friendships, rivals, loved ones", MemoryType.EMOTIONAL),
    ("sensory", "vivid sensory memories — smells, sounds, textures, tastes, places", MemoryType.EPISODIC),
    ("knowledge", "things I know, skills I have, my craft, facts about my world", MemoryType.SEMANTIC),
]


class MemoryBootstrapper:
    def __init__(
        self,
        backend: LLMBackend,
        vector_store: VectorStore,
        sqlite_store: SQLiteMemoryStore,
        knowledge_graph: KnowledgeGraph,
        nlp: NLPPipeline,
        character_slug: str,
    ):
        self._backend = backend
        self._vector_store = vector_store
        self._sqlite_store = sqlite_store
        self._graph = knowledge_graph
        self._nlp = nlp
        self._slug = character_slug
        self._generator = MemoryGenerator(
            backend, vector_store, sqlite_store, knowledge_graph, character_slug
        )

    async def bootstrap(self, character: Character) -> Character:
        """Take a minimal character and expand it into a fully realized person."""
        seed = character.seed_prompt or f"{character.role}, {character.setting}, {character.era}"

        log.info("bootstrapping_character", seed=seed[:80])

        # 1. Generate full biography
        biography = await self._generate_biography(seed, character.name)

        # 2. Update character with generated content
        character.backstory = biography
        character.is_seed = False

        # 3. Extract core identity from biography
        if not character.core_identity:
            character.core_identity = await self._extract_identity(
                character.name, biography
            )

        # 4. Extract entities from biography → knowledge graph
        await self._populate_knowledge_graph(character.name, biography)

        # 5. Generate layered memories
        for category, description, mem_type in MEMORY_CATEGORIES:
            log.info("generating_memories", category=category)
            await self._generator.generate_from_facts(
                character.name,
                biography,
                [f"Category: {description}"],
                memory_type=mem_type,
                count=5,
            )

        # 6. Save the knowledge graph
        self._graph.save()

        total_memories = self._vector_store.count(self._slug)
        log.info(
            "bootstrap_complete",
            character=character.name,
            memories=total_memories,
            graph_nodes=self._graph.node_count,
        )

        return character

    async def _generate_biography(self, seed: str, name: str) -> str:
        """Generate a detailed biography from a seed."""
        prompt = f"Character seed: {seed}"
        if name and name != "Unknown":
            prompt += f"\nCharacter name: {name}"

        request = CompletionRequest(
            system=BOOTSTRAP_SYSTEM,
            messages=[Message(role="user", content=prompt)],
            max_tokens=1024,
            temperature=0.9,
        )

        response = await self._backend.complete(request)
        return response.content

    async def _extract_identity(self, name: str, biography: str) -> str:
        """Extract a first-person identity statement from a biography."""
        prompt = (
            f"Here is a biography of {name}:\n\n{biography}\n\n"
            f"Rewrite the core identity as a first-person statement. "
            f"3-5 sentences. Who am I? What defines me? What drives me? "
            f"Write as the character — 'I am...', not 'You are...'."
        )

        request = CompletionRequest(
            system="You convert third/second person biographies into first-person identity statements.",
            messages=[Message(role="user", content=prompt)],
            max_tokens=256,
            temperature=0.8,
        )

        response = await self._backend.complete(request)
        return response.content

    async def _populate_knowledge_graph(self, character_name: str, biography: str) -> None:
        """Extract entities from biography and add to knowledge graph."""
        # Add the character as the central node
        self._graph.add_entity(character_name, "person", {"role": "protagonist"})

        # NLP entity extraction
        entities = await self._nlp.extract_entities(biography)

        for entity in entities:
            self._graph.add_entity(entity.text, entity.label.lower())
            # Add relationship to the character
            if entity.label in ("PERSON", "ORG"):
                self._graph.add_relationship(
                    character_name, entity.text, "knows_of"
                )
            elif entity.label in ("GPE", "LOC"):
                self._graph.add_relationship(
                    character_name, entity.text, "associated_with"
                )
            elif entity.label == "DATE":
                self._graph.add_entity(
                    entity.text, "date", {"context": "from biography"}
                )

        log.debug(
            "knowledge_graph_populated",
            entities_added=len(entities),
            total_nodes=self._graph.node_count,
        )
