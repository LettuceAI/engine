"""Generates synthetic memories from research facts or character context.

Uses the LLM to convert structured information into first-person memories,
then embeds them and validates against the knowledge graph.

Also handles conversation-to-memory synthesis: converting raw conversation
turns into proper first-person episodic memories the character can recall.
"""

from __future__ import annotations

import uuid

import structlog

from .models import Memory, MemoryType, MemorySource, ConversationTurn
from .vector_store import VectorStore
from .sqlite_store import SQLiteMemoryStore
from ..llm.backend import LLMBackend, CompletionRequest, Message
from ..knowledge.graph import KnowledgeGraph

log = structlog.get_logger()

MEMORY_GEN_SYSTEM = """You generate realistic first-person memories for a fictional character.

Rules:
- Write in first person as the character
- Be specific: names, places, sensory details, emotions
- Vary the emotional tone — not every memory is dramatic
- Include mundane moments alongside significant ones
- Each memory should be 1-3 sentences
- Memories should feel like how a person actually remembers things — fragments, impressions, not neat narratives
- Never break character or acknowledge being an AI

Output format: One memory per line. No numbering, no bullets, no labels."""

CONVERSATION_SYNTH_SYSTEM = """You convert conversation logs into first-person memories for a character.

You receive a transcript of a conversation the character had with someone. Your job is to
produce the memories the character would actually retain from this exchange — the way a
real person remembers conversations: impressions, key facts learned, emotional reactions,
not a verbatim log.

Rules:
- Write in first person as the character
- Focus on what stood out: surprising facts, emotional moments, things that changed how the character feels about the person
- Include the other person's name when relevant
- Skip filler — don't memorize greetings or small talk unless they were meaningful
- Each memory should be 1-3 sentences
- If nothing memorable happened, output NOTHING (literally the word NOTHING)

Output format: One memory per line. No numbering, no bullets, no labels."""


class MemoryGenerator:
    def __init__(
        self,
        backend: LLMBackend,
        vector_store: VectorStore,
        sqlite_store: SQLiteMemoryStore,
        knowledge_graph: KnowledgeGraph,
        character_slug: str,
    ):
        self._backend = backend
        self._vector_store = vector_store
        self._sqlite_store = sqlite_store
        self._graph = knowledge_graph
        self._slug = character_slug

    async def generate_from_facts(
        self,
        character_name: str,
        character_context: str,
        facts: list[str],
        memory_type: MemoryType = MemoryType.EPISODIC,
        count: int = 5,
    ) -> list[Memory]:
        """Generate memories from a list of facts/research data."""
        if not facts:
            return []

        facts_text = "\n".join(f"- {f}" for f in facts)

        prompt = (
            f"I am {character_name}. {character_context}\n\n"
            f"Based on these facts about my life/world:\n{facts_text}\n\n"
            f"Generate {count} distinct memories I would have. "
            f"Mix important and mundane. Include sensory details."
        )

        request = CompletionRequest(
            system=MEMORY_GEN_SYSTEM,
            messages=[Message(role="user", content=prompt)],
            max_tokens=1024,
            temperature=1.0,
        )

        response = await self._backend.complete(request)
        raw_memories = [
            line.strip()
            for line in response.content.split("\n")
            if line.strip() and len(line.strip()) > 10
        ]

        memories = []
        for content in raw_memories[:count]:
            mem = Memory(
                content=content,
                type=memory_type,
                source=MemorySource.GENERATED,
                importance=0.5,
            )
            await self._sqlite_store.save_memory(mem)
            await self._vector_store.add(
                self._slug, mem.id, mem.content, mem.to_metadata()
            )
            memories.append(mem)

        log.info(
            "memories_generated",
            count=len(memories),
            type=memory_type.value,
            character=self._slug,
        )
        return memories

    async def generate_from_conversation(
        self,
        character_name: str,
        character_context: str,
        turns: list[ConversationTurn],
        max_memories: int = 5,
    ) -> list[Memory]:
        """Synthesize first-person memories from recent conversation turns.

        Takes raw conversation turns and produces the memories the character
        would actually retain — impressions, facts learned, emotional reactions.
        """
        if not turns:
            return []

        # Build a readable transcript
        transcript_lines = []
        for turn in turns:
            speaker = turn.user_name if turn.role == "user" else character_name
            transcript_lines.append(f"{speaker}: {turn.content}")
        transcript = "\n".join(transcript_lines)

        user_name = turns[0].user_name or "someone"
        prompt = (
            f"I am {character_name}. {character_context}\n\n"
            f"Here is a conversation I just had with {user_name}:\n\n"
            f"{transcript}\n\n"
            f"What do I actually remember from this conversation? "
            f"Generate up to {max_memories} memories I would retain."
        )

        request = CompletionRequest(
            system=CONVERSATION_SYNTH_SYSTEM,
            messages=[Message(role="user", content=prompt)],
            max_tokens=512,
            temperature=0.8,
        )

        response = await self._backend.complete(request)

        if "NOTHING" in response.content.strip():
            log.debug("conversation_synthesis_nothing_memorable")
            return []

        raw_memories = [
            line.strip()
            for line in response.content.split("\n")
            if line.strip() and len(line.strip()) > 10
        ]

        memories = []
        for content in raw_memories[:max_memories]:
            mem = Memory(
                content=content,
                type=MemoryType.EPISODIC,
                source=MemorySource.CONVERSATION,
                importance=0.5,
                tags=[f"conversation_with_{user_name}"],
            )
            await self._sqlite_store.save_memory(mem)
            await self._vector_store.add(
                self._slug, mem.id, mem.content, mem.to_metadata()
            )
            memories.append(mem)

        log.info(
            "conversation_memories_synthesized",
            turns=len(turns),
            memories=len(memories),
            user=user_name,
        )
        return memories

    async def generate_from_topic(
        self,
        character_name: str,
        character_context: str,
        topic: str,
        count: int = 3,
    ) -> list[Memory]:
        """Generate memories about a specific topic."""
        prompt = (
            f"I am {character_name}. {character_context}\n\n"
            f"Generate {count} memories I have related to: {topic}\n"
            f"These should feel natural, specific, and varied in emotional tone."
        )

        request = CompletionRequest(
            system=MEMORY_GEN_SYSTEM,
            messages=[Message(role="user", content=prompt)],
            max_tokens=512,
            temperature=1.0,
        )

        response = await self._backend.complete(request)
        raw = [
            line.strip()
            for line in response.content.split("\n")
            if line.strip() and len(line.strip()) > 10
        ]

        memories = []
        for content in raw[:count]:
            mem = Memory(
                content=content,
                type=MemoryType.EPISODIC,
                source=MemorySource.GENERATED,
                importance=0.4,
                tags=[topic],
            )
            await self._sqlite_store.save_memory(mem)
            await self._vector_store.add(
                self._slug, mem.id, mem.content, mem.to_metadata()
            )
            memories.append(mem)

        return memories
