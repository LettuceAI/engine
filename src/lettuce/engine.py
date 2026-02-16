"""Top-level orchestrator — wires all components together.

This is the core of Lettuce Engine. Each call to `respond()` runs the full
data flow: NLP analysis → memory retrieval → emotion processing →
prompt assembly → LLM completion → consistency validation → post-response updates.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog
import yaml

from .identity.character import Character
from .identity.prompt_assembler import PromptAssembler
from .identity.identity_anchor import IdentityAnchor
from .identity.memory_bootstrapper import MemoryBootstrapper
from .llm.backend import LLMBackend, CompletionRequest, Message
from .llm.router import create_backend
from .memory.embedder import Embedder
from .memory.vector_store import VectorStore
from .memory.models import Memory, MemoryType, MemorySource, ConversationTurn
from .memory.sqlite_store import SQLiteMemoryStore
from .memory.retriever import HybridRetriever, RetrievalConfig
from .memory.generator import MemoryGenerator
from .memory.consolidator import MemoryConsolidator
from .nlp.pipeline import NLPPipeline
from .nlp.voice_analyzer import VoiceAnalyzer
from .nlp.entity_tracker import EntityTracker
from .knowledge.graph import KnowledgeGraph
from .knowledge.fact_store import FactStore
from .emotion.state import EmotionalState
from .emotion.engine import EmotionEngine
from .emotion.decay import EmotionDecay
from .relationships.tracker import RelationshipTracker
from .consistency.validator import ConsistencyValidator
from .consistency.contradiction_resolver import ContradictionResolver
from .research.loop import ResearchLoop
from .research.synthesizer import ResearchSynthesizer
from .db.connection import get_connection
from .db.migrations import run_migrations

log = structlog.get_logger()


class LettuceEngine:
    def __init__(
        self,
        character: Character,
        settings: dict[str, Any],
    ):
        self.character = character
        self.settings = settings
        self._slug = character.slug()
        self._data_dir = settings.get("engine", {}).get("data_dir", "./data")

        # Components — initialized in setup()
        self._backend: LLMBackend | None = None
        self._embedder: Embedder | None = None
        self._vector_store: VectorStore | None = None
        self._sqlite_store: SQLiteMemoryStore | None = None
        self._nlp: NLPPipeline | None = None
        self._assembler = PromptAssembler()
        self._knowledge_graph: KnowledgeGraph | None = None
        self._fact_store: FactStore | None = None
        self._retriever: HybridRetriever | None = None
        self._voice_analyzer: VoiceAnalyzer | None = None
        self._identity_anchor: IdentityAnchor | None = None
        self._emotion_engine: EmotionEngine | None = None
        self._emotion_decay: EmotionDecay | None = None
        self._relationship_tracker: RelationshipTracker | None = None
        self._entity_tracker: EntityTracker | None = None
        self._consistency_validator: ConsistencyValidator | None = None
        self._contradiction_resolver: ContradictionResolver | None = None
        self._memory_generator: MemoryGenerator | None = None
        self._consolidator: MemoryConsolidator | None = None
        self._research_loop: ResearchLoop | None = None
        self._ready = False

        # Background loop tracking
        self._background_tasks: list[asyncio.Task] = []
        self._background_running = False
        self._last_synthesis_time: datetime = datetime.now(timezone.utc)
        self._last_synthesis_run: datetime | None = None
        self._last_consolidation_run: datetime | None = None
        self._last_bm25_rebuild_run: datetime | None = None
        self._last_drip_research_run: datetime | None = None

        # Conversation history per user (in-memory for current session)
        self._conversations: dict[str, list[Message]] = {}

        # Debounce set for conversation-driven research
        self._active_research_topics: set[str] = {}

    async def setup(self) -> None:
        """Initialize all components. Must be called before respond()."""
        Path(self._data_dir).mkdir(parents=True, exist_ok=True)

        # -- LLM backend --
        backend_name = self.character.backend or self.settings.get("engine", {}).get(
            "default_backend", "anthropic"
        )
        backend_config = dict(self.settings.get("llm", {}).get(backend_name, {}))
        if self.character.model:
            backend_config["model"] = self.character.model

        filtered_config = {}
        if "model" in backend_config:
            filtered_config["model"] = backend_config["model"]
        if "max_tokens" in backend_config:
            filtered_config["max_tokens"] = backend_config["max_tokens"]
        if backend_name == "ollama" and "base_url" in backend_config:
            filtered_config["base_url"] = backend_config["base_url"]
        if backend_name == "openrouter" and "api_key" in backend_config:
            filtered_config["api_key"] = backend_config["api_key"]

        self._backend = create_backend(backend_name, filtered_config)

        # -- Embedder + vector store --
        emb_model = self.settings.get("memory", {}).get(
            "embedding_model", "all-MiniLM-L6-v2"
        )
        chromadb_dir = self.settings.get("memory", {}).get(
            "chromadb_dir", f"{self._data_dir}/chromadb"
        )
        self._embedder = Embedder(emb_model)
        self._embedder.warmup()
        self._vector_store = VectorStore(chromadb_dir, self._embedder)

        # -- NLP --
        spacy_model = self.settings.get("nlp", {}).get("spacy_model", "en_core_web_sm")
        self._nlp = NLPPipeline(spacy_model)

        # -- SQLite --
        conn = await get_connection(self._data_dir, self._slug)
        await run_migrations(conn)
        self._sqlite_store = SQLiteMemoryStore(conn)

        # -- Knowledge graph --
        self._knowledge_graph = KnowledgeGraph(self._slug, self._data_dir)
        self._fact_store = FactStore(self._knowledge_graph, self._embedder)

        # -- Voice analyzer --
        self._voice_analyzer = VoiceAnalyzer()
        voice_texts = list(self.character.speech_patterns.example_quotes)
        # Build voice profile from existing memories too
        existing_memories = await self._sqlite_store.get_all_memories(limit=100)
        voice_texts.extend(m.content for m in existing_memories)
        if voice_texts:
            self._voice_analyzer.build_profile(voice_texts)

        # -- Identity anchor --
        self._identity_anchor = IdentityAnchor(self._voice_analyzer)

        # -- Hybrid retriever --
        mem_settings = self.settings.get("memory", {})
        retrieval_config = RetrievalConfig(
            max_results=mem_settings.get("max_retrieval_results", 15),
            dense_weight=mem_settings.get("dense_weight", 0.5),
            bm25_weight=mem_settings.get("bm25_weight", 0.3),
            graph_weight=mem_settings.get("graph_weight", 0.2),
            recency_boost_hours=mem_settings.get("recency_boost_hours", 2.0),
            random_surface_probability=mem_settings.get("random_surface_probability", 0.05),
        )
        self._retriever = HybridRetriever(
            self._vector_store,
            self._sqlite_store,
            self._knowledge_graph,
            self._slug,
            retrieval_config,
        )
        await self._retriever.build_bm25_index()

        # -- Emotion engine (eagerly load so models download during setup) --
        baseline = EmotionalState.from_dict(self.character.baseline_emotions)
        emotion_settings = self.settings.get("emotion", {})

        self._emotion_baseline = baseline
        try:
            from .nlp.emotion_classifier import EmotionClassifier
            log.info("loading_emotion_classifier", model=emotion_settings.get(
                "emotion_model", "j-hartmann/emotion-english-distilroberta-base"
            ))
            classifier = EmotionClassifier(
                emotion_settings.get(
                    "emotion_model", "j-hartmann/emotion-english-distilroberta-base"
                )
            )
            self._emotion_engine = EmotionEngine(
                classifier,
                baseline,
                self.character.personality_traits,
                emotion_settings.get("complex_shift_threshold", 0.6),
            )
        except Exception as e:
            log.warning("emotion_engine_unavailable", error=str(e))
            self._emotion_engine = None
        self._emotion_decay = EmotionDecay(
            decay_rate=emotion_settings.get("decay_rate", 0.1),
            interval_minutes=emotion_settings.get("decay_interval_minutes", 30),
        )
        self._current_emotion = EmotionalState.from_vector(baseline.to_vector().copy())

        # -- Relationship tracker --
        self._relationship_tracker = RelationshipTracker(conn)

        # -- Entity tracker --
        self._entity_tracker = EntityTracker(conn)

        # -- Consistency validator --
        self._consistency_validator = ConsistencyValidator(
            self._voice_analyzer,
            self._nlp,
            self._knowledge_graph,
            self._identity_anchor,
            character_era=self.character.era,
        )
        self._contradiction_resolver = ContradictionResolver()

        # -- Memory generator + consolidator --
        self._memory_generator = MemoryGenerator(
            self._backend,
            self._vector_store,
            self._sqlite_store,
            self._knowledge_graph,
            self._slug,
        )
        self._consolidator = MemoryConsolidator(
            self._sqlite_store,
            self._vector_store,
            self._embedder,
            self._slug,
        )

        # -- Research loop --
        synthesizer = ResearchSynthesizer(
            self._backend,
            self._fact_store,
            self._knowledge_graph,
            self._nlp,
        )
        self._research_loop = ResearchLoop(
            self.character, synthesizer, self._memory_generator, self._sqlite_store
        )

        # -- Bootstrap if needed --
        if self.character.needs_bootstrapping:
            bootstrapper = MemoryBootstrapper(
                self._backend,
                self._vector_store,
                self._sqlite_store,
                self._knowledge_graph,
                self._nlp,
                self._slug,
            )
            self.character = await bootstrapper.bootstrap(self.character)
            await self._retriever.build_bm25_index()

        self._ready = True
        log.info(
            "engine_ready",
            character=self.character.name,
            backend=backend_name,
            memories=self._vector_store.count(self._slug),
            graph_nodes=self._knowledge_graph.node_count,
        )

    async def respond(
        self,
        user_message: str,
        user_id: str = "cli_user",
        user_name: str = "someone",
        user_description: str | None = None,
    ) -> str:
        """Process a user message and return the character's response."""
        if not self._ready:
            raise RuntimeError("Engine not initialized. Call setup() first.")

        now = datetime.now(timezone.utc)

        # -- 1. NLP analysis of user message --
        nlp_result = await self._nlp.analyze(user_message)
        entity_names = [e.text for e in nlp_result.entities]
        log.debug("nlp_analysis", entities=entity_names)

        # -- 2. Emotion processing --
        emotional_desc = ""
        emotion_engine = self._emotion_engine
        if emotion_engine:
            try:
                # Apply decay first
                if self._emotion_decay.should_decay():
                    self._current_emotion = self._emotion_decay.apply(
                        self._current_emotion, self._emotion_baseline
                    )
                # Process user message emotion
                self._current_emotion = await emotion_engine.process_user_message(
                    user_message
                )
                emotional_desc = self._current_emotion.describe()
            except Exception as e:
                log.warning("emotion_processing_error", error=str(e))
        if not emotional_desc:
            emotional_desc = self._current_emotion.describe()

        # -- 3. Hybrid memory retrieval --
        memories = await self._retriever.retrieve(
            user_message, entities=entity_names
        )

        # -- 3b. Knowledge gap detection — trigger background research --
        if self.character.research_enabled and len(memories) < 3 and self.character.knowledge_domains:
            msg_lower = user_message.lower()
            for domain in self.character.knowledge_domains:
                if any(word in msg_lower for word in domain.lower().split()):
                    if user_message not in self._active_research_topics:
                        asyncio.create_task(self._research_topic(user_message))
                    break

        # -- 4. Relationship context --
        relationship = await self._relationship_tracker.get_or_create(
            user_id,
            user_name,
            defaults=self.settings.get("relationships", {}),
        )
        relationship_context = relationship.describe(user_name)

        # -- 5. Get conversation history --
        history = self._conversations.get(user_id, [])

        # -- 6. Build system prompt --
        reaffirmation = ""
        effective_relationship = relationship_context
        if user_description:
            effective_relationship = f"{relationship_context}\nAbout {user_name}: {user_description}"
        system_prompt = self._assembler.build(
            self.character,
            memories=[m.content for m in memories] if memories else None,
            emotional_state=emotional_desc,
            relationship_context=effective_relationship,
            user_name=user_name,
            now=now,
        )
        if reaffirmation:
            system_prompt += f"\n\n[CORRECTION]\n{reaffirmation}"

        # -- 7. Build message list --
        messages = list(history)
        messages.append(Message(role="user", content=user_message))

        # -- 8. LLM completion with retry on validation failure --
        max_retries = 2
        response_content = ""

        for attempt in range(max_retries + 1):
            request = CompletionRequest(
                system=system_prompt,
                messages=messages,
                max_tokens=self.settings.get("llm", {})
                .get(self._backend.name, {})
                .get("max_tokens", 1024),
                temperature=self.character.temperature
                or self.settings.get("llm", {})
                .get(self._backend.name, {})
                .get("temperature", 0.9),
            )

            response = await self._backend.complete(request)
            response_content = response.content
            log.info(
                "llm_response",
                attempt=attempt,
                tokens_in=response.input_tokens,
                tokens_out=response.output_tokens,
            )

            # Log usage
            await self._sqlite_store.log_usage(
                model=response.model,
                backend=self._backend.name,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                source="chat",
            )

            # -- 9. Consistency validation --
            validation = await self._consistency_validator.validate(response_content)
            if validation.is_valid or attempt == max_retries:
                if not validation.is_valid:
                    log.warning(
                        "validation_failed_final",
                        severity=validation.overall_severity,
                    )
                break

            # Regenerate with constraints
            constraints = self._contradiction_resolver.build_constraints(validation)
            reaffirmation = constraints
            system_prompt = self._assembler.build(
                self.character,
                memories=[m.content for m in memories] if memories else None,
                emotional_state=emotional_desc,
                relationship_context=relationship_context,
                user_name=user_name,
                now=now,
            )
            system_prompt += f"\n\n[CORRECTION]\n{constraints}"
            log.info("regenerating_response", attempt=attempt + 1)

        # -- 10. Post-response updates --
        # Update conversation history
        if user_id not in self._conversations:
            self._conversations[user_id] = []
        self._conversations[user_id].append(Message(role="user", content=user_message))
        self._conversations[user_id].append(
            Message(role="assistant", content=response_content)
        )

        # Keep conversation history manageable
        max_history = self.settings.get("engine", {}).get("max_history", 40)
        if len(self._conversations[user_id]) > max_history:
            self._conversations[user_id] = self._conversations[user_id][-max_history:]

        # Store conversation turns
        user_turn = ConversationTurn(
            character_slug=self._slug,
            user_id=user_id,
            user_name=user_name,
            role="user",
            content=user_message,
            timestamp=now,
            entities_mentioned=entity_names,
        )
        assistant_turn = ConversationTurn(
            character_slug=self._slug,
            user_id=user_id,
            user_name=user_name,
            role="assistant",
            content=response_content,
            timestamp=now,
        )
        await self._sqlite_store.save_turn(user_turn)
        await self._sqlite_store.save_turn(assistant_turn)

        # Store as conversation memory
        conv_memory = Memory(
            content=f"{user_name} said: {user_message}",
            type=MemoryType.CONVERSATION,
            source=MemorySource.CONVERSATION,
            importance=0.3,
        )
        await self._sqlite_store.save_memory(conv_memory)
        await self._vector_store.add(
            self._slug, conv_memory.id, conv_memory.content, conv_memory.to_metadata()
        )

        # Track entities
        if nlp_result.entities:
            await self._entity_tracker.track_entities(
                nlp_result.entities, user_turn.id
            )

        # Update relationship
        sentiment = self._current_emotion.valence
        topics = self._nlp.extract_topics(user_message)
        await self._relationship_tracker.update_from_exchange(
            user_id, sentiment_score=sentiment, topics=topics
        )

        # Update emotion from character's own response
        if emotion_engine:
            try:
                await emotion_engine.process_response(response_content)
            except Exception:
                pass

        return response_content

    async def respond_stream(
        self,
        user_message: str,
        user_id: str = "cli_user",
        user_name: str = "someone",
        user_description: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream a character response chunk-by-chunk.

        Runs the same pre-processing pipeline as respond() (NLP, memory,
        emotion, prompt assembly) up front, then yields LLM chunks as they
        arrive. Post-response updates run after the stream ends.
        """
        if not self._ready:
            raise RuntimeError("Engine not initialized. Call setup() first.")

        now = datetime.now(timezone.utc)

        # Steps 1-7: identical to respond()
        nlp_result = await self._nlp.analyze(user_message)
        entity_names = [e.text for e in nlp_result.entities]

        emotional_desc = ""
        emotion_engine = self._emotion_engine
        if emotion_engine:
            try:
                if self._emotion_decay.should_decay():
                    self._current_emotion = self._emotion_decay.apply(
                        self._current_emotion, self._emotion_baseline
                    )
                self._current_emotion = await emotion_engine.process_user_message(user_message)
                emotional_desc = self._current_emotion.describe()
            except Exception as e:
                log.warning("emotion_processing_error", error=str(e))
        if not emotional_desc:
            emotional_desc = self._current_emotion.describe()

        memories = await self._retriever.retrieve(user_message, entities=entity_names)

        if self.character.research_enabled and len(memories) < 3 and self.character.knowledge_domains:
            msg_lower = user_message.lower()
            for domain in self.character.knowledge_domains:
                if any(word in msg_lower for word in domain.lower().split()):
                    if user_message not in self._active_research_topics:
                        asyncio.create_task(self._research_topic(user_message))
                    break

        relationship = await self._relationship_tracker.get_or_create(
            user_id, user_name, defaults=self.settings.get("relationships", {}),
        )
        relationship_context = relationship.describe(user_name)

        history = self._conversations.get(user_id, [])

        effective_relationship = relationship_context
        if user_description:
            effective_relationship = f"{relationship_context}\nAbout {user_name}: {user_description}"
        system_prompt = self._assembler.build(
            self.character,
            memories=[m.content for m in memories] if memories else None,
            emotional_state=emotional_desc,
            relationship_context=effective_relationship,
            user_name=user_name,
            now=now,
        )

        messages = list(history)
        messages.append(Message(role="user", content=user_message))

        request = CompletionRequest(
            system=system_prompt,
            messages=messages,
            max_tokens=self.settings.get("llm", {})
            .get(self._backend.name, {})
            .get("max_tokens", 1024),
            temperature=self.character.temperature
            or self.settings.get("llm", {})
            .get(self._backend.name, {})
            .get("temperature", 0.9),
        )

        # Step 8: stream LLM chunks
        full_text = ""
        async for chunk in self._backend.stream(request):
            full_text += chunk
            yield chunk

        # Step 9-10: post-response updates (same as respond)
        if user_id not in self._conversations:
            self._conversations[user_id] = []
        self._conversations[user_id].append(Message(role="user", content=user_message))
        self._conversations[user_id].append(Message(role="assistant", content=full_text))

        max_history = self.settings.get("engine", {}).get("max_history", 40)
        if len(self._conversations[user_id]) > max_history:
            self._conversations[user_id] = self._conversations[user_id][-max_history:]

        user_turn = ConversationTurn(
            character_slug=self._slug,
            user_id=user_id,
            user_name=user_name,
            role="user",
            content=user_message,
            timestamp=now,
            entities_mentioned=entity_names,
        )
        assistant_turn = ConversationTurn(
            character_slug=self._slug,
            user_id=user_id,
            user_name=user_name,
            role="assistant",
            content=full_text,
            timestamp=now,
        )
        await self._sqlite_store.save_turn(user_turn)
        await self._sqlite_store.save_turn(assistant_turn)

        conv_memory = Memory(
            content=f"{user_name} said: {user_message}",
            type=MemoryType.CONVERSATION,
            source=MemorySource.CONVERSATION,
            importance=0.3,
        )
        await self._sqlite_store.save_memory(conv_memory)
        await self._vector_store.add(
            self._slug, conv_memory.id, conv_memory.content, conv_memory.to_metadata()
        )

        if nlp_result.entities:
            await self._entity_tracker.track_entities(nlp_result.entities, user_turn.id)

        sentiment = self._current_emotion.valence
        topics = self._nlp.extract_topics(user_message)
        await self._relationship_tracker.update_from_exchange(
            user_id, sentiment_score=sentiment, topics=topics
        )

        if emotion_engine:
            try:
                await emotion_engine.process_response(full_text)
            except Exception:
                pass

    async def get_stats(self) -> dict[str, Any]:
        """Get engine statistics."""
        stats = {
            "character": self.character.name,
            "backend": self._backend.name if self._backend else "none",
            "memories_vector": self._vector_store.count(self._slug) if self._vector_store else 0,
            "memories_sqlite": await self._sqlite_store.memory_count() if self._sqlite_store else 0,
            "total_turns": await self._sqlite_store.turn_count() if self._sqlite_store else 0,
            "graph_nodes": self._knowledge_graph.node_count if self._knowledge_graph else 0,
            "graph_edges": self._knowledge_graph.edge_count if self._knowledge_graph else 0,
            "emotion": self._current_emotion.primary_emotion,
            "emotion_intensity": round(self._current_emotion.intensity, 2),
            "background_loops": self._background_running,
            "research_enabled": self.character.research_enabled,
        }
        if self._identity_anchor:
            stats["drift_rate"] = round(self._identity_anchor.drift_rate, 3)
        return stats

    # ------------------------------------------------------------------ #
    # Observability / introspection
    # ------------------------------------------------------------------ #

    async def get_memory_breakdown(self) -> dict:
        """Memory counts by type and source, plus recent memories."""
        total_sqlite = await self._sqlite_store.memory_count()
        total_vector = self._vector_store.count(self._slug) if self._vector_store else 0
        by_type = await self._sqlite_store.memory_count_by_type()
        by_source = await self._sqlite_store.memory_count_by_source()
        recent = await self._sqlite_store.recent_memories(limit=10)
        return {
            "total_sqlite": total_sqlite,
            "total_vector": total_vector,
            "by_type": by_type,
            "by_source": by_source,
            "recent": recent,
        }

    def get_emotion_state(self) -> dict:
        """Full emotion vector, baseline, primary/secondary."""
        current = self._current_emotion
        baseline = self._emotion_baseline
        return {
            "current": current.to_dict(),
            "baseline": baseline.to_dict(),
            "primary_emotion": current.primary_emotion,
            "secondary_emotion": current.secondary_emotion,
            "intensity": round(current.intensity, 4),
            "valence": round(current.valence, 4),
            "description": current.describe(),
        }

    async def get_relationships(self) -> list[dict]:
        """All per-user relationships."""
        rels = await self._relationship_tracker.get_all()
        return [
            {
                "user_id": r.user_id,
                "user_name": r.user_name,
                "familiarity": round(r.familiarity, 4),
                "trust": round(r.trust, 4),
                "affection": round(r.affection, 4),
                "respect": round(r.respect, 4),
                "interaction_count": r.interaction_count,
                "character_notes": r.character_notes,
                "topics_discussed": r.topics_discussed,
                "first_interaction": r.first_interaction.isoformat() if r.first_interaction else None,
                "last_interaction": r.last_interaction.isoformat() if r.last_interaction else None,
            }
            for r in rels
        ]

    async def get_relationship(self, user_id: str) -> dict | None:
        """Single user relationship."""
        r = await self._relationship_tracker.get_or_create(user_id)
        return {
            "user_id": r.user_id,
            "user_name": r.user_name,
            "familiarity": round(r.familiarity, 4),
            "trust": round(r.trust, 4),
            "affection": round(r.affection, 4),
            "respect": round(r.respect, 4),
            "interaction_count": r.interaction_count,
            "character_notes": r.character_notes,
            "topics_discussed": r.topics_discussed,
            "first_interaction": r.first_interaction.isoformat() if r.first_interaction else None,
            "last_interaction": r.last_interaction.isoformat() if r.last_interaction else None,
        }

    def get_knowledge_stats(self) -> dict:
        """Knowledge graph statistics."""
        kg = self._knowledge_graph
        # Count entities by type
        entities_by_type: dict[str, int] = {}
        for _, data in kg._graph.nodes(data=True):
            etype = data.get("type", "unknown")
            entities_by_type[etype] = entities_by_type.get(etype, 0) + 1

        # Count total facts (edges + non-meta node attributes)
        fact_count = kg.edge_count
        for _, data in kg._graph.nodes(data=True):
            fact_count += sum(1 for k in data if k not in ("type", "display_name"))

        # Recent entities (last 10 added — graph doesn't track order, so just return last 10 nodes)
        all_nodes = list(kg._graph.nodes(data=True))
        recent = [
            data.get("display_name", node)
            for node, data in all_nodes[-10:]
        ]

        return {
            "node_count": kg.node_count,
            "edge_count": kg.edge_count,
            "entities_by_type": entities_by_type,
            "fact_count": fact_count,
            "recent_entities": recent,
        }

    async def get_research_status(self) -> dict:
        """Research progress from SQLite tables."""
        seeds = await self._sqlite_store.research_seeds_summary()
        sources_count = await self._sqlite_store.research_sources_count()
        totals = await self._sqlite_store.research_totals()
        recent = await self._sqlite_store.research_sources_recent(limit=5)
        return {
            "enabled": self.character.research_enabled,
            **seeds,
            "sources_scraped": sources_count,
            "total_facts_extracted": totals["total_facts"],
            "total_memories_generated": totals["total_memories"],
            "recent_sources": recent,
        }

    def get_activity_status(self) -> dict:
        """Background loop status and timing."""
        loop_settings = self.settings.get("background", {})

        def _loop_info(last_run: datetime | None, interval_key: str, default: int) -> dict:
            return {
                "last_run": last_run.isoformat() if last_run else None,
                "interval_minutes": loop_settings.get(interval_key, default),
                "status": "running" if self._background_running else "stopped",
            }

        return {
            "loops_running": self._background_running,
            "synthesis": _loop_info(
                self._last_synthesis_run, "synthesis_interval_minutes", 10
            ),
            "consolidation": _loop_info(
                self._last_consolidation_run, "consolidation_interval_minutes", 60
            ),
            "bm25_rebuild": _loop_info(
                self._last_bm25_rebuild_run, "bm25_rebuild_interval_minutes", 15
            ),
            "drip_research": _loop_info(
                self._last_drip_research_run, "drip_research_interval_minutes", 60
            ),
        }

    async def get_usage(self) -> dict:
        """Aggregate token usage stats for this character."""
        return await self._sqlite_store.get_usage_summary()

    # ------------------------------------------------------------------ #
    # User data deletion
    # ------------------------------------------------------------------ #

    async def delete_user_data(
        self, user_id: str, user_name: str = ""
    ) -> dict[str, Any]:
        """Delete all data associated with a user across all stores."""
        result = await self._sqlite_store.delete_user_data(user_id, user_name)

        # Delete associated memories from vector store
        memory_ids = result.pop("memory_ids", [])
        if memory_ids:
            await self._vector_store.delete(self._slug, memory_ids)

        # Clear in-memory conversation history
        if user_id in self._conversations:
            del self._conversations[user_id]

        # Rebuild BM25 index since memories were removed
        await self._retriever.build_bm25_index()

        log.info("user_data_purged", user_id=user_id, **result)
        return result

    # ------------------------------------------------------------------ #
    # Background loops
    # ------------------------------------------------------------------ #

    async def start_background_loops(self) -> None:
        """Start all background maintenance loops as asyncio tasks."""
        if self._background_running:
            return
        self._background_running = True

        loop_settings = self.settings.get("background", {})
        consolidation_interval = loop_settings.get("consolidation_interval_minutes", 60)
        synthesis_interval = loop_settings.get("synthesis_interval_minutes", 10)
        bm25_rebuild_interval = loop_settings.get("bm25_rebuild_interval_minutes", 15)
        drip_interval = loop_settings.get("drip_research_interval_minutes", 60)

        # Initial research (first-boot only — skips already-researched seeds)
        if self.character.research_enabled and self.character.research_seeds:
            self._background_tasks.append(
                asyncio.create_task(self._run_initial_research())
            )

        # Periodic loops
        self._background_tasks.append(
            asyncio.create_task(
                self._loop_conversation_synthesis(synthesis_interval * 60)
            )
        )
        self._background_tasks.append(
            asyncio.create_task(
                self._loop_consolidation(consolidation_interval * 60)
            )
        )
        self._background_tasks.append(
            asyncio.create_task(
                self._loop_bm25_rebuild(bm25_rebuild_interval * 60)
            )
        )
        # Drip research: slowly process generated seeds when knowledge is thin
        if self.character.research_enabled:
            self._background_tasks.append(
                asyncio.create_task(
                    self._loop_drip_research(drip_interval * 60)
                )
            )

        log.info(
            "background_loops_started",
            consolidation_min=consolidation_interval,
            synthesis_min=synthesis_interval,
            drip_min=drip_interval,
            bm25_min=bm25_rebuild_interval,
        )

    async def stop_background_loops(self) -> None:
        """Cancel all background tasks gracefully."""
        self._background_running = False
        for task in self._background_tasks:
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
        self._background_tasks.clear()
        log.info("background_loops_stopped")

    async def _run_initial_research(self) -> None:
        """One-shot: run initial research scrape on boot."""
        try:
            await asyncio.sleep(5)  # Small delay to let the engine settle
            log.info("initial_research_starting")
            result = await self._research_loop.run_initial_research()
            if result.get("memories", 0) > 0:
                await self._retriever.build_bm25_index()
            log.info("initial_research_done", **result)
        except asyncio.CancelledError:
            return
        except Exception as e:
            log.error("initial_research_error", error=str(e))

    async def _loop_conversation_synthesis(self, interval_seconds: float) -> None:
        """Periodically convert recent conversation turns into first-person memories."""
        await asyncio.sleep(30)  # Wait a bit before the first run
        while self._background_running:
            try:
                turns = await self._sqlite_store.get_turns_since(
                    self._last_synthesis_time, limit=100
                )
                if turns:
                    # Group turns by user for separate synthesis
                    by_user: dict[str, list] = {}
                    for turn in turns:
                        by_user.setdefault(turn.user_id, []).append(turn)

                    total_memories = 0
                    for user_id, user_turns in by_user.items():
                        # Only synthesize if there's a meaningful exchange (at least 2 turns)
                        if len(user_turns) < 2:
                            continue
                        memories = await self._memory_generator.generate_from_conversation(
                            self.character.name,
                            self.character.core_identity or self.character.backstory or "",
                            user_turns,
                        )
                        total_memories += len(memories)

                    if total_memories > 0:
                        log.info(
                            "conversation_synthesis_complete",
                            memories=total_memories,
                            users=len(by_user),
                        )

                    self._last_synthesis_time = datetime.now(timezone.utc)
                    self._last_synthesis_run = datetime.now(timezone.utc)

            except asyncio.CancelledError:
                return
            except Exception as e:
                log.error("conversation_synthesis_error", error=str(e))

            await asyncio.sleep(interval_seconds)

    async def _loop_consolidation(self, interval_seconds: float) -> None:
        """Periodically run memory decay, clustering, and pruning."""
        await asyncio.sleep(120)  # Give the engine time to accumulate some memories
        while self._background_running:
            try:
                result = await self._consolidator.run_full_consolidation()
                self._last_consolidation_run = datetime.now(timezone.utc)
                log.info("consolidation_complete", **result)
            except asyncio.CancelledError:
                return
            except Exception as e:
                log.error("consolidation_error", error=str(e))

            await asyncio.sleep(interval_seconds)

    async def _loop_bm25_rebuild(self, interval_seconds: float) -> None:
        """Periodically rebuild the BM25 index as new memories arrive."""
        while self._background_running:
            await asyncio.sleep(interval_seconds)
            try:
                await self._retriever.build_bm25_index()
                self._last_bm25_rebuild_run = datetime.now(timezone.utc)
                log.debug("bm25_index_rebuilt")
            except asyncio.CancelledError:
                return
            except Exception as e:
                log.error("bm25_rebuild_error", error=str(e))

    async def _loop_drip_research(self, interval_seconds: float) -> None:
        """Slowly research generated seeds — only when knowledge is thin."""
        await asyncio.sleep(interval_seconds)
        while self._background_running:
            try:
                mem_count = await self._sqlite_store.memory_count()
                if mem_count < 50:
                    result = await self._research_loop.run_drip_research()
                    self._last_drip_research_run = datetime.now(timezone.utc)
                    if result.get("memories", 0) > 0:
                        await self._retriever.build_bm25_index()
                        log.info("drip_research_complete", **result)
                else:
                    log.debug("drip_research_skipped", memories=mem_count)
            except asyncio.CancelledError:
                return
            except Exception as e:
                log.error("drip_research_error", error=str(e))

            await asyncio.sleep(interval_seconds)

    async def _research_topic(self, topic: str) -> None:
        """Background task: research a topic that revealed a knowledge gap."""
        self._active_research_topics.add(topic)
        try:
            result = await self._research_loop.run_targeted_research([topic])
            if result.get("memories", 0) > 0:
                await self._retriever.build_bm25_index()
                log.info("targeted_research_complete", topic=topic[:60], **result)
        except Exception as e:
            log.error("targeted_research_error", topic=topic[:60], error=str(e))
        finally:
            self._active_research_topics.discard(topic)


def load_settings(settings_path: str = "config/settings.yaml") -> dict[str, Any]:
    """Load settings from YAML file."""
    path = Path(settings_path)
    if not path.exists():
        log.warning("settings_not_found", path=str(path))
        return {}
    with path.open() as f:
        return yaml.safe_load(f) or {}
