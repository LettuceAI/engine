"""Background research orchestrator — smart, demand-driven.

Research triggers:
1. First boot: research config seeds that have never been researched
2. Conversation gaps: research topics when memory retrieval finds nothing relevant
3. Drip: slowly research LLM-generated follow-up seeds when knowledge is thin

For each seed, searches the web via DuckDuckGo, scrapes the top results,
and optionally checks Wikipedia. Extracted content is synthesized into
structured facts and first-person memories. After synthesis, the LLM
generates follow-up search queries stored as future seeds.
"""

from __future__ import annotations

from typing import Any

import structlog

from .scrapers.wikipedia import WikipediaScraper, ScrapedContent
from .scrapers.fandom import FandomScraper
from .scrapers.general import GeneralScraper
from .synthesizer import ResearchSynthesizer
from ..identity.character import Character
from ..memory.generator import MemoryGenerator
from ..memory.sqlite_store import SQLiteMemoryStore

log = structlog.get_logger()


class ResearchLoop:
    def __init__(
        self,
        character: Character,
        synthesizer: ResearchSynthesizer,
        memory_generator: MemoryGenerator,
        sqlite_store: SQLiteMemoryStore,
    ):
        self._character = character
        self._synthesizer = synthesizer
        self._memory_gen = memory_generator
        self._store = sqlite_store
        self._wikipedia = WikipediaScraper()
        self._fandom = FandomScraper()
        self._general = GeneralScraper()
        self._processed_sources: set[str] = set()

    async def _load_processed_sources(self) -> None:
        """Load already-scraped URLs from the DB so we never re-scrape."""
        self._processed_sources = await self._store.get_researched_urls()
        log.debug("loaded_processed_sources", count=len(self._processed_sources))

    async def run_initial_research(self) -> dict[str, Any]:
        """First-boot research: insert config seeds and research any unresearched ones."""
        await self._load_processed_sources()

        # Ensure all config seeds exist in the DB
        for seed in self._character.research_seeds:
            await self._store.save_seed(seed, parent_seed="", source="config")

        # Only research seeds that haven't been researched yet
        unresearched = await self._store.get_unresearched_seeds(source="config")
        if not unresearched:
            log.info("all_config_seeds_already_researched")
            return {"scraped": 0, "facts": 0, "memories": 0}

        total_scraped = 0
        total_facts = 0
        total_memories = 0

        for seed_row in unresearched:
            query = seed_row["query"]
            log.info("researching_seed", seed=query)
            result = await self._research_seed(query)
            total_scraped += result["scraped"]
            total_facts += result["facts"]
            total_memories += result["memories"]
            await self._store.mark_seed_researched(query)

        log.info(
            "initial_research_complete",
            scraped=total_scraped,
            facts=total_facts,
            memories=total_memories,
        )
        return {
            "scraped": total_scraped,
            "facts": total_facts,
            "memories": total_memories,
        }

    async def _research_seed(self, query: str) -> dict[str, Any]:
        """Core research: search web, synthesize facts, generate memories, save sources."""
        content_items: list[ScrapedContent] = []

        if query.startswith(("http://", "https://")):
            result = await self._general.scrape_url(query)
            if result:
                content_items.append(result)
        else:
            web_results = await self._general.search(query, max_results=3)
            content_items.extend(web_results)

            wiki_results = await self._wikipedia.search(query)
            content_items.extend(wiki_results)

        total_facts = 0
        total_memories = 0

        for item in content_items:
            if item.url in self._processed_sources:
                continue
            self._processed_sources.add(item.url)

            try:
                syn_result = await self._synthesizer.synthesize(
                    item.content,
                    self._character.name,
                    source=item.url,
                )
                total_facts += syn_result.facts_added

                fact_texts = [f.as_text() for f in syn_result.facts]
                memories_generated = 0
                if fact_texts:
                    memories = await self._memory_gen.generate_from_facts(
                        self._character.name,
                        self._character.core_identity or self._character.backstory,
                        fact_texts,
                        count=3,
                    )
                    memories_generated = len(memories)
                    total_memories += memories_generated

                # Persist the source record
                await self._store.save_research_source(
                    url=item.url,
                    seed=query,
                    facts=syn_result.facts_added,
                    memories=memories_generated,
                )

                # Generate follow-up seeds from the facts
                if fact_texts:
                    await self._generate_followup_seeds(fact_texts, query)

            except Exception as e:
                log.warning("synthesis_error", source=item.url[:80], error=str(e))

        return {
            "scraped": len(content_items),
            "facts": total_facts,
            "memories": total_memories,
        }

    async def _generate_followup_seeds(
        self, facts: list[str], parent_seed: str
    ) -> None:
        """Ask the LLM for follow-up queries and store as generated seeds."""
        try:
            queries = await self._synthesizer.generate_followup_queries(
                facts, self._character.name
            )
            for q in queries:
                await self._store.save_seed(q, parent_seed=parent_seed, source="generated")
            if queries:
                log.info("followup_seeds_generated", count=len(queries), parent=parent_seed)
        except Exception as e:
            log.warning("followup_seed_generation_error", error=str(e))

    async def run_targeted_research(self, topics: list[str]) -> dict[str, Any]:
        """Conversation-driven: research specific topics that revealed knowledge gaps."""
        await self._load_processed_sources()

        total_scraped = 0
        total_facts = 0
        total_memories = 0

        for topic in topics:
            # Insert as a conversation-sourced seed
            await self._store.save_seed(topic, parent_seed="", source="conversation")

            # Check if it was already researched (save_seed ignores dupes)
            existing = await self._store.get_seed(topic)
            if existing and existing["researched"]:
                log.debug("topic_already_researched", topic=topic)
                continue

            log.info("targeted_research", topic=topic)
            result = await self._research_seed(topic)
            total_scraped += result["scraped"]
            total_facts += result["facts"]
            total_memories += result["memories"]
            await self._store.mark_seed_researched(topic)

        return {
            "scraped": total_scraped,
            "facts": total_facts,
            "memories": total_memories,
        }

    async def run_drip_research(self) -> dict[str, Any]:
        """Pick one unresearched generated seed and research it."""
        await self._load_processed_sources()

        seeds = await self._store.get_unresearched_seeds(source="generated", limit=1)
        if not seeds:
            return {"scraped": 0, "facts": 0, "memories": 0}

        seed_row = seeds[0]
        query = seed_row["query"]
        log.info("drip_research", seed=query)
        result = await self._research_seed(query)
        await self._store.mark_seed_researched(query)
        return result
