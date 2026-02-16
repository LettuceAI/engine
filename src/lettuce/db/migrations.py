"""Schema creation for character databases."""

from __future__ import annotations

import aiosqlite
import structlog

log = structlog.get_logger()


async def run_migrations(conn: aiosqlite.Connection) -> None:
    """Create all tables if they don't exist."""

    await conn.executescript("""
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            type TEXT NOT NULL,
            source TEXT NOT NULL,
            importance REAL DEFAULT 0.5,
            emotional_valence REAL DEFAULT 0.0,
            emotional_intensity REAL DEFAULT 0.0,
            tags TEXT DEFAULT '',
            decay_factor REAL DEFAULT 1.0,
            access_count INTEGER DEFAULT 0,
            is_contradicted INTEGER DEFAULT 0,
            created_at TEXT NOT NULL,
            last_accessed TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(type);
        CREATE INDEX IF NOT EXISTS idx_memories_source ON memories(source);
        CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories(importance DESC);

        CREATE TABLE IF NOT EXISTS conversation_turns (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            user_name TEXT DEFAULT '',
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            emotion_detected TEXT DEFAULT '',
            entities_mentioned TEXT DEFAULT ''
        );

        CREATE INDEX IF NOT EXISTS idx_turns_user ON conversation_turns(user_id);
        CREATE INDEX IF NOT EXISTS idx_turns_timestamp ON conversation_turns(timestamp DESC);

        CREATE TABLE IF NOT EXISTS relationships (
            user_id TEXT PRIMARY KEY,
            user_name TEXT DEFAULT '',
            familiarity REAL DEFAULT 0.1,
            trust REAL DEFAULT 0.3,
            affection REAL DEFAULT 0.2,
            respect REAL DEFAULT 0.3,
            interaction_count INTEGER DEFAULT 0,
            character_notes TEXT DEFAULT '',
            topics_discussed TEXT DEFAULT '',
            first_interaction TEXT NOT NULL,
            last_interaction TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS entity_mentions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_text TEXT NOT NULL,
            entity_label TEXT NOT NULL,
            normalized TEXT NOT NULL,
            mentioned_in TEXT NOT NULL,
            timestamp TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_entity_normalized ON entity_mentions(normalized);

        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS research_sources (
            url TEXT PRIMARY KEY,
            seed TEXT NOT NULL,
            scraped_at TEXT NOT NULL,
            facts_extracted INTEGER DEFAULT 0,
            memories_generated INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS research_seeds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query TEXT NOT NULL UNIQUE,
            parent_seed TEXT DEFAULT '',
            source TEXT NOT NULL,
            researched INTEGER DEFAULT 0,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_seeds_source ON research_seeds(source);
        CREATE INDEX IF NOT EXISTS idx_seeds_researched ON research_seeds(researched);

        CREATE TABLE IF NOT EXISTS usage_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            model TEXT NOT NULL,
            backend TEXT NOT NULL,
            input_tokens INTEGER DEFAULT 0,
            output_tokens INTEGER DEFAULT 0,
            source TEXT DEFAULT 'chat'
        );

        CREATE INDEX IF NOT EXISTS idx_usage_timestamp ON usage_log(timestamp DESC);
        CREATE INDEX IF NOT EXISTS idx_usage_model ON usage_log(model);
    """)

    await conn.commit()
    log.info("migrations_complete")
