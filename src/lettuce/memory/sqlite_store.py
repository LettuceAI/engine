"""SQLite implementation of MemoryStore for relational data."""

from __future__ import annotations

from datetime import datetime, timezone

import aiosqlite
import structlog

from .models import Memory, MemoryType, MemorySource, ConversationTurn

log = structlog.get_logger()


class SQLiteMemoryStore:
    def __init__(self, conn: aiosqlite.Connection):
        self._conn = conn

    async def save_memory(self, memory: Memory) -> None:
        await self._conn.execute(
            """INSERT OR REPLACE INTO memories
               (id, content, type, source, importance, emotional_valence,
                emotional_intensity, tags, decay_factor, access_count,
                is_contradicted, created_at, last_accessed)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                memory.id,
                memory.content,
                memory.type.value,
                memory.source.value,
                memory.importance,
                memory.emotional_valence,
                memory.emotional_intensity,
                ",".join(memory.tags),
                memory.decay_factor,
                memory.access_count,
                int(memory.is_contradicted),
                memory.created_at.isoformat(),
                memory.last_accessed.isoformat(),
            ),
        )
        await self._conn.commit()

    async def get_memory(self, memory_id: str) -> Memory | None:
        cursor = await self._conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return Memory.from_row(dict(row))

    async def get_memories_by_type(
        self, memory_type: str, limit: int = 50
    ) -> list[Memory]:
        cursor = await self._conn.execute(
            "SELECT * FROM memories WHERE type = ? ORDER BY importance DESC LIMIT ?",
            (memory_type, limit),
        )
        rows = await cursor.fetchall()
        return [Memory.from_row(dict(r)) for r in rows]

    async def update_memory(self, memory: Memory) -> None:
        await self.save_memory(memory)

    async def delete_memory(self, memory_id: str) -> None:
        await self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        await self._conn.commit()

    async def get_all_memories(self, limit: int = 1000) -> list[Memory]:
        cursor = await self._conn.execute(
            "SELECT * FROM memories WHERE is_contradicted = 0 ORDER BY importance DESC LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [Memory.from_row(dict(r)) for r in rows]

    async def save_turn(self, turn: ConversationTurn) -> None:
        await self._conn.execute(
            """INSERT OR REPLACE INTO conversation_turns
               (id, user_id, user_name, role, content, timestamp,
                emotion_detected, entities_mentioned)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                turn.id,
                turn.user_id,
                turn.user_name,
                turn.role,
                turn.content,
                turn.timestamp.isoformat(),
                turn.emotion_detected,
                ",".join(turn.entities_mentioned),
            ),
        )
        await self._conn.commit()

    async def get_recent_turns(
        self, user_id: str, limit: int = 20
    ) -> list[ConversationTurn]:
        cursor = await self._conn.execute(
            """SELECT * FROM conversation_turns
               WHERE user_id = ?
               ORDER BY timestamp DESC LIMIT ?""",
            (user_id, limit),
        )
        rows = await cursor.fetchall()
        turns = []
        for r in rows:
            row = dict(r)
            entities_raw = row.get("entities_mentioned", "")
            entities = [e.strip() for e in entities_raw.split(",") if e.strip()] if entities_raw else []
            turns.append(
                ConversationTurn(
                    id=row["id"],
                    character_slug="",
                    user_id=row["user_id"],
                    user_name=row.get("user_name", ""),
                    role=row["role"],
                    content=row["content"],
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    emotion_detected=row.get("emotion_detected", ""),
                    entities_mentioned=entities,
                )
            )
        turns.reverse()  # Chronological order
        return turns

    async def memory_count(self) -> int:
        cursor = await self._conn.execute("SELECT COUNT(*) FROM memories")
        row = await cursor.fetchone()
        return row[0] if row else 0

    async def get_turns_since(
        self, since: datetime, limit: int = 100
    ) -> list[ConversationTurn]:
        """Get all conversation turns after a given timestamp."""
        cursor = await self._conn.execute(
            """SELECT * FROM conversation_turns
               WHERE timestamp > ?
               ORDER BY timestamp ASC LIMIT ?""",
            (since.isoformat(), limit),
        )
        rows = await cursor.fetchall()
        turns = []
        for r in rows:
            row = dict(r)
            entities_raw = row.get("entities_mentioned", "")
            entities = [e.strip() for e in entities_raw.split(",") if e.strip()] if entities_raw else []
            turns.append(
                ConversationTurn(
                    id=row["id"],
                    character_slug="",
                    user_id=row["user_id"],
                    user_name=row.get("user_name", ""),
                    role=row["role"],
                    content=row["content"],
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    emotion_detected=row.get("emotion_detected", ""),
                    entities_mentioned=entities,
                )
            )
        return turns

    async def turn_count(self, user_id: str | None = None) -> int:
        if user_id:
            cursor = await self._conn.execute(
                "SELECT COUNT(*) FROM conversation_turns WHERE user_id = ?", (user_id,)
            )
        else:
            cursor = await self._conn.execute("SELECT COUNT(*) FROM conversation_turns")
        row = await cursor.fetchone()
        return row[0] if row else 0

    # ------------------------------------------------------------------ #
    # Observability queries
    # ------------------------------------------------------------------ #

    async def memory_count_by_type(self) -> dict[str, int]:
        """Group count of memories by type."""
        cursor = await self._conn.execute(
            "SELECT type, COUNT(*) FROM memories GROUP BY type"
        )
        rows = await cursor.fetchall()
        return {row[0]: row[1] for row in rows}

    async def memory_count_by_source(self) -> dict[str, int]:
        """Group count of memories by source."""
        cursor = await self._conn.execute(
            "SELECT source, COUNT(*) FROM memories GROUP BY source"
        )
        rows = await cursor.fetchall()
        return {row[0]: row[1] for row in rows}

    async def recent_memories(self, limit: int = 10) -> list[dict]:
        """Most recently created memories."""
        cursor = await self._conn.execute(
            "SELECT * FROM memories ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
        results = []
        for r in rows:
            row = dict(r)
            tags_raw = row.get("tags", "")
            tags = [t.strip() for t in tags_raw.split(",") if t.strip()] if tags_raw else []
            results.append({
                "id": row["id"],
                "content": row["content"],
                "type": row.get("type", ""),
                "source": row.get("source", ""),
                "importance": row.get("importance", 0.0),
                "created_at": row.get("created_at", ""),
                "access_count": row.get("access_count", 0),
                "tags": tags,
            })
        return results

    async def research_seeds_summary(self) -> dict:
        """Count of total/researched/pending seeds."""
        cursor = await self._conn.execute(
            "SELECT COUNT(*) FROM research_seeds"
        )
        total = (await cursor.fetchone())[0]
        cursor = await self._conn.execute(
            "SELECT COUNT(*) FROM research_seeds WHERE researched = 1"
        )
        researched = (await cursor.fetchone())[0]
        return {
            "seeds_total": total,
            "seeds_researched": researched,
            "seeds_pending": total - researched,
        }

    async def research_sources_recent(self, limit: int = 5) -> list[dict]:
        """Recent research sources with stats."""
        cursor = await self._conn.execute(
            """SELECT url, seed, scraped_at, facts_extracted, memories_generated
               FROM research_sources ORDER BY scraped_at DESC LIMIT ?""",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            {
                "url": r[0],
                "seed": r[1],
                "scraped_at": r[2],
                "facts": r[3],
            }
            for r in rows
        ]

    async def research_sources_count(self) -> int:
        """Total number of research sources scraped."""
        cursor = await self._conn.execute("SELECT COUNT(*) FROM research_sources")
        row = await cursor.fetchone()
        return row[0] if row else 0

    async def research_totals(self) -> dict[str, int]:
        """Sum of facts_extracted and memories_generated across all sources."""
        cursor = await self._conn.execute(
            """SELECT COALESCE(SUM(facts_extracted), 0),
                      COALESCE(SUM(memories_generated), 0)
               FROM research_sources"""
        )
        row = await cursor.fetchone()
        return {"total_facts": row[0], "total_memories": row[1]}

    # ------------------------------------------------------------------ #
    # Usage tracking
    # ------------------------------------------------------------------ #

    async def log_usage(
        self, model: str, backend: str, input_tokens: int, output_tokens: int,
        source: str = "chat",
    ) -> None:
        """Record a single LLM call's token usage."""
        now = datetime.now(timezone.utc).isoformat()
        await self._conn.execute(
            """INSERT INTO usage_log (timestamp, model, backend, input_tokens, output_tokens, source)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (now, model, backend, input_tokens, output_tokens, source),
        )
        await self._conn.commit()

    async def get_usage_summary(self) -> dict:
        """Aggregate usage stats."""
        cursor = await self._conn.execute(
            """SELECT
                   COUNT(*) as total_calls,
                   COALESCE(SUM(input_tokens), 0) as total_input,
                   COALESCE(SUM(output_tokens), 0) as total_output
               FROM usage_log"""
        )
        row = await cursor.fetchone()
        total_calls, total_input, total_output = row

        # Per-model breakdown
        cursor = await self._conn.execute(
            """SELECT model, backend, COUNT(*), SUM(input_tokens), SUM(output_tokens)
               FROM usage_log GROUP BY model, backend"""
        )
        rows = await cursor.fetchall()
        by_model = [
            {
                "model": r[0],
                "backend": r[1],
                "calls": r[2],
                "input_tokens": r[3],
                "output_tokens": r[4],
            }
            for r in rows
        ]

        # Per-source breakdown (chat, synthesis, research, boost, etc.)
        cursor = await self._conn.execute(
            """SELECT source, COUNT(*), SUM(input_tokens), SUM(output_tokens)
               FROM usage_log GROUP BY source"""
        )
        rows = await cursor.fetchall()
        by_source = [
            {
                "source": r[0],
                "calls": r[1],
                "input_tokens": r[2],
                "output_tokens": r[3],
            }
            for r in rows
        ]

        return {
            "total_calls": total_calls,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_tokens": total_input + total_output,
            "by_model": by_model,
            "by_source": by_source,
        }

    # ------------------------------------------------------------------ #
    # Research tracking
    # ------------------------------------------------------------------ #

    async def get_researched_urls(self) -> set[str]:
        """Return all URLs that have already been scraped."""
        cursor = await self._conn.execute("SELECT url FROM research_sources")
        rows = await cursor.fetchall()
        return {r[0] for r in rows}

    async def save_research_source(
        self, url: str, seed: str, facts: int = 0, memories: int = 0
    ) -> None:
        """Record a completed scrape."""
        now = datetime.now(timezone.utc).isoformat()
        await self._conn.execute(
            """INSERT OR REPLACE INTO research_sources
               (url, seed, scraped_at, facts_extracted, memories_generated)
               VALUES (?, ?, ?, ?, ?)""",
            (url, seed, now, facts, memories),
        )
        await self._conn.commit()

    async def get_seed(self, query: str) -> dict | None:
        """Check if a research seed exists."""
        cursor = await self._conn.execute(
            "SELECT * FROM research_seeds WHERE query = ?", (query,)
        )
        row = await cursor.fetchone()
        return dict(row) if row else None

    async def save_seed(
        self, query: str, parent_seed: str = "", source: str = "config"
    ) -> None:
        """Insert a new research seed (ignores duplicates)."""
        now = datetime.now(timezone.utc).isoformat()
        await self._conn.execute(
            """INSERT OR IGNORE INTO research_seeds
               (query, parent_seed, source, researched, created_at)
               VALUES (?, ?, ?, 0, ?)""",
            (query, parent_seed, source, now),
        )
        await self._conn.commit()

    async def mark_seed_researched(self, query: str) -> None:
        """Mark a seed as researched."""
        await self._conn.execute(
            "UPDATE research_seeds SET researched = 1 WHERE query = ?", (query,)
        )
        await self._conn.commit()

    async def get_unresearched_seeds(
        self, source: str | None = None, limit: int = 5
    ) -> list[dict]:
        """Get seeds not yet researched, optionally filtered by source."""
        if source:
            cursor = await self._conn.execute(
                """SELECT * FROM research_seeds
                   WHERE researched = 0 AND source = ?
                   ORDER BY id ASC LIMIT ?""",
                (source, limit),
            )
        else:
            cursor = await self._conn.execute(
                """SELECT * FROM research_seeds
                   WHERE researched = 0
                   ORDER BY id ASC LIMIT ?""",
                (limit,),
            )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # User data deletion
    # ------------------------------------------------------------------ #

    async def delete_user_data(
        self, user_id: str, user_name: str = ""
    ) -> dict[str, int]:
        """Delete all data associated with a user. Returns counts of deleted rows."""
        counts: dict[str, int] = {}

        # Conversation turns
        cursor = await self._conn.execute(
            "SELECT COUNT(*) FROM conversation_turns WHERE user_id = ?", (user_id,)
        )
        row = await cursor.fetchone()
        counts["conversation_turns"] = row[0] if row else 0
        await self._conn.execute(
            "DELETE FROM conversation_turns WHERE user_id = ?", (user_id,)
        )

        # Relationships
        cursor = await self._conn.execute(
            "SELECT COUNT(*) FROM relationships WHERE user_id = ?", (user_id,)
        )
        row = await cursor.fetchone()
        counts["relationships"] = row[0] if row else 0
        await self._conn.execute(
            "DELETE FROM relationships WHERE user_id = ?", (user_id,)
        )

        # Memories mentioning this user
        memory_ids: list[str] = []
        if user_name:
            pattern = f"%{user_name} said:%"
            cursor = await self._conn.execute(
                "SELECT id FROM memories WHERE content LIKE ?", (pattern,)
            )
            rows = await cursor.fetchall()
            memory_ids = [r[0] for r in rows]
            if memory_ids:
                placeholders = ",".join("?" for _ in memory_ids)
                await self._conn.execute(
                    f"DELETE FROM memories WHERE id IN ({placeholders})",
                    memory_ids,
                )
        counts["memories"] = len(memory_ids)

        await self._conn.commit()
        log.info(
            "user_data_deleted",
            user_id=user_id,
            **counts,
        )
        return {**counts, "memory_ids": memory_ids}
