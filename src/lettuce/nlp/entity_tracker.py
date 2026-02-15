"""Persistent entity tracking across conversations.

Tracks who the character has talked to, what names come up, what places
are mentioned. Cross-references with the knowledge graph.
"""

from __future__ import annotations

from datetime import datetime, timezone

import aiosqlite
import structlog

from .pipeline import Entity

log = structlog.get_logger()


class EntityTracker:
    def __init__(self, conn: aiosqlite.Connection):
        self._conn = conn

    async def track_entities(
        self, entities: list[Entity], source_id: str
    ) -> None:
        """Record entity mentions from a conversation turn or memory."""
        now = datetime.now(timezone.utc).isoformat()
        for entity in entities:
            await self._conn.execute(
                """INSERT INTO entity_mentions
                   (entity_text, entity_label, normalized, mentioned_in, timestamp)
                   VALUES (?, ?, ?, ?, ?)""",
                (entity.text, entity.label, entity.normalized, source_id, now),
            )
        await self._conn.commit()

    async def get_frequent_entities(
        self, limit: int = 20, label: str | None = None
    ) -> list[dict]:
        """Get the most frequently mentioned entities."""
        if label:
            cursor = await self._conn.execute(
                """SELECT normalized, entity_label, COUNT(*) as count,
                          MAX(entity_text) as display_text
                   FROM entity_mentions
                   WHERE entity_label = ?
                   GROUP BY normalized
                   ORDER BY count DESC LIMIT ?""",
                (label, limit),
            )
        else:
            cursor = await self._conn.execute(
                """SELECT normalized, entity_label, COUNT(*) as count,
                          MAX(entity_text) as display_text
                   FROM entity_mentions
                   GROUP BY normalized
                   ORDER BY count DESC LIMIT ?""",
                (limit,),
            )

        rows = await cursor.fetchall()
        return [
            {
                "normalized": r["normalized"],
                "label": r["entity_label"],
                "count": r["count"],
                "display": r["display_text"],
            }
            for r in rows
        ]

    async def get_recent_entities(self, limit: int = 10) -> list[dict]:
        """Get the most recently mentioned entities."""
        cursor = await self._conn.execute(
            """SELECT DISTINCT normalized, entity_label, entity_text, timestamp
               FROM entity_mentions
               ORDER BY timestamp DESC LIMIT ?""",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [
            {
                "normalized": r["normalized"],
                "label": r["entity_label"],
                "display": r["entity_text"],
                "timestamp": r["timestamp"],
            }
            for r in rows
        ]
