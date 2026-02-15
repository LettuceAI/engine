"""Gradual relationship evolution based on conversation dynamics."""

from __future__ import annotations

from datetime import datetime, timezone

import aiosqlite
import structlog

from .models import Relationship

log = structlog.get_logger()


class RelationshipTracker:
    def __init__(self, conn: aiosqlite.Connection):
        self._conn = conn

    async def get_or_create(
        self,
        user_id: str,
        user_name: str = "",
        defaults: dict | None = None,
    ) -> Relationship:
        """Get existing relationship or create a new one."""
        cursor = await self._conn.execute(
            "SELECT * FROM relationships WHERE user_id = ?", (user_id,)
        )
        row = await cursor.fetchone()
        if row:
            return Relationship.from_db_row(dict(row))

        defaults = defaults or {}
        rel = Relationship(
            user_id=user_id,
            user_name=user_name,
            familiarity=defaults.get("familiarity", 0.1),
            trust=defaults.get("trust", 0.3),
            affection=defaults.get("affection", 0.2),
            respect=defaults.get("respect", 0.3),
        )
        await self._save(rel)
        return rel

    async def update_from_exchange(
        self,
        user_id: str,
        sentiment_score: float,
        topics: list[str] | None = None,
    ) -> Relationship:
        """Update relationship based on a conversation exchange.

        sentiment_score: -1 (hostile) to 1 (warm/friendly)
        """
        rel = await self.get_or_create(user_id)

        rel.interaction_count += 1
        rel.last_interaction = datetime.now(timezone.utc)

        # Familiarity always increases slightly with interaction
        rel.familiarity = min(1.0, rel.familiarity + 0.02)

        # Trust adjusts based on sentiment
        trust_delta = sentiment_score * 0.03
        rel.trust = max(0.0, min(1.0, rel.trust + trust_delta))

        # Affection adjusts similarly
        affection_delta = sentiment_score * 0.02
        rel.affection = max(0.0, min(1.0, rel.affection + affection_delta))

        # Respect increases with substantive conversation
        if topics:
            rel.respect = min(1.0, rel.respect + 0.01)
            for topic in topics:
                if topic not in rel.topics_discussed:
                    rel.topics_discussed.append(topic)
            # Keep topics list manageable
            if len(rel.topics_discussed) > 50:
                rel.topics_discussed = rel.topics_discussed[-50:]

        await self._save(rel)
        return rel

    async def add_character_note(self, user_id: str, note: str) -> None:
        """Add a character's impression/note about a user."""
        rel = await self.get_or_create(user_id)
        if rel.character_notes:
            rel.character_notes += f" {note}"
        else:
            rel.character_notes = note
        # Keep notes from growing too long
        if len(rel.character_notes) > 500:
            rel.character_notes = rel.character_notes[-500:]
        await self._save(rel)

    async def _save(self, rel: Relationship) -> None:
        d = rel.to_db_dict()
        await self._conn.execute(
            """INSERT OR REPLACE INTO relationships
               (user_id, user_name, familiarity, trust, affection, respect,
                interaction_count, character_notes, topics_discussed,
                first_interaction, last_interaction)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                d["user_id"],
                d["user_name"],
                d["familiarity"],
                d["trust"],
                d["affection"],
                d["respect"],
                d["interaction_count"],
                d["character_notes"],
                d["topics_discussed"],
                d["first_interaction"],
                d["last_interaction"],
            ),
        )
        await self._conn.commit()

    async def get_all(self) -> list[Relationship]:
        cursor = await self._conn.execute("SELECT * FROM relationships")
        rows = await cursor.fetchall()
        return [Relationship.from_db_row(dict(r)) for r in rows]
