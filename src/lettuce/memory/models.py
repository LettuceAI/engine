"""Memory dataclasses — Episodic, Semantic, Emotional, Conversation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class MemoryType(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    EMOTIONAL = "emotional"
    CONVERSATION = "conversation"


class MemorySource(str, Enum):
    GENERATED = "generated"
    CANONICAL = "canonical"
    CONVERSATION = "conversation"
    CONSOLIDATED = "consolidated"
    RESEARCH = "research"


@dataclass
class Memory:
    content: str
    type: MemoryType
    source: MemorySource

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    importance: float = 0.5  # 0-1
    emotional_valence: float = 0.0  # -1 to 1
    emotional_intensity: float = 0.0  # 0-1
    tags: list[str] = field(default_factory=list)
    decay_factor: float = 1.0
    access_count: int = 0
    is_contradicted: bool = False

    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # Populated at retrieval time
    relevance_score: float = 0.0

    def to_metadata(self) -> dict:
        """Convert to flat dict for ChromaDB metadata."""
        return {
            "type": self.type.value,
            "source": self.source.value,
            "importance": self.importance,
            "emotional_valence": self.emotional_valence,
            "emotional_intensity": self.emotional_intensity,
            "decay_factor": self.decay_factor,
            "access_count": self.access_count,
            "is_contradicted": self.is_contradicted,
            "created_at": self.created_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "tags": ",".join(self.tags) if self.tags else "",
        }

    @classmethod
    def from_row(cls, row: dict) -> Memory:
        """Create from a database row dict."""
        tags_raw = row.get("tags", "")
        tags = [t.strip() for t in tags_raw.split(",") if t.strip()] if tags_raw else []

        return cls(
            id=row["id"],
            content=row["content"],
            type=MemoryType(row["type"]),
            source=MemorySource(row["source"]),
            importance=row.get("importance", 0.5),
            emotional_valence=row.get("emotional_valence", 0.0),
            emotional_intensity=row.get("emotional_intensity", 0.0),
            tags=tags,
            decay_factor=row.get("decay_factor", 1.0),
            access_count=row.get("access_count", 0),
            is_contradicted=bool(row.get("is_contradicted", False)),
            created_at=datetime.fromisoformat(row["created_at"]) if row.get("created_at") else datetime.now(timezone.utc),
            last_accessed=datetime.fromisoformat(row["last_accessed"]) if row.get("last_accessed") else datetime.now(timezone.utc),
        )


@dataclass
class ConversationTurn:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    character_slug: str = ""
    user_id: str = ""
    user_name: str = ""
    role: str = ""  # "user" or "assistant"
    content: str = ""
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    emotion_detected: str = ""
    entities_mentioned: list[str] = field(default_factory=list)
