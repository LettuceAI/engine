"""Per-user Relationship model."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class Relationship:
    user_id: str
    user_name: str = ""

    # Dimensions (all 0-1)
    familiarity: float = 0.1
    trust: float = 0.3
    affection: float = 0.2
    respect: float = 0.3

    interaction_count: int = 0
    character_notes: str = ""  # Character's impressions of this user
    topics_discussed: list[str] = field(default_factory=list)

    first_interaction: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_interaction: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def describe(self, user_display: str = "") -> str:
        """Generate a first-person description of this relationship for prompt injection."""
        name = user_display or self.user_name or "this person"
        parts = []

        if self.interaction_count == 0:
            return f"I have never spoken with {name} before. They are a stranger to me."

        if self.interaction_count == 1:
            parts.append(f"I have spoken with {name} once before.")
        else:
            parts.append(
                f"I have spoken with {name} {self.interaction_count} times."
            )

        # Familiarity
        if self.familiarity > 0.7:
            parts.append(f"I know {name} well.")
        elif self.familiarity > 0.4:
            parts.append(f"I am getting to know {name}.")
        else:
            parts.append(f"I do not know {name} very well yet.")

        # Trust
        if self.trust > 0.7:
            parts.append(f"I trust {name}.")
        elif self.trust < 0.3:
            parts.append(f"I am wary of {name}.")

        # Affection
        if self.affection >= 0.7:
            parts.append(f"I am fond of {name}.")
        elif self.affection < 0.2:
            parts.append(f"I have no particular warmth toward {name}.")

        # Character notes (impressions)
        if self.character_notes:
            parts.append(self.character_notes)

        # Topics
        if self.topics_discussed:
            recent = self.topics_discussed[-5:]
            parts.append(f"We have discussed: {', '.join(recent)}.")

        return " ".join(parts)

    def to_db_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "user_name": self.user_name,
            "familiarity": self.familiarity,
            "trust": self.trust,
            "affection": self.affection,
            "respect": self.respect,
            "interaction_count": self.interaction_count,
            "character_notes": self.character_notes,
            "topics_discussed": ",".join(self.topics_discussed),
            "first_interaction": self.first_interaction.isoformat(),
            "last_interaction": self.last_interaction.isoformat(),
        }

    @classmethod
    def from_db_row(cls, row: dict) -> Relationship:
        topics_raw = row.get("topics_discussed", "")
        topics = [t.strip() for t in topics_raw.split(",") if t.strip()] if topics_raw else []
        return cls(
            user_id=row["user_id"],
            user_name=row.get("user_name", ""),
            familiarity=row.get("familiarity", 0.1),
            trust=row.get("trust", 0.3),
            affection=row.get("affection", 0.2),
            respect=row.get("respect", 0.3),
            interaction_count=row.get("interaction_count", 0),
            character_notes=row.get("character_notes", ""),
            topics_discussed=topics,
            first_interaction=datetime.fromisoformat(row["first_interaction"]) if row.get("first_interaction") else datetime.now(timezone.utc),
            last_interaction=datetime.fromisoformat(row["last_interaction"]) if row.get("last_interaction") else datetime.now(timezone.utc),
        )
