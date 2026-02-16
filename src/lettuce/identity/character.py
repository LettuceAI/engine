"""Character definition — dataclass + YAML loader.

Supports two modes:
- Minimal seed: just role/setting/era, everything else gets generated
- Full definition: complete character spec with speech patterns, knowledge, etc.
"""

from __future__ import annotations

import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SpeechPatterns:
    formality: str = "casual"  # formal, casual, texting
    verbosity: str = "medium"  # terse, medium, verbose
    catchphrases: list[str] = field(default_factory=list)
    dialect: str = ""
    vocabulary_preferences: list[str] = field(default_factory=list)
    vocabulary_avoidances: list[str] = field(default_factory=list)
    text_style: str = "casual"  # formal, casual, texting
    filler_words: list[str] = field(default_factory=list)
    example_quotes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpeechPatterns:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class TimeBehavior:
    early_morning: str = ""  # 0000-0600
    morning: str = ""  # 0600-1200
    afternoon: str = ""  # 1200-1800
    evening: str = ""  # 1800-2200
    night: str = ""  # 2200-0000

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TimeBehavior:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class Character:
    # Required
    name: str

    # Identity
    era: str = "modern"
    setting: str = ""
    role: str = ""
    core_identity: str = ""  # First-person identity text
    backstory: str = ""
    personality_traits: list[str] = field(default_factory=list)

    # Speech
    speech_patterns: SpeechPatterns = field(default_factory=SpeechPatterns)

    # Knowledge
    knowledge_domains: list[str] = field(default_factory=list)
    knowledge_boundaries: list[str] = field(default_factory=list)
    research_seeds: list[str] = field(default_factory=list)

    # Physical behavior
    physical_description: str = ""
    physical_habits: list[str] = field(default_factory=list)
    idle_behaviors: list[str] = field(default_factory=list)
    time_behaviors: TimeBehavior = field(default_factory=TimeBehavior)

    # Time perception — how the character experiences/expresses time
    # Options: "modern" (2:30 PM), "24h" (1430 hours), "victorian", "medieval", "narrative"
    # Defaults to auto-detect from era if not set
    time_format: str = ""

    # Emotion baseline
    baseline_emotions: dict[str, float] = field(default_factory=dict)

    # Research
    research_enabled: bool = True  # Toggle all research for this character

    # LLM config overrides
    backend: str = ""
    model: str = ""
    temperature: float | None = None

    # Seed mode flag — set when character needs bootstrapping
    is_seed: bool = False
    seed_prompt: str = ""

    @property
    def needs_bootstrapping(self) -> bool:
        return self.is_seed or (not self.core_identity and not self.backstory)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Character:
        speech_raw = data.pop("speech_patterns", {})
        time_raw = data.pop("time_behaviors", {})

        known_fields = cls.__dataclass_fields__
        filtered = {k: v for k, v in data.items() if k in known_fields}

        char = cls(**filtered)
        if speech_raw:
            char.speech_patterns = SpeechPatterns.from_dict(speech_raw)
        if time_raw:
            char.time_behaviors = TimeBehavior.from_dict(time_raw)
        return char

    @classmethod
    def from_yaml(cls, path: str | Path) -> Character:
        path = Path(path)
        with path.open() as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)

    @classmethod
    def from_seed(cls, seed: str, name: str = "") -> Character:
        """Create a minimal character from a text seed.

        Examples: 'jazz musician, 1950s New York', 'Roman senator, 44 BC',
        'high school teacher, suburban Ohio, present day'
        """
        return cls(
            name=name or "Unknown",
            seed_prompt=seed,
            is_seed=True,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize character to a dict suitable for YAML/JSON output."""
        data: dict[str, Any] = {}
        for k in self.__dataclass_fields__:
            val = getattr(self, k)
            if k == "speech_patterns":
                data[k] = val.to_dict()
            elif k == "time_behaviors":
                data[k] = val.to_dict()
            else:
                data[k] = val
        return data

    def to_yaml(self) -> str:
        """Serialize character to YAML string."""
        return yaml.dump(self.to_dict(), default_flow_style=False, sort_keys=False)

    def slug(self) -> str:
        return self.name.lower().replace(" ", "_").replace(".", "")
