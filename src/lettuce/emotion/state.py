"""Plutchik 8-dimensional emotion vector model.

Emotions are vectors, not strings. Supports mathematical operations:
add, blend, decay, amplify. Each dimension is 0-1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Plutchik's 8 primary emotions
PLUTCHIK_DIMENSIONS = [
    "joy",
    "trust",
    "fear",
    "surprise",
    "sadness",
    "disgust",
    "anger",
    "anticipation",
]

# Opposite pairs (Plutchik's wheel)
OPPOSITES = {
    "joy": "sadness",
    "sadness": "joy",
    "trust": "disgust",
    "disgust": "trust",
    "fear": "anger",
    "anger": "fear",
    "surprise": "anticipation",
    "anticipation": "surprise",
}


@dataclass
class EmotionalState:
    """8-dimensional Plutchik emotion vector."""

    joy: float = 0.0
    trust: float = 0.0
    fear: float = 0.0
    surprise: float = 0.0
    sadness: float = 0.0
    disgust: float = 0.0
    anger: float = 0.0
    anticipation: float = 0.0

    def to_vector(self) -> np.ndarray:
        return np.array(
            [self.joy, self.trust, self.fear, self.surprise,
             self.sadness, self.disgust, self.anger, self.anticipation]
        )

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> EmotionalState:
        clamped = np.clip(vec, 0.0, 1.0)
        return cls(**dict(zip(PLUTCHIK_DIMENSIONS, clamped.tolist())))

    @classmethod
    def from_dict(cls, d: dict[str, float]) -> EmotionalState:
        filtered = {k: float(v) for k, v in d.items() if k in PLUTCHIK_DIMENSIONS}
        return cls(**filtered)

    def blend(self, other: EmotionalState, weight: float = 0.5) -> EmotionalState:
        """Blend two emotional states. weight=0 is self, weight=1 is other."""
        v1 = self.to_vector()
        v2 = other.to_vector()
        blended = v1 * (1 - weight) + v2 * weight
        return EmotionalState.from_vector(blended)

    def add(self, other: EmotionalState, scale: float = 1.0) -> EmotionalState:
        """Add another emotional state (scaled) to this one."""
        v1 = self.to_vector()
        v2 = other.to_vector() * scale
        return EmotionalState.from_vector(v1 + v2)

    def amplify(self, emotion: str, amount: float) -> EmotionalState:
        """Amplify a specific emotion, dampening its opposite."""
        vec = self.to_vector()
        idx = PLUTCHIK_DIMENSIONS.index(emotion)
        opposite = OPPOSITES[emotion]
        opp_idx = PLUTCHIK_DIMENSIONS.index(opposite)

        vec[idx] = min(1.0, vec[idx] + amount)
        vec[opp_idx] = max(0.0, vec[opp_idx] - amount * 0.5)
        return EmotionalState.from_vector(vec)

    def decay_toward(self, baseline: EmotionalState, rate: float) -> EmotionalState:
        """Exponential decay toward a baseline state."""
        v = self.to_vector()
        b = baseline.to_vector()
        decayed = b + (v - b) * np.exp(-rate)
        return EmotionalState.from_vector(decayed)

    @property
    def primary_emotion(self) -> str:
        vec = self.to_vector()
        return PLUTCHIK_DIMENSIONS[int(np.argmax(vec))]

    @property
    def secondary_emotion(self) -> str:
        vec = self.to_vector()
        sorted_idx = np.argsort(vec)[::-1]
        return PLUTCHIK_DIMENSIONS[sorted_idx[1]] if len(sorted_idx) > 1 else self.primary_emotion

    @property
    def intensity(self) -> float:
        """Overall emotional intensity (0-1)."""
        return float(np.mean(self.to_vector()))

    @property
    def valence(self) -> float:
        """Emotional valence (-1 to 1). Positive = pleasant, negative = unpleasant."""
        positive = self.joy + self.trust + self.anticipation + self.surprise * 0.5
        negative = self.sadness + self.anger + self.fear + self.disgust
        total = positive + negative
        if total == 0:
            return 0.0
        return float((positive - negative) / total)

    def describe(self) -> str:
        """Human-readable description of current emotional state."""
        primary = self.primary_emotion
        primary_val = getattr(self, primary)

        if primary_val < 0.2:
            return "I feel relatively neutral right now."

        intensity_word = "slightly" if primary_val < 0.4 else "quite" if primary_val < 0.7 else "intensely"
        secondary = self.secondary_emotion
        secondary_val = getattr(self, secondary)

        desc = f"I am feeling {intensity_word} {primary}"
        if secondary != primary and secondary_val > 0.3:
            desc += f", with an undercurrent of {secondary}"
        desc += "."

        return desc

    def to_dict(self) -> dict[str, float]:
        return {dim: getattr(self, dim) for dim in PLUTCHIK_DIMENSIONS}
