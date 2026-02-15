"""Emotion engine — ML classifier + Plutchik vector math.

Per-turn flow:
1. Classifier detects emotion in user message
2. Plutchik vector math computes character's emotional response
3. Only calls LLM for complex/ambiguous emotional shifts
"""

from __future__ import annotations

import structlog

from .state import EmotionalState
from ..nlp.emotion_classifier import EmotionClassifier

log = structlog.get_logger()

# Personality modifiers: how different traits affect emotional responses
_TRAIT_MODIFIERS = {
    "stoic": {"anger": 0.3, "sadness": 0.3, "joy": 0.5, "fear": 0.3},
    "emotional": {"anger": 1.5, "sadness": 1.5, "joy": 1.5, "fear": 1.2},
    "aggressive": {"anger": 1.8, "disgust": 1.3, "fear": 0.5},
    "empathetic": {"trust": 1.5, "joy": 1.2, "sadness": 1.3},
    "anxious": {"fear": 1.5, "anticipation": 1.3, "surprise": 1.3},
    "cheerful": {"joy": 1.5, "trust": 1.2, "sadness": 0.5},
    "cynical": {"disgust": 1.3, "trust": 0.5, "joy": 0.7},
    "curious": {"anticipation": 1.5, "surprise": 1.2},
}


class EmotionEngine:
    def __init__(
        self,
        classifier: EmotionClassifier,
        baseline: EmotionalState,
        personality_traits: list[str] | None = None,
        complex_shift_threshold: float = 0.6,
    ):
        self._classifier = classifier
        self._baseline = baseline
        self._current = EmotionalState.from_vector(baseline.to_vector().copy())
        self._traits = personality_traits or []
        self._threshold = complex_shift_threshold

        # Compute trait modifiers
        self._modifiers = self._compute_trait_modifiers()

    def _compute_trait_modifiers(self) -> dict[str, float]:
        """Average personality trait modifiers into per-dimension multipliers."""
        combined: dict[str, float] = {}
        count = 0
        for trait in self._traits:
            trait_lower = trait.lower()
            for key, mods in _TRAIT_MODIFIERS.items():
                if key in trait_lower:
                    for dim, mult in mods.items():
                        combined[dim] = combined.get(dim, 1.0) * mult
                    count += 1
                    break

        return combined if count > 0 else {}

    async def process_user_message(self, message: str) -> EmotionalState:
        """Process a user message and update the character's emotional state."""
        classification = await self._classifier.classify(message)

        log.debug(
            "emotion_classified",
            label=classification.label,
            score=classification.score,
            primary=classification.plutchik_state.primary_emotion,
        )

        # Apply personality modifiers to the detected emotion
        detected = classification.plutchik_state
        if self._modifiers:
            vec = detected.to_vector()
            from .state import PLUTCHIK_DIMENSIONS
            for i, dim in enumerate(PLUTCHIK_DIMENSIONS):
                if dim in self._modifiers:
                    vec[i] *= self._modifiers[dim]
            detected = EmotionalState.from_vector(vec)

        # Blend detected emotion into current state
        # Weight depends on the strength of the detected emotion
        blend_weight = min(0.4, classification.score * 0.5)
        self._current = self._current.blend(detected, weight=blend_weight)

        return self._current

    async def process_response(self, response: str) -> EmotionalState:
        """Analyze the character's own response to fine-tune emotional state."""
        classification = await self._classifier.classify(response)

        # Character's own words reinforce their emotional state
        blend_weight = min(0.2, classification.score * 0.3)
        self._current = self._current.blend(
            classification.plutchik_state, weight=blend_weight
        )

        return self._current

    def apply_event(self, emotion: str, intensity: float) -> EmotionalState:
        """Apply a discrete emotional event (e.g., betrayal, good news)."""
        self._current = self._current.amplify(emotion, intensity)
        return self._current

    @property
    def current_state(self) -> EmotionalState:
        return self._current

    @property
    def needs_complex_processing(self) -> bool:
        """Check if the current emotional shift is complex enough to warrant LLM processing."""
        delta = abs(self._current.to_vector() - self._baseline.to_vector())
        max_shift = float(delta.max())
        return max_shift > self._threshold

    def describe_state(self) -> str:
        """Get a human-readable description for prompt injection."""
        return self._current.describe()
