"""NumPy-based emotion decay toward baseline.

Implements Ebbinghaus-inspired exponential decay. Emotions naturally return
to the character's baseline over time unless reinforced.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import structlog

from .state import EmotionalState

log = structlog.get_logger()


class EmotionDecay:
    def __init__(self, decay_rate: float = 0.1, interval_minutes: float = 30):
        self._decay_rate = decay_rate
        self._interval_minutes = interval_minutes
        self._last_decay: datetime = datetime.now(timezone.utc)

    def apply(
        self,
        current: EmotionalState,
        baseline: EmotionalState,
        elapsed_minutes: float | None = None,
    ) -> EmotionalState:
        """Apply decay toward baseline based on elapsed time."""
        if elapsed_minutes is None:
            now = datetime.now(timezone.utc)
            elapsed_minutes = (now - self._last_decay).total_seconds() / 60
            self._last_decay = now

        if elapsed_minutes <= 0:
            return current

        # Number of decay intervals elapsed
        intervals = elapsed_minutes / self._interval_minutes

        # Exponential decay: current = baseline + (current - baseline) * e^(-rate * intervals)
        rate = self._decay_rate * intervals
        return current.decay_toward(baseline, rate)

    def should_decay(self) -> bool:
        """Check if enough time has passed for a decay tick."""
        now = datetime.now(timezone.utc)
        elapsed = (now - self._last_decay).total_seconds() / 60
        return elapsed >= self._interval_minutes
