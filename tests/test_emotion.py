"""Tests for the Plutchik emotion model."""

import numpy as np

from lettuce.emotion.state import EmotionalState, PLUTCHIK_DIMENSIONS
from lettuce.emotion.decay import EmotionDecay


def test_emotional_state_creation():
    state = EmotionalState(joy=0.8, sadness=0.1)
    assert state.primary_emotion == "joy"
    assert state.valence > 0


def test_emotional_state_blend():
    happy = EmotionalState(joy=1.0)
    sad = EmotionalState(sadness=1.0)
    blended = happy.blend(sad, weight=0.5)
    assert blended.joy == 0.5
    assert blended.sadness == 0.5


def test_emotional_state_amplify():
    state = EmotionalState(anger=0.3, fear=0.5)
    amplified = state.amplify("anger", 0.4)
    assert amplified.anger > state.anger
    assert amplified.fear < state.fear  # Opposite dampened


def test_emotional_state_decay():
    excited = EmotionalState(joy=0.9, anticipation=0.8)
    baseline = EmotionalState(joy=0.3, anticipation=0.3)
    decayed = excited.decay_toward(baseline, rate=1.0)
    # Should be closer to baseline
    assert decayed.joy < excited.joy
    assert decayed.joy > baseline.joy


def test_emotional_state_describe():
    state = EmotionalState(anger=0.8, disgust=0.4)
    desc = state.describe()
    assert "anger" in desc.lower()


def test_emotion_decay_timing():
    decay = EmotionDecay(decay_rate=0.1, interval_minutes=30)
    baseline = EmotionalState(joy=0.3)
    current = EmotionalState(joy=0.9)

    # Apply decay for 60 minutes
    result = decay.apply(current, baseline, elapsed_minutes=60)
    assert result.joy < current.joy
    assert result.joy > baseline.joy


def test_from_dict():
    state = EmotionalState.from_dict({"joy": 0.5, "anger": 0.3, "unknown_field": 0.9})
    assert state.joy == 0.5
    assert state.anger == 0.3
