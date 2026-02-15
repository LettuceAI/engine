"""Tests for time awareness mapping."""

from datetime import datetime, timezone

from lettuce.identity.character import Character
from lettuce.identity.time_awareness import build_time_context


def test_modern_character_time():
    char = Character(name="Test", era="modern")
    now = datetime(2024, 6, 15, 14, 30, tzinfo=timezone.utc)
    ctx = build_time_context(char, now)

    assert "2:30 pm" in ctx.character_time_str
    assert ctx.period == "afternoon"
    assert "Saturday" in ctx.day_context


def test_24h_time_format():
    """Characters can explicitly declare 24h time format."""
    char = Character(name="Pilot", era="modern", time_format="24h")
    now = datetime(2024, 3, 10, 3, 15, tzinfo=timezone.utc)
    ctx = build_time_context(char, now)

    assert "0315 hours" in ctx.character_time_str
    assert ctx.period == "early_morning"


def test_victorian_time():
    char = Character(name="Holmes", era="Victorian England, late 19th century")
    now = datetime(2024, 12, 25, 20, 0, tzinfo=timezone.utc)
    ctx = build_time_context(char, now)

    assert "evening" in ctx.character_time_str
    assert ctx.period == "evening"


def test_medieval_time():
    char = Character(name="Knight", era="medieval England")
    now = datetime(2024, 7, 1, 13, 0, tzinfo=timezone.utc)
    ctx = build_time_context(char, now)

    assert "midday" in ctx.character_time_str
    assert ctx.period == "afternoon"


def test_narrative_time_format():
    """Narrative format gives vague, literary time descriptions."""
    char = Character(name="Dream Walker", time_format="narrative")
    now = datetime(2024, 1, 15, 2, 0, tzinfo=timezone.utc)
    ctx = build_time_context(char, now)

    assert "dead of night" in ctx.character_time_str


def test_explicit_format_overrides_era():
    """An explicit time_format should win over era inference."""
    char = Character(name="Victorian Rebel", era="Victorian", time_format="modern")
    now = datetime(2024, 6, 15, 14, 30, tzinfo=timezone.utc)
    ctx = build_time_context(char, now)

    assert "2:30 pm" in ctx.character_time_str


def test_time_behavior_injection():
    char = Character(name="Test", era="modern")
    char.time_behaviors.afternoon = "I'm usually at work right now."
    now = datetime(2024, 6, 15, 14, 0, tzinfo=timezone.utc)
    ctx = build_time_context(char, now)

    assert "at work" in ctx.full_text
