"""Tests for character loading and identity system."""

from pathlib import Path

from lettuce.identity.character import Character, SpeechPatterns


def test_character_from_yaml():
    char = Character.from_yaml("config/characters/sherlock_holmes.yaml")
    assert char.name == "Sherlock Holmes"
    assert "Victorian" in char.era
    assert char.speech_patterns.formality == "formal"
    assert len(char.speech_patterns.catchphrases) > 0
    assert len(char.knowledge_domains) > 0
    assert len(char.knowledge_boundaries) > 0


def test_character_from_seed():
    char = Character.from_seed("US Army infantry, Afghanistan, 2012", name="Jake")
    assert char.name == "Jake"
    assert char.is_seed
    assert char.needs_bootstrapping


def test_character_slug():
    char = Character(name="Sherlock Holmes")
    assert char.slug() == "sherlock_holmes"


def test_speech_patterns_from_dict():
    sp = SpeechPatterns.from_dict({
        "formality": "casual",
        "text_style": "texting",
        "filler_words": ["like", "dude"],
    })
    assert sp.formality == "casual"
    assert sp.text_style == "texting"
    assert "like" in sp.filler_words


def test_soldier_character():
    char = Character.from_yaml("config/characters/soldier_example.yaml")
    assert char.name == "Jake Torres"
    assert char.speech_patterns.text_style == "texting"
    assert not char.needs_bootstrapping
