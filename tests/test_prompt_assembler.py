"""Tests for the prompt assembler."""

from lettuce.identity.character import Character
from lettuce.identity.prompt_assembler import PromptAssembler


def test_assembler_basic():
    char = Character(
        name="Test Character",
        core_identity="I am a test character.",
        era="modern",
        setting="A testing environment.",
    )
    assembler = PromptAssembler()
    prompt = assembler.build(char, user_name="Tester")

    assert "IDENTITY CORE" in prompt
    assert "I am a test character" in prompt
    assert "HOW I SPEAK" in prompt
    assert "Tester" in prompt


def test_assembler_with_memories():
    char = Character(name="Test", core_identity="I am test.")
    assembler = PromptAssembler()
    prompt = assembler.build(
        char,
        memories=["I remember the rain.", "The door was red."],
        user_name="User",
    )
    assert "MY MEMORIES" in prompt
    assert "I remember the rain" in prompt


def test_assembler_anti_ai_rules():
    char = Character(name="Test")
    assembler = PromptAssembler()
    prompt = assembler.build(char, user_name="User")

    assert "certainly" in prompt.lower()
    assert "bullet points" in prompt.lower()
    assert "I understand" in prompt


def test_assembler_knowledge_boundaries():
    char = Character(
        name="Test",
        knowledge_boundaries=["I know nothing about technology"],
    )
    assembler = PromptAssembler()
    prompt = assembler.build(char, user_name="User")

    assert "WHAT I DO NOT KNOW" in prompt
    assert "technology" in prompt


def test_assembler_sherlock():
    char = Character.from_yaml("config/characters/sherlock_holmes.yaml")
    assembler = PromptAssembler()
    prompt = assembler.build(char, user_name="Watson")

    assert "Sherlock Holmes" in prompt
    assert "Watson" in prompt
    assert "formal" in prompt.lower() or "precision" in prompt.lower()
    assert "Elementary" in prompt or "game is afoot" in prompt
