"""Tests for relationship model."""

from lettuce.relationships.models import Relationship


def test_relationship_defaults():
    rel = Relationship(user_id="user1")
    assert rel.familiarity == 0.1
    assert rel.trust == 0.3
    assert rel.interaction_count == 0


def test_relationship_describe_stranger():
    rel = Relationship(user_id="user1", user_name="Alice")
    desc = rel.describe("Alice")
    assert "never spoken" in desc.lower()


def test_relationship_describe_familiar():
    rel = Relationship(
        user_id="user1",
        user_name="Bob",
        familiarity=0.8,
        trust=0.9,
        affection=0.7,
        interaction_count=15,
        topics_discussed=["war", "family", "music"],
    )
    desc = rel.describe("Bob")
    assert "15 times" in desc
    assert "trust" in desc.lower()
    assert "fond" in desc.lower()
    assert "war" in desc


def test_relationship_to_db_dict():
    rel = Relationship(user_id="user1", user_name="Test")
    d = rel.to_db_dict()
    assert d["user_id"] == "user1"
    assert isinstance(d["familiarity"], float)
