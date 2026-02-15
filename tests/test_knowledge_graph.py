"""Tests for the knowledge graph."""

import tempfile

from lettuce.knowledge.graph import KnowledgeGraph


def test_add_and_query_entity():
    with tempfile.TemporaryDirectory() as tmp:
        graph = KnowledgeGraph("test", tmp)
        graph.add_entity("Sherlock Holmes", "person", {"occupation": "detective"})

        assert graph.has_entity("Sherlock Holmes")
        entity = graph.get_entity("sherlock holmes")
        assert entity["type"] == "person"
        assert entity["occupation"] == "detective"


def test_add_relationship():
    with tempfile.TemporaryDirectory() as tmp:
        graph = KnowledgeGraph("test", tmp)
        graph.add_entity("Sherlock Holmes", "person")
        graph.add_entity("Dr. Watson", "person")
        graph.add_relationship("Sherlock Holmes", "Dr. Watson", "friend_of")

        related = graph.get_related("Sherlock Holmes")
        assert len(related) > 0
        assert any(r["entity"] == "dr. watson" for r in related)


def test_save_and_load():
    with tempfile.TemporaryDirectory() as tmp:
        graph = KnowledgeGraph("test", tmp)
        graph.add_entity("Test Entity", "concept")
        graph.save()

        # Load a new instance
        graph2 = KnowledgeGraph("test", tmp)
        assert graph2.has_entity("Test Entity")


def test_get_all_facts():
    with tempfile.TemporaryDirectory() as tmp:
        graph = KnowledgeGraph("test", tmp)
        graph.add_entity("Holmes", "person", {"occupation": "detective"})
        graph.add_entity("221B Baker St", "location")
        graph.add_relationship("Holmes", "221B Baker St", "lives_at")

        facts = graph.get_all_facts_about("Holmes")
        assert len(facts) >= 2  # occupation + lives_at
        assert any("detective" in f for f in facts)
        assert any("lives_at" in f for f in facts)


def test_contradiction_detection():
    with tempfile.TemporaryDirectory() as tmp:
        graph = KnowledgeGraph("test", tmp)
        graph.add_entity("Holmes", "person", {"occupation": "detective"})

        contradictions = graph.find_contradictions("Holmes", "occupation", "baker")
        assert len(contradictions) > 0

        no_contradictions = graph.find_contradictions("Holmes", "occupation", "detective")
        assert len(no_contradictions) == 0
