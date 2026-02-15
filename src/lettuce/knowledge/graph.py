"""NetworkX knowledge graph — entities, relationships, facts.

Each character has its own graph. Nodes are entities (people, places, events,
objects, concepts). Edges are typed relationships. Serialized as GraphML.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx
import structlog

log = structlog.get_logger()


class KnowledgeGraph:
    def __init__(self, character_slug: str, data_dir: str = "./data"):
        self._slug = character_slug
        self._data_dir = Path(data_dir)
        self._graph_path = self._data_dir / f"{character_slug}_knowledge.graphml"
        self._graph: nx.DiGraph = nx.DiGraph()
        self._load()

    def _load(self) -> None:
        if self._graph_path.exists():
            try:
                self._graph = nx.read_graphml(str(self._graph_path))
                log.info(
                    "knowledge_graph_loaded",
                    character=self._slug,
                    nodes=self._graph.number_of_nodes(),
                    edges=self._graph.number_of_edges(),
                )
            except Exception as e:
                log.warning("knowledge_graph_load_failed", error=str(e))
                self._graph = nx.DiGraph()
        else:
            log.debug("knowledge_graph_new", character=self._slug)

    def save(self) -> None:
        self._data_dir.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(self._graph, str(self._graph_path))
        log.debug(
            "knowledge_graph_saved",
            nodes=self._graph.number_of_nodes(),
            edges=self._graph.number_of_edges(),
        )

    def add_entity(
        self,
        name: str,
        entity_type: str,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        """Add or update an entity node."""
        normalized = name.strip().lower()
        attrs = {"type": entity_type, "display_name": name}
        if attributes:
            attrs.update({k: str(v) for k, v in attributes.items()})
        self._graph.add_node(normalized, **attrs)

    def add_relationship(
        self,
        source: str,
        target: str,
        relationship: str,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        """Add a directed relationship between two entities."""
        src = source.strip().lower()
        tgt = target.strip().lower()
        # Ensure both nodes exist
        if src not in self._graph:
            self.add_entity(source, "unknown")
        if tgt not in self._graph:
            self.add_entity(target, "unknown")
        attrs = {"relationship": relationship}
        if attributes:
            attrs.update({k: str(v) for k, v in attributes.items()})
        self._graph.add_edge(src, tgt, **attrs)

    def has_entity(self, name: str) -> bool:
        return name.strip().lower() in self._graph

    def get_entity(self, name: str) -> dict[str, Any] | None:
        normalized = name.strip().lower()
        if normalized in self._graph:
            return dict(self._graph.nodes[normalized])
        return None

    def get_related(self, name: str, max_depth: int = 2) -> list[dict[str, Any]]:
        """Get entities related to the given name within max_depth hops."""
        normalized = name.strip().lower()
        if normalized not in self._graph:
            return []

        related = []
        # BFS up to max_depth
        visited = {normalized}
        frontier = [normalized]
        for depth in range(max_depth):
            next_frontier = []
            for node in frontier:
                for neighbor in list(self._graph.successors(node)) + list(
                    self._graph.predecessors(node)
                ):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.append(neighbor)
                        node_data = dict(self._graph.nodes[neighbor])
                        # Get the edge data
                        edge_data = {}
                        if self._graph.has_edge(node, neighbor):
                            edge_data = dict(self._graph.edges[node, neighbor])
                        elif self._graph.has_edge(neighbor, node):
                            edge_data = dict(self._graph.edges[neighbor, node])
                        related.append(
                            {
                                "entity": neighbor,
                                "depth": depth + 1,
                                **node_data,
                                "edge": edge_data,
                            }
                        )
            frontier = next_frontier

        return related

    def find_contradictions(self, entity: str, fact_type: str, fact_value: str) -> list[str]:
        """Check if a new fact contradicts existing knowledge about an entity."""
        normalized = entity.strip().lower()
        if normalized not in self._graph:
            return []

        contradictions = []
        node_data = self._graph.nodes[normalized]

        # Check direct attribute contradictions
        if fact_type in node_data:
            existing = node_data[fact_type]
            if existing != fact_value:
                contradictions.append(
                    f"Existing: {entity}.{fact_type} = '{existing}', "
                    f"New: '{fact_value}'"
                )

        return contradictions

    def get_entities_by_type(self, entity_type: str) -> list[str]:
        """Get all entity names of a given type."""
        return [
            data.get("display_name", node)
            for node, data in self._graph.nodes(data=True)
            if data.get("type") == entity_type
        ]

    @property
    def node_count(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self._graph.number_of_edges()

    def get_all_facts_about(self, entity: str) -> list[str]:
        """Get human-readable facts about an entity from the graph."""
        normalized = entity.strip().lower()
        if normalized not in self._graph:
            return []

        facts = []
        node_data = self._graph.nodes[normalized]
        display = node_data.get("display_name", entity)

        for key, val in node_data.items():
            if key not in ("type", "display_name"):
                facts.append(f"{display} — {key}: {val}")

        # Outgoing edges
        for _, target, data in self._graph.out_edges(normalized, data=True):
            target_display = self._graph.nodes[target].get("display_name", target)
            rel = data.get("relationship", "related_to")
            facts.append(f"{display} {rel} {target_display}")

        # Incoming edges
        for source, _, data in self._graph.in_edges(normalized, data=True):
            source_display = self._graph.nodes[source].get("display_name", source)
            rel = data.get("relationship", "related_to")
            facts.append(f"{source_display} {rel} {display}")

        return facts
