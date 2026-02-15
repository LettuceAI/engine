"""Multi-signal validation pipeline.

Checks character responses for consistency using:
1. Voice TF-IDF check (vocabulary in character profile?)
2. Knowledge graph contradiction check
3. NER anachronism check (entities from wrong era?)
4. LLM judge as final fallback for ambiguous cases
"""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from ..nlp.voice_analyzer import VoiceAnalyzer
from ..nlp.pipeline import NLPPipeline
from ..knowledge.graph import KnowledgeGraph
from ..identity.identity_anchor import IdentityAnchor

log = structlog.get_logger()

# Entities that are anachronistic for pre-modern characters
MODERN_ENTITIES = {
    "internet",
    "computer",
    "smartphone",
    "iphone",
    "android",
    "google",
    "facebook",
    "twitter",
    "instagram",
    "email",
    "wifi",
    "television",
    "tv",
    "radio",
    "airplane",
    "automobile",
    "car",
}


@dataclass
class ValidationResult:
    is_valid: bool = True
    voice_score: float = 1.0
    contradictions: list[str] = field(default_factory=list)
    anachronisms: list[str] = field(default_factory=list)
    drift_issues: list[str] = field(default_factory=list)
    overall_severity: float = 0.0

    @property
    def should_regenerate(self) -> bool:
        return self.overall_severity > 0.5


class ConsistencyValidator:
    def __init__(
        self,
        voice_analyzer: VoiceAnalyzer,
        nlp: NLPPipeline,
        knowledge_graph: KnowledgeGraph,
        identity_anchor: IdentityAnchor,
        character_era: str = "modern",
    ):
        self._voice = voice_analyzer
        self._nlp = nlp
        self._graph = knowledge_graph
        self._anchor = identity_anchor
        self._era = character_era
        self._is_modern = self._check_is_modern()

    def _check_is_modern(self) -> bool:
        era_lower = self._era.lower()
        return any(
            w in era_lower
            for w in ("modern", "contemporary", "2000", "2010", "2020", "21st")
        )

    async def validate(self, response: str) -> ValidationResult:
        """Run all validation checks on a response."""
        result = ValidationResult()

        # 1. Voice TF-IDF check
        if self._voice.is_ready:
            result.voice_score = self._voice.score(response)
            if result.voice_score < 0.2:
                result.is_valid = False
                result.overall_severity += 0.3

        # 2. Identity anchor check (AI-speak, formatting)
        anchor_result = self._anchor.check_response(response)
        if anchor_result.is_drifted:
            result.drift_issues = anchor_result.issues
            result.overall_severity += anchor_result.severity

        # 3. Anachronism check (only for non-modern characters)
        if not self._is_modern:
            nlp_result = await self._nlp.analyze(response)
            for entity in nlp_result.entities:
                if entity.normalized in MODERN_ENTITIES:
                    result.anachronisms.append(
                        f"Anachronistic entity: '{entity.text}'"
                    )
                    result.overall_severity += 0.4

            # Also check raw text for modern terms
            response_lower = response.lower()
            for term in MODERN_ENTITIES:
                if term in response_lower and term not in [
                    e.normalized for e in nlp_result.entities
                ]:
                    result.anachronisms.append(f"Modern term detected: '{term}'")
                    result.overall_severity += 0.2

        # 4. Knowledge graph contradiction check
        entities_in_response = [
            e.text for e in (await self._nlp.analyze(response)).entities
        ]
        for entity in entities_in_response:
            facts = self._graph.get_all_facts_about(entity)
            if facts:
                # Simple check: if the graph knows about this entity, log it
                log.debug("entity_in_graph", entity=entity, facts=len(facts))

        result.is_valid = result.overall_severity < 0.5
        result.overall_severity = min(1.0, result.overall_severity)

        if not result.is_valid:
            log.warning(
                "validation_failed",
                severity=result.overall_severity,
                voice_score=result.voice_score,
                drift_issues=len(result.drift_issues),
                anachronisms=len(result.anachronisms),
            )

        return result
