"""Resolves contradictions by generating constrained re-prompts."""

from __future__ import annotations

import structlog

from .validator import ValidationResult

log = structlog.get_logger()


class ContradictionResolver:
    def build_constraints(self, validation: ValidationResult) -> str:
        """Build constraint instructions from validation failures."""
        constraints = []

        if validation.drift_issues:
            constraints.append(
                "CRITICAL: Your previous response broke character. "
                "Stay in character completely. No AI-speak, no bullet points, "
                "no customer-service language."
            )

        if validation.anachronisms:
            terms = ", ".join(
                a.split("'")[1] for a in validation.anachronisms if "'" in a
            )
            constraints.append(
                f"CRITICAL: Do not reference modern concepts or technology. "
                f"Avoid: {terms}. Stay within your era's knowledge."
            )

        if validation.voice_score < 0.3:
            constraints.append(
                "Your vocabulary is drifting from your established speech patterns. "
                "Use your natural way of speaking."
            )

        if validation.contradictions:
            for c in validation.contradictions:
                constraints.append(f"Fact check: {c}")

        return "\n".join(constraints) if constraints else ""
