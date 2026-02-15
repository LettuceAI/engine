"""Anti-drift reaffirmation strategies.

Detects when the character's responses drift from their established voice
and provides correction signals to the prompt assembler.
"""

from __future__ import annotations

import structlog

from ..nlp.voice_analyzer import VoiceAnalyzer

log = structlog.get_logger()

# Common AI-speak phrases that indicate drift
AI_TELLS = [
    "certainly",
    "i understand",
    "great question",
    "i'd be happy to",
    "as an ai",
    "i'm an ai",
    "language model",
    "i don't have personal",
    "i can't actually",
    "i should clarify",
    "that's a really good point",
    "absolutely!",
    "no worries",
    "happy to help",
    "feel free to",
    "don't hesitate to",
    "let me know if",
]


class IdentityAnchor:
    def __init__(self, voice_analyzer: VoiceAnalyzer):
        self._voice = voice_analyzer
        self._drift_count = 0
        self._total_checked = 0

    def check_response(self, response: str) -> AnchorResult:
        """Check a response for character drift."""
        self._total_checked += 1
        issues = []

        # Check for AI-speak tells
        response_lower = response.lower()
        for tell in AI_TELLS:
            if tell in response_lower:
                issues.append(f"AI-speak detected: '{tell}'")

        # Check voice consistency via TF-IDF
        voice_score = self._voice.score(response) if self._voice.is_ready else 1.0
        if voice_score < 0.3:
            issues.append(f"Voice drift: score {voice_score:.2f} (expected > 0.3)")

        # Check for bullet points / numbered lists (AI formatting)
        lines = response.split("\n")
        for line in lines:
            stripped = line.strip()
            if stripped.startswith(("- ", "* ", "1.", "2.", "3.")):
                issues.append("AI-style formatting (bullet/numbered list)")
                break

        is_drifted = len(issues) > 0
        if is_drifted:
            self._drift_count += 1

        severity = min(1.0, len(issues) * 0.3)

        return AnchorResult(
            is_drifted=is_drifted,
            severity=severity,
            issues=issues,
            voice_score=voice_score,
            reaffirmation=self._build_reaffirmation(issues) if is_drifted else "",
        )

    def _build_reaffirmation(self, issues: list[str]) -> str:
        """Build a reaffirmation instruction to inject into the next prompt."""
        parts = [
            "IMPORTANT REMINDER: Stay in character. Do not slip into AI assistant patterns."
        ]

        for issue in issues:
            if "AI-speak" in issue:
                parts.append(
                    "Do NOT use phrases like 'certainly', 'I understand', "
                    "'great question', or any customer-service language."
                )
            elif "Voice drift" in issue:
                parts.append(
                    "Your vocabulary and speech patterns are drifting. "
                    "Return to your natural way of speaking."
                )
            elif "formatting" in issue:
                parts.append(
                    "Do NOT use bullet points, numbered lists, or structured formatting. "
                    "Speak naturally."
                )

        return " ".join(parts)

    @property
    def drift_rate(self) -> float:
        if self._total_checked == 0:
            return 0.0
        return self._drift_count / self._total_checked


class AnchorResult:
    def __init__(
        self,
        is_drifted: bool,
        severity: float,
        issues: list[str],
        voice_score: float,
        reaffirmation: str,
    ):
        self.is_drifted = is_drifted
        self.severity = severity
        self.issues = issues
        self.voice_score = voice_score
        self.reaffirmation = reaffirmation
