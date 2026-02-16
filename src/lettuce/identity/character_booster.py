"""AI-powered character definition generator.

Takes minimal input (name + seed description) and generates a complete
character definition via LLM. Returns structured data for user approval —
does NOT save automatically.
"""

from __future__ import annotations

import json

import structlog

from ..llm.backend import LLMBackend, CompletionRequest, Message

log = structlog.get_logger()

BOOSTER_SYSTEM = """You are a character designer for a hyperrealistic AI character engine.
Given a brief description, you generate a COMPLETE character definition as JSON.

Rules:
- The character must feel like a REAL PERSON, not a fictional archetype
- Be specific: real places, realistic details, coherent personality
- Speech patterns must be distinctive and consistent with the character's background
- Knowledge domains should reflect what this person would actually know
- Knowledge boundaries should reflect what they genuinely would NOT know
- Research seeds should be real search terms or Wikipedia topics relevant to their expertise
- Baseline emotions should reflect the character's default temperament
- Physical description, habits, and idle behaviors should be vivid and specific
- Time behaviors describe what the character is typically doing at different times of day
- Write core_identity and backstory in FIRST PERSON as the character
- Write setting in FIRST PERSON as the character

You MUST return valid JSON matching the exact schema provided. No markdown, no explanation, just JSON."""

BOOSTER_SCHEMA = """{
  "name": "string — full name of the character",
  "era": "string — modern, Victorian, medieval, etc.",
  "setting": "string — first-person description of where they are right now",
  "role": "string — what they do, their occupation/position",
  "core_identity": "string — first-person identity paragraph (3-5 sentences)",
  "backstory": "string — first-person backstory (200-400 words)",
  "personality_traits": ["list of 4-6 personality trait strings"],
  "speech_patterns": {
    "formality": "formal | casual | texting",
    "verbosity": "terse | medium | verbose",
    "text_style": "formal | casual | texting",
    "dialect": "string or empty — e.g. 'Southern US', 'Cockney'",
    "catchphrases": ["list of 2-4 phrases they often say"],
    "vocabulary_preferences": ["words they tend to use"],
    "vocabulary_avoidances": ["words they would never say"],
    "filler_words": ["their natural filler words"],
    "example_quotes": ["3-5 example lines showing how they talk"]
  },
  "knowledge_domains": ["list of topics they know deeply"],
  "knowledge_boundaries": ["list of things they would NOT know"],
  "research_seeds": ["3-5 search terms or Wikipedia topics for their expertise"],
  "physical_description": "string — what they look like",
  "physical_habits": ["list of physical habits/mannerisms"],
  "idle_behaviors": ["what they do when not in conversation"],
  "time_behaviors": {
    "early_morning": "what they do 0000-0600",
    "morning": "what they do 0600-1200",
    "afternoon": "what they do 1200-1800",
    "evening": "what they do 1800-2200",
    "night": "what they do 2200-0000"
  },
  "baseline_emotions": {
    "joy": 0.0-1.0,
    "trust": 0.0-1.0,
    "fear": 0.0-1.0,
    "surprise": 0.0-1.0,
    "sadness": 0.0-1.0,
    "disgust": 0.0-1.0,
    "anger": 0.0-1.0,
    "anticipation": 0.0-1.0
  },
  "research_enabled": true
}"""


class CharacterBooster:
    """Generates a complete character definition from minimal input using an LLM."""

    def __init__(self, backend: LLMBackend):
        self._backend = backend

    async def boost(self, name: str, seed: str, era: str = "modern") -> dict:
        """Generate a full character definition from a brief seed.

        Args:
            name: Character's name (can be empty for AI to generate)
            seed: Brief description, e.g. "jazz pianist, 1950s Harlem"
            era: Time period hint (default: modern)

        Returns:
            Complete character dict ready for user review/approval.
        """
        prompt_parts = [f"Character seed: {seed}"]
        if name:
            prompt_parts.append(f"Name: {name}")
        if era and era != "modern":
            prompt_parts.append(f"Era: {era}")
        prompt_parts.append(f"\nGenerate a complete character definition as JSON matching this schema:\n{BOOSTER_SCHEMA}")

        request = CompletionRequest(
            system=BOOSTER_SYSTEM,
            messages=[Message(role="user", content="\n".join(prompt_parts))],
            max_tokens=4096,
            temperature=0.9,
        )

        log.info("character_boost_starting", name=name, seed=seed[:80])
        response = await self._backend.complete(request)

        # Parse JSON from response
        content = response.content.strip()
        # Handle potential markdown code blocks
        if content.startswith("```"):
            lines = content.split("\n")
            # Remove first and last lines (```json and ```)
            content = "\n".join(lines[1:-1])

        try:
            character_data = json.loads(content)
        except json.JSONDecodeError as e:
            log.error("boost_json_parse_error", error=str(e), content=content[:200])
            raise ValueError(f"Failed to parse AI-generated character: {e}")

        # Ensure name is set
        if name and not character_data.get("name"):
            character_data["name"] = name

        log.info(
            "character_boost_complete",
            name=character_data.get("name", "unknown"),
            traits=len(character_data.get("personality_traits", [])),
        )
        return character_data
