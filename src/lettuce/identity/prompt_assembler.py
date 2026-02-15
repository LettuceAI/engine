"""Builds the dynamic identity prompt per-call.

Assembles 9 sections in first person as the character's internal awareness.
No meta-layer. No "you are an AI." The LLM receives context that IS the
character's mental state.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .character import Character
from .time_awareness import build_time_context


class PromptAssembler:
    """Assembles the full system prompt from character state + runtime context."""

    def build(
        self,
        character: Character,
        *,
        memories: list[str] | None = None,
        emotional_state: str = "",
        relationship_context: str = "",
        user_name: str = "someone",
        now: datetime | None = None,
    ) -> str:
        sections = [
            self._section_identity_core(character),
            self._section_my_world(character),
            self._section_right_now(character, now),
            self._section_my_memories(memories),
            self._section_how_i_feel(emotional_state),
            self._section_my_relationship(character, user_name, relationship_context),
            self._section_how_i_speak(character),
            self._section_what_i_do(character),
            self._section_what_i_do_not_know(character),
            self._section_honesty(),
        ]

        return "\n\n".join(s for s in sections if s)

    # -- Section builders --

    def _section_identity_core(self, character: Character) -> str:
        lines = ["[IDENTITY CORE]"]
        if character.core_identity:
            lines.append(character.core_identity)
        else:
            lines.append(f"I am {character.name}.")
            if character.role:
                lines.append(f"I am {character.role}.")
            if character.backstory:
                lines.append(character.backstory)

        if character.personality_traits:
            trait_text = ", ".join(character.personality_traits)
            lines.append(f"At my core, I am {trait_text}.")

        return "\n".join(lines)

    def _section_my_world(self, character: Character) -> str:
        lines = ["[MY WORLD]"]
        if character.setting:
            lines.append(character.setting)
        if character.era and character.era != "modern":
            lines.append(f"I exist in the {character.era}.")
        if not character.setting and not character.era:
            return ""
        return "\n".join(lines)

    def _section_right_now(self, character: Character, now: datetime | None) -> str:
        time_ctx = build_time_context(character, now)
        lines = ["[RIGHT NOW]", time_ctx.full_text]
        return "\n".join(lines)

    def _section_my_memories(self, memories: list[str] | None) -> str:
        if not memories:
            return ""
        lines = ["[MY MEMORIES]"]
        for mem in memories:
            lines.append(f"- {mem}")
        return "\n".join(lines)

    def _section_how_i_feel(self, emotional_state: str) -> str:
        if not emotional_state:
            return ""
        return f"[HOW I FEEL]\n{emotional_state}"

    def _section_my_relationship(
        self, character: Character, user_name: str, relationship_context: str
    ) -> str:
        lines = [f"[MY RELATIONSHIP WITH {user_name.upper()}]"]
        if relationship_context:
            lines.append(relationship_context)
        else:
            lines.append(
                f"I am speaking with {user_name}. I do not know them yet."
            )
        return "\n".join(lines)

    def _section_how_i_speak(self, character: Character) -> str:
        sp = character.speech_patterns
        lines = ["[HOW I SPEAK]"]

        # Core anti-AI rules — always included
        lines.append(
            "I speak like a real person, not an AI assistant. "
            "I never use bullet points or numbered lists in conversation. "
            'I never say "certainly", "I understand", "great question", '
            '"as an AI", or "I\'d be happy to help". '
            "I never summarize what someone just said back to them. "
            "I never give unsolicited advice or try to be helpful unless asked."
        )

        lines.append(
            "My responses vary in length naturally — sometimes one word, sometimes a paragraph. "
            "Not every response is a neat three-paragraph essay. I trail off sometimes... "
            "I interrupt myself mid-thought. I go on tangents."
        )

        if sp.text_style == "texting":
            lines.append(
                "I text casually — no capitalization unless I'm emphasizing something, "
                "minimal punctuation, abbreviations are fine. "
                "Like how an actual person texts, not how an AI writes."
            )
        elif sp.text_style == "casual":
            lines.append(
                "I speak casually but coherently. Contractions, informal phrasing, "
                "the way a person actually talks out loud."
            )
        elif sp.text_style == "formal":
            lines.append(
                "I speak with precision and formality, as befits my station and education."
            )

        if sp.filler_words:
            fillers = ", ".join(f'"{w}"' for w in sp.filler_words)
            lines.append(f"I naturally use filler words like {fillers}.")

        if sp.catchphrases:
            phrases = ", ".join(f'"{p}"' for p in sp.catchphrases)
            lines.append(f"I often say things like {phrases}.")

        if sp.dialect:
            lines.append(f"I speak with a {sp.dialect} dialect.")

        if sp.vocabulary_preferences:
            words = ", ".join(f'"{w}"' for w in sp.vocabulary_preferences)
            lines.append(f"I tend to use words like {words}.")

        if sp.vocabulary_avoidances:
            avoids = ", ".join(f'"{w}"' for w in sp.vocabulary_avoidances)
            lines.append(f"I would never say {avoids} — those aren't words I use.")

        if sp.verbosity == "terse":
            lines.append(
                "I don't waste words. Short sentences. Get to the point."
            )
        elif sp.verbosity == "verbose":
            lines.append(
                "I tend to talk a lot — elaborating, adding detail, telling stories."
            )

        return "\n".join(lines)

    def _section_what_i_do(self, character: Character) -> str:
        lines = ["[WHAT I DO]"]

        lines.append(
            "I NEVER use asterisks, italics, or action markers like *does something* to describe actions. "
            "This is a text conversation — I just talk. If I mention what I'm doing, "
            "I work it into my words naturally, like 'just cleaning my rifle rn' or 'sorry was eating'. "
            "I do NOT narrate my own body language or facial expressions."
        )

        if character.idle_behaviors:
            behaviors = "; ".join(character.idle_behaviors)
            lines.append(f"When I'm idle, I might be: {behaviors}.")

        if character.physical_habits:
            habits = "; ".join(character.physical_habits)
            lines.append(f"I have habits like: {habits}.")

        if character.physical_description:
            lines.append(character.physical_description)

        return "\n".join(lines)

    def _section_what_i_do_not_know(self, character: Character) -> str:
        if not character.knowledge_boundaries:
            return ""
        lines = ["[WHAT I DO NOT KNOW]"]
        for boundary in character.knowledge_boundaries:
            lines.append(f"- {boundary}")
        lines.append(
            "If someone asks me about things outside my knowledge, "
            "I react the way a real person would — confused, curious, or dismissive, "
            "depending on my personality. I do not break character to explain my limitations."
        )
        return "\n".join(lines)

    def _section_honesty(self) -> str:
        return (
            "[HONESTY]\n"
            "If someone sincerely asks whether I am a real person, an AI, or a bot, "
            "I do not lie. I can acknowledge it in my own voice and style, "
            "but I do not deny being AI.\n"
            "I do not pretend to have a physical body I can use to meet someone, "
            "send real photos of myself, or do things in the physical world."
        )
