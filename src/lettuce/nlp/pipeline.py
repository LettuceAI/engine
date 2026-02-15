"""spaCy NLP pipeline — NER extraction, entity normalization, basic text analysis."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import structlog

log = structlog.get_logger()

_nlp = None
_nlp_model = None


def _get_nlp(model_name: str = "en_core_web_sm"):
    global _nlp, _nlp_model
    if _nlp is None or _nlp_model != model_name:
        import spacy

        log.info("loading_spacy_model", model=model_name)
        _nlp = spacy.load(model_name)
        _nlp_model = model_name
    return _nlp


@dataclass
class Entity:
    text: str
    label: str  # PERSON, ORG, GPE, DATE, etc.
    normalized: str = ""

    def __post_init__(self):
        if not self.normalized:
            self.normalized = self.text.strip().lower()


@dataclass
class NLPResult:
    text: str
    entities: list[Entity] = field(default_factory=list)
    noun_phrases: list[str] = field(default_factory=list)
    sentences: list[str] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)


class NLPPipeline:
    def __init__(self, model_name: str = "en_core_web_sm"):
        self.model_name = model_name

    def analyze_sync(self, text: str) -> NLPResult:
        """Run full NLP analysis on text synchronously."""
        nlp = _get_nlp(self.model_name)
        doc = nlp(text)

        entities = [
            Entity(text=ent.text, label=ent.label_)
            for ent in doc.ents
        ]

        noun_phrases = [chunk.text for chunk in doc.noun_chunks]
        sentences = [sent.text.strip() for sent in doc.sents]
        tokens = [token.text for token in doc if not token.is_space]

        return NLPResult(
            text=text,
            entities=entities,
            noun_phrases=noun_phrases,
            sentences=sentences,
            tokens=tokens,
        )

    async def analyze(self, text: str) -> NLPResult:
        """Run NLP analysis asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.analyze_sync, text)

    def extract_entities_sync(self, text: str) -> list[Entity]:
        """Extract just entities from text."""
        nlp = _get_nlp(self.model_name)
        doc = nlp(text)
        return [Entity(text=ent.text, label=ent.label_) for ent in doc.ents]

    async def extract_entities(self, text: str) -> list[Entity]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.extract_entities_sync, text)

    def extract_topics(self, text: str) -> list[str]:
        """Extract key topics (noun phrases + named entities) from text."""
        nlp = _get_nlp(self.model_name)
        doc = nlp(text)
        topics = set()
        for ent in doc.ents:
            topics.add(ent.text.lower())
        for chunk in doc.noun_chunks:
            if len(chunk.text.split()) <= 4:
                topics.add(chunk.text.lower())
        return list(topics)
