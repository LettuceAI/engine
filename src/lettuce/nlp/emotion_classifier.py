"""DistilRoBERTa emotion detection.

Uses j-hartmann/emotion-english-distilroberta-base to classify emotions
in text, mapping output to Plutchik dimensions.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import structlog

from ..emotion.state import EmotionalState

log = structlog.get_logger()

# Mapping from classifier labels to Plutchik dimensions
# The j-hartmann model outputs: anger, disgust, fear, joy, neutral, sadness, surprise
_LABEL_TO_PLUTCHIK = {
    "anger": {"anger": 0.8, "disgust": 0.2},
    "disgust": {"disgust": 0.8, "anger": 0.2},
    "fear": {"fear": 0.8, "surprise": 0.2},
    "joy": {"joy": 0.8, "trust": 0.2},
    "neutral": {},  # No strong emotion
    "sadness": {"sadness": 0.8, "fear": 0.1},
    "surprise": {"surprise": 0.7, "anticipation": 0.2, "fear": 0.1},
}

_pipeline = None


def _get_pipeline(model_name: str):
    global _pipeline
    if _pipeline is None:
        from transformers import pipeline

        log.info("loading_emotion_classifier", model=model_name)
        _pipeline = pipeline(
            "text-classification",
            model=model_name,
            top_k=None,
            device=-1,  # CPU
        )
    return _pipeline


@dataclass
class EmotionClassification:
    label: str
    score: float
    plutchik_state: EmotionalState


class EmotionClassifier:
    def __init__(
        self, model_name: str = "j-hartmann/emotion-english-distilroberta-base"
    ):
        self.model_name = model_name

    def classify_sync(self, text: str) -> EmotionClassification:
        """Classify emotion in text synchronously."""
        pipe = _get_pipeline(self.model_name)
        results = pipe(text[:512])  # Truncate to model max

        if not results or not results[0]:
            return EmotionClassification(
                label="neutral",
                score=1.0,
                plutchik_state=EmotionalState(),
            )

        # results[0] is a list of {label, score} dicts, sorted by score desc
        top = results[0][0]
        label = top["label"]
        score = top["score"]

        # Map to Plutchik
        plutchik_map = _LABEL_TO_PLUTCHIK.get(label, {})
        state_dict = {}
        for dim, weight in plutchik_map.items():
            state_dict[dim] = weight * score

        return EmotionClassification(
            label=label,
            score=score,
            plutchik_state=EmotionalState.from_dict(state_dict),
        )

    async def classify(self, text: str) -> EmotionClassification:
        """Classify emotion asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.classify_sync, text)

    async def classify_batch(self, texts: list[str]) -> list[EmotionClassification]:
        """Classify emotions in multiple texts."""
        results = []
        for text in texts:
            result = await self.classify(text)
            results.append(result)
        return results
