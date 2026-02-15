"""TF-IDF character voice profiling + consistency scoring.

Builds a vocabulary profile from the character's memories, example quotes,
and conversation history. Scores any text for "voice match" against the profile.
"""

from __future__ import annotations

import numpy as np
import structlog
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

log = structlog.get_logger()


class VoiceAnalyzer:
    def __init__(self):
        self._vectorizer: TfidfVectorizer | None = None
        self._profile_vector = None
        self._corpus: list[str] = []
        self._fitted = False

    def build_profile(self, texts: list[str]) -> None:
        """Build the character's voice profile from example texts."""
        if not texts:
            return

        self._corpus = texts
        self._vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=1,
            stop_words="english",
        )

        tfidf_matrix = self._vectorizer.fit_transform(texts)
        # Average across all texts to get the profile vector
        self._profile_vector = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
        self._fitted = True
        log.debug("voice_profile_built", corpus_size=len(texts))

    def score(self, text: str) -> float:
        """Score how well a text matches the character's voice. 0-1."""
        if not self._fitted or self._vectorizer is None:
            return 1.0  # No profile = can't judge

        text_vector = self._vectorizer.transform([text])
        text_dense = np.asarray(text_vector.todense()).flatten()

        # Cosine similarity between text and profile
        sim = cosine_similarity(
            text_dense.reshape(1, -1),
            self._profile_vector.reshape(1, -1),
        )[0][0]

        return float(max(0.0, min(1.0, sim)))

    def get_characteristic_words(self, top_n: int = 20) -> list[str]:
        """Get the most characteristic words/phrases for this character."""
        if not self._fitted or self._vectorizer is None:
            return []

        feature_names = self._vectorizer.get_feature_names_out()
        top_indices = np.argsort(self._profile_vector)[::-1][:top_n]
        return [feature_names[i] for i in top_indices if self._profile_vector[i] > 0]

    @property
    def is_ready(self) -> bool:
        return self._fitted
