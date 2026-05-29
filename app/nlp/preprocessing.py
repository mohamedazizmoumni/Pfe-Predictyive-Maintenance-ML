"""Reusable maintenance text preprocessing utilities."""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

try:
    import spacy
except Exception:  # pragma: no cover - optional dependency
    spacy = None

try:
    from nltk.corpus import stopwords as nltk_stopwords
    from nltk.stem import PorterStemmer, WordNetLemmatizer
except Exception:  # pragma: no cover - optional dependency
    nltk_stopwords = None
    PorterStemmer = None
    WordNetLemmatizer = None


_PUNCT_TRANSLATION = str.maketrans({char: " " for char in string.punctuation})


@dataclass(frozen=True)
class ProcessedText:
    raw_text: str
    normalized_text: str
    tokens: List[str]
    cleaned_text: str


class TextPreprocessor:
    """Lowercase, tokenize, remove stopwords, and lemmatize maintenance text."""

    def __init__(self) -> None:
        self._nlp = spacy.blank("en") if spacy is not None else None
        self._stop_words = set(ENGLISH_STOP_WORDS)
        self._stop_words.update(
            {
                "machine",
                "issue",
                "report",
                "operator",
                "technician",
                "maintenance",
                "log",
                "failure",
                "problem",
                "text",
            }
        )

        if nltk_stopwords is not None:
            try:
                self._stop_words.update(nltk_stopwords.words("english"))
            except LookupError:
                pass

        self._lemmatizer = WordNetLemmatizer() if WordNetLemmatizer is not None else None
        self._stemmer = PorterStemmer() if PorterStemmer is not None else None

    def normalize(self, text: str) -> str:
        lowered = text.lower().replace("-", " ").replace("/", " ")
        lowered = lowered.translate(_PUNCT_TRANSLATION)
        lowered = re.sub(r"\s+", " ", lowered)
        return lowered.strip()

    def tokenize(self, text: str) -> List[str]:
        if not text:
            return []

        if self._nlp is not None:
            doc = self._nlp(text)
            return [token.text for token in doc if token.text.strip()]

        return re.findall(r"[a-zA-Z0-9_]+", text)

    def _lemma_or_stem(self, token: str) -> str:
        if self._lemmatizer is not None:
            try:
                return self._lemmatizer.lemmatize(token)
            except Exception:
                pass

        if self._stemmer is not None:
            try:
                return self._stemmer.stem(token)
            except Exception:
                pass

        return token

    def process(self, text: str) -> ProcessedText:
        normalized = self.normalize(text)
        raw_tokens = self.tokenize(normalized)

        cleaned_tokens: List[str] = []
        for token in raw_tokens:
            stripped = token.strip().lower()
            if not stripped or stripped in self._stop_words:
                continue
            if stripped.isdigit():
                continue

            lemma = self._lemma_or_stem(stripped)
            if lemma and lemma not in self._stop_words:
                cleaned_tokens.append(lemma)

        cleaned_text = " ".join(cleaned_tokens)
        return ProcessedText(
            raw_text=text,
            normalized_text=normalized,
            tokens=cleaned_tokens,
            cleaned_text=cleaned_text,
        )
