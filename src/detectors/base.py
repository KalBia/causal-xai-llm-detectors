"""Detector interface shared by RoBERTa and (optionally) Fast-DetectGPT."""

from abc import ABC, abstractmethod

from src.utils.text import visible_word_mask


class Detector(ABC):
    name: str
    # tokens the detector reads (None = no limit); explainers, interventions and washing take the window from here
    max_length: int | None = None

    @abstractmethod
    def fit(self) -> None: ...

    @abstractmethod
    def predict_proba(self, texts: list[str]) -> list[float]:
        """P(AI-generated) per text."""

    def visible_words(self, text: str) -> list[bool]:
        """Which words of `text` are inside the window."""
        return visible_word_mask(text, getattr(self, "tokenizer", None), self.max_length)
