from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SentimentResult:
    label: str
    score: float

    def to_dict(self) -> dict[str, str | float]:
        return {"label": self.label, "score": round(self.score, 4)}


class SentimentService:
    POSITIVE_EN = {
        "good",
        "great",
        "excellent",
        "happy",
        "love",
        "like",
        "best",
        "awesome",
        "amazing",
        "wonderful",
    }
    NEGATIVE_EN = {
        "bad",
        "terrible",
        "awful",
        "hate",
        "sad",
        "worst",
        "poor",
        "disappointed",
        "angry",
    }
    POSITIVE_TR = {
        "iyi",
        "harika",
        "mükemmel",
        "mutlu",
        "seviyorum",
        "beğendim",
        "güzel",
        "başarılı",
        "harikulade",
    }
    NEGATIVE_TR = {
        "kötü",
        "berbat",
        "korkunç",
        "nefret",
        "üzgün",
        "kötüydü",
        "kötüydüm",
        "rezalet",
        "hayal kırıklığı",
    }

    def __init__(self) -> None:
        self._pipeline: Any | None = None
        self.model_name = os.getenv(
            "MODEL_NAME", "distilbert-base-uncased-finetuned-sst-2-english"
        )

    def _load_transformer(self) -> Any | None:
        if os.getenv("USE_TRANSFORMERS", "false").lower() not in {"1", "true", "yes"}:
            return None
        if self._pipeline is not None:
            return self._pipeline

        try:
            from transformers import pipeline

            classifier_factory: Any = pipeline
            self._pipeline = classifier_factory(
                "sentiment-analysis",
                model=self.model_name,
                tokenizer=self.model_name,
            )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            print(f"Transformer model unavailable; using fallback: {exc}")
            self._pipeline = None
        return self._pipeline

    def predict(self, text: str) -> SentimentResult:
        normalized = text.strip()
        if not normalized:
            raise ValueError("Text must not be empty")

        classifier = self._load_transformer()
        if classifier is not None:
            try:
                prediction = classifier(normalized[:512])[0]
                label = str(prediction["label"]).upper()
                if label in {"POSITIVE", "NEGATIVE"}:
                    return SentimentResult(label=label, score=float(prediction["score"]))
            except (KeyError, TypeError, ValueError, RuntimeError):
                pass

        return self._lexical_predict(normalized)

    def _lexical_predict(self, text: str) -> SentimentResult:
        import re

        words = set(re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", text.lower()))
        positive = len(words & (self.POSITIVE_EN | self.POSITIVE_TR))
        negative = len(words & (self.NEGATIVE_EN | self.NEGATIVE_TR))

        if positive == negative:
            return SentimentResult(label="NÖTR", score=0.5)
        if positive > negative:
            confidence = min(0.95, 0.55 + 0.12 * (positive - negative))
            return SentimentResult(label="POZİTİF", score=confidence)
        confidence = min(0.95, 0.55 + 0.12 * (negative - positive))
        return SentimentResult(label="NEGATİF", score=confidence)
