from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib


@dataclass
class Prediction:
    label: str
    spam_probability: float | None


class SpamDetector:
    """Lightweight wrapper around a trained scikit-learn spam classifier."""

    def __init__(self, model_path: str | Path = "models/spam_detector.joblib") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. Run `python train.py` first."
            )
        self.pipeline = joblib.load(self.model_path)

    def predict(self, message: str) -> Prediction:
        labels = self.pipeline.predict([message])
        label = str(labels[0])

        spam_probability = None
        if hasattr(self.pipeline, "predict_proba"):
            classes = list(self.pipeline.classes_)
            if "spam" in classes:
                spam_index = classes.index("spam")
                spam_probability = float(self.pipeline.predict_proba([message])[0][spam_index])

        return Prediction(label=label, spam_probability=spam_probability)

    def predict_batch(self, messages: list[str]) -> list[Prediction]:
        return [self.predict(message) for message in messages]

