from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

from src.spam_detector import SpamDetector


def test_spam_detector_predicts_label(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression()),
        ]
    )
    pipeline.fit(
        [
            "hello friend meeting today",
            "free prize claim cash now",
            "project meeting schedule",
            "win money limited offer",
        ],
        ["ham", "spam", "ham", "spam"],
    )
    joblib.dump(pipeline, model_path)

    detector = SpamDetector(model_path)
    prediction = detector.predict("free cash prize")

    assert prediction.label in {"ham", "spam"}
    assert prediction.spam_probability is not None
