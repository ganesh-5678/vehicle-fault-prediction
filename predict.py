from __future__ import annotations

import argparse

from src.spam_detector import SpamDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict whether a message is spam.")
    parser.add_argument("message", help="Email or SMS text to classify.")
    parser.add_argument("--model", default="models/spam_detector.joblib", help="Trained model path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = SpamDetector(args.model)
    prediction = detector.predict(args.message)

    if prediction.spam_probability is None:
        print(f"Prediction: {prediction.label}")
    else:
        print(f"Prediction: {prediction.label}")
        print(f"Spam probability: {prediction.spam_probability:.3f}")


if __name__ == "__main__":
    main()

