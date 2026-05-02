from __future__ import annotations

import argparse
import csv
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


LABEL_ALIASES = {
    "ham": "ham",
    "not spam": "ham",
    "not_spam": "ham",
    "legitimate": "ham",
    "0": "ham",
    "spam": "spam",
    "1": "spam",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train spam email classifiers.")
    parser.add_argument("--data", default="data/spam.csv", help="CSV file with label and message columns.")
    parser.add_argument("--label-column", default="label", help="Name of the label column.")
    parser.add_argument("--text-column", default="message", help="Name of the email/message text column.")
    parser.add_argument(
        "--sep",
        default=",",
        help="Column separator. Use `tab` for tab-separated files like the SMS Spam Collection.",
    )
    parser.add_argument(
        "--no-header",
        action="store_true",
        help="Use this when the dataset has no header row.",
    )
    parser.add_argument("--model-out", default="models/spam_detector.joblib", help="Path to save best model.")
    return parser.parse_args()


def normalize_separator(separator: str) -> str:
    if separator.lower() in {"tab", "\\t", "t"}:
        return "\t"
    return separator


def load_dataset(
    path: str | Path,
    label_column: str,
    text_column: str,
    separator: str,
    no_header: bool,
) -> pd.DataFrame:
    separator = normalize_separator(separator)
    if no_header:
        data = pd.read_csv(
            path,
            encoding="latin-1",
            sep=separator,
            header=None,
            names=[label_column, text_column],
            usecols=[0, 1],
            quoting=csv.QUOTE_NONE,
        )
    else:
        data = pd.read_csv(path, encoding="latin-1", sep=separator)

    if label_column not in data.columns or text_column not in data.columns:
        raise ValueError(
            f"Expected columns `{label_column}` and `{text_column}`. "
            f"Found columns: {', '.join(data.columns)}"
        )

    data = data[[label_column, text_column]].dropna()
    data.columns = ["label", "message"]
    data["label"] = data["label"].astype(str).str.strip().str.strip('"').str.lower().map(LABEL_ALIASES)
    data["message"] = data["message"].astype(str).str.strip().str.strip('"')
    data = data.dropna(subset=["label"])
    data = data[data["message"] != ""]

    if data["label"].nunique() != 2:
        raise ValueError("Dataset must contain both spam and ham labels.")

    return data


def build_models() -> dict[str, Pipeline]:
    def vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,
        )

    return {
        "Naive Bayes": Pipeline(
            [
                ("tfidf", vectorizer()),
                ("classifier", MultinomialNB()),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("tfidf", vectorizer()),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "SVM": Pipeline(
            [
                ("tfidf", vectorizer()),
                ("classifier", LinearSVC(class_weight="balanced")),
            ]
        ),
    }


def evaluate_models(models: dict[str, Pipeline], x_train: pd.Series, y_train: pd.Series) -> list[tuple[str, float, float]]:
    folds = min(5, y_train.value_counts().min())
    if folds < 2:
        raise ValueError("Each class needs at least two training examples for cross-validation.")

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    results = []

    for name, model in models.items():
        scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="accuracy")
        results.append((name, scores.mean(), scores.std()))

    return sorted(results, key=lambda item: item[1], reverse=True)


def main() -> None:
    args = parse_args()
    dataset = load_dataset(args.data, args.label_column, args.text_column, args.sep, args.no_header)

    x_train, x_test, y_train, y_test = train_test_split(
        dataset["message"],
        dataset["label"],
        test_size=0.2,
        random_state=42,
        stratify=dataset["label"],
    )

    models = build_models()
    cv_results = evaluate_models(models, x_train, y_train)

    print("\nCross-validation accuracy:")
    for name, mean, std in cv_results:
        print(f"- {name}: {mean:.3f} (+/- {std:.3f})")

    best_name = cv_results[0][0]
    best_model = models[best_name]
    best_model.fit(x_train, y_train)

    predictions = best_model.predict(x_test)
    test_accuracy = accuracy_score(y_test, predictions)

    print(f"\nBest model: {best_name}")
    print(f"Holdout accuracy: {test_accuracy:.3f}\n")
    print("Classification report:")
    print(classification_report(y_test, predictions))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))

    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_out)
    print(f"\nSaved model to {model_out}")


if __name__ == "__main__":
    main()
