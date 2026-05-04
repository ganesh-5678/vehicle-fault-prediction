from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.vehicle_fault_predictor import FAULT_LABELS, FEATURE_COLUMNS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a vehicle fault prediction model.")
    parser.add_argument("--rows", type=int, default=2500, help="Number of synthetic sensor rows to generate.")
    parser.add_argument("--data-out", default="data/vehicle_sensor_data.csv", help="CSV output path.")
    parser.add_argument("--model-out", default="models/vehicle_fault_model.joblib", help="Model output path.")
    parser.add_argument("--metrics-out", default="models/metrics.json", help="Metrics JSON output path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible data.")
    return parser.parse_args()


def generate_synthetic_vehicle_data(rows: int = 2500, seed: int = 42) -> pd.DataFrame:
    if rows < len(FAULT_LABELS) * 20:
        raise ValueError("Use at least 100 rows so every fault class has enough examples.")

    rng = np.random.default_rng(seed)
    class_counts = _balanced_counts(rows, len(FAULT_LABELS))
    frames = []

    for label, count in zip(FAULT_LABELS, class_counts):
        frames.append(_generate_class_rows(label, count, rng))

    dataset = pd.concat(frames, ignore_index=True)
    dataset = dataset.sample(frac=1, random_state=seed).reset_index(drop=True)
    return dataset


def _balanced_counts(total: int, groups: int) -> list[int]:
    base = total // groups
    counts = [base] * groups
    for index in range(total - base * groups):
        counts[index] += 1
    return counts


def _generate_class_rows(label: str, count: int, rng: np.random.Generator) -> pd.DataFrame:
    rpm = rng.normal(2100, 750, count).clip(650, 5200)
    speed = rng.normal(62, 32, count).clip(0, 150)
    fuel_rate = (2.8 + rpm / 1250 + speed / 48 + rng.normal(0, 0.55, count)).clip(1.5, 14.5)

    values = {
        "engine_temperature_c": rng.normal(88, 6, count).clip(68, 105),
        "rpm": rpm,
        "vehicle_speed_kmph": speed,
        "battery_voltage_v": rng.normal(13.4, 0.45, count).clip(12.1, 14.8),
        "oil_pressure_psi": rng.normal(43, 9, count).clip(26, 68),
        "vibration_mm_s": rng.normal(2.1, 0.65, count).clip(0.5, 4.2),
        "fuel_rate_lph": fuel_rate,
        "intake_air_temp_c": rng.normal(32, 7, count).clip(15, 52),
        "coolant_level_pct": rng.normal(82, 10, count).clip(55, 100),
    }

    if label == "Engine overheating":
        values["engine_temperature_c"] = rng.normal(116, 7, count).clip(102, 136)
        values["coolant_level_pct"] = rng.normal(38, 15, count).clip(8, 72)
        values["intake_air_temp_c"] = rng.normal(48, 10, count).clip(26, 76)
        values["fuel_rate_lph"] = (values["fuel_rate_lph"] + rng.normal(1.2, 0.55, count)).clip(3, 16)
    elif label == "Battery issue":
        values["battery_voltage_v"] = rng.normal(10.8, 0.75, count).clip(7.8, 12.1)
        values["rpm"] = rng.normal(1650, 650, count).clip(500, 4200)
        values["vehicle_speed_kmph"] = rng.normal(45, 28, count).clip(0, 125)
    elif label == "Oil pressure issue":
        values["oil_pressure_psi"] = rng.normal(17, 5, count).clip(3, 27)
        values["engine_temperature_c"] = rng.normal(98, 8, count).clip(82, 119)
        values["vibration_mm_s"] = rng.normal(4.4, 1.0, count).clip(2.4, 8.0)
    elif label == "Sensor anomaly":
        values["engine_temperature_c"] = rng.choice([-25, 145, 160, 18], count) + rng.normal(0, 5, count)
        values["rpm"] = rng.choice([0, 6200, 7200], count) + rng.normal(0, 220, count)
        values["vehicle_speed_kmph"] = rng.choice([0, 178, 205], count) + rng.normal(0, 12, count)
        values["battery_voltage_v"] = rng.choice([6.8, 16.4, 18.2], count) + rng.normal(0, 0.35, count)
        values["oil_pressure_psi"] = rng.choice([0, 88, 105], count) + rng.normal(0, 4, count)
        values["vibration_mm_s"] = rng.choice([0.0, 9.5, 12.0], count) + rng.normal(0, 0.65, count)
        values["fuel_rate_lph"] = rng.choice([0.0, 18.5, 22.0], count) + rng.normal(0, 0.75, count)
        values["coolant_level_pct"] = rng.choice([-4, 122], count) + rng.normal(0, 3, count)

    frame = pd.DataFrame(values)
    frame["fault"] = label
    return frame.round(2)


def build_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced")),
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=220,
                        max_depth=12,
                        random_state=42,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=140,
                        learning_rate=0.08,
                        max_depth=3,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def evaluate_models(models: dict[str, Pipeline], x_train: pd.DataFrame, y_train: pd.Series) -> list[dict[str, float | str]]:
    folds = min(5, y_train.value_counts().min())
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    results = []

    for name, model in models.items():
        scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="f1_macro")
        results.append(
            {
                "model": name,
                "mean_f1_macro": float(scores.mean()),
                "std_f1_macro": float(scores.std()),
            }
        )

    return sorted(results, key=lambda item: float(item["mean_f1_macro"]), reverse=True)


def train_and_save(args: argparse.Namespace) -> dict[str, object]:
    dataset = generate_synthetic_vehicle_data(args.rows, args.seed)
    data_out = Path(args.data_out)
    data_out.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(data_out, index=False)

    x = dataset[FEATURE_COLUMNS]
    y = dataset["fault"]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=args.seed,
        stratify=y,
    )

    models = build_models()
    cv_results = evaluate_models(models, x_train, y_train)
    best_name = str(cv_results[0]["model"])
    best_model = models[best_name]
    best_model.fit(x_train, y_train)

    predictions = best_model.predict(x_test)
    metrics = {
        "best_model": best_name,
        "rows": int(len(dataset)),
        "holdout_accuracy": float(accuracy_score(y_test, predictions)),
        "holdout_f1_macro": float(f1_score(y_test, predictions, average="macro")),
        "cross_validation": cv_results,
        "classification_report": classification_report(y_test, predictions, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=FAULT_LABELS).tolist(),
        "labels": FAULT_LABELS,
        "feature_columns": FEATURE_COLUMNS,
    }

    artifact = {
        "model": best_model,
        "feature_columns": FEATURE_COLUMNS,
        "labels": FAULT_LABELS,
        "metrics": metrics,
    }

    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_out)

    metrics_out = Path(args.metrics_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


def main() -> None:
    args = parse_args()
    metrics = train_and_save(args)

    print("\nCross-validation macro F1:")
    for result in metrics["cross_validation"]:
        print(
            f"- {result['model']}: {result['mean_f1_macro']:.3f} "
            f"(+/- {result['std_f1_macro']:.3f})"
        )

    print(f"\nBest model: {metrics['best_model']}")
    print(f"Holdout accuracy: {metrics['holdout_accuracy']:.3f}")
    print(f"Holdout macro F1: {metrics['holdout_f1_macro']:.3f}")
    print("\nConfusion matrix label order:")
    print(", ".join(FAULT_LABELS))
    print(np.array(metrics["confusion_matrix"]))
    print("\nSaved vehicle dataset, model, and metrics.")


if __name__ == "__main__":
    main()
