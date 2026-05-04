from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import joblib
import pandas as pd


FEATURE_COLUMNS = [
    "engine_temperature_c",
    "rpm",
    "vehicle_speed_kmph",
    "battery_voltage_v",
    "oil_pressure_psi",
    "vibration_mm_s",
    "fuel_rate_lph",
    "intake_air_temp_c",
    "coolant_level_pct",
]

FAULT_LABELS = [
    "Normal",
    "Engine overheating",
    "Battery issue",
    "Oil pressure issue",
    "Sensor anomaly",
]

RECOMMENDATIONS = {
    "Normal": "Vehicle readings look healthy. Continue routine monitoring.",
    "Engine overheating": "Reduce engine load and inspect coolant level, radiator, and fan operation.",
    "Battery issue": "Inspect battery terminals, alternator charging output, and battery health.",
    "Oil pressure issue": "Stop operation if safe and inspect oil level, pump, and pressure sensor.",
    "Sensor anomaly": "Cross-check sensor wiring/calibration and compare against redundant readings.",
}


@dataclass(frozen=True)
class FaultPrediction:
    fault: str
    confidence: float
    probabilities: dict[str, float]
    recommendation: str


class VehicleFaultPredictor:
    """Small wrapper around a trained scikit-learn vehicle fault classifier."""

    def __init__(self, model_path: str | Path = "models/vehicle_fault_model.joblib") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. Run `python train_vehicle_fault_model.py` first."
            )

        artifact = joblib.load(self.model_path)
        if isinstance(artifact, dict) and "model" in artifact:
            self.model = artifact["model"]
            self.feature_columns = list(artifact.get("feature_columns", FEATURE_COLUMNS))
            self.labels = list(artifact.get("labels", FAULT_LABELS))
            self.metrics = artifact.get("metrics", {})
        else:
            self.model = artifact
            self.feature_columns = FEATURE_COLUMNS
            self.labels = FAULT_LABELS
            self.metrics = {}

    def predict(self, sensor_values: Mapping[str, float]) -> FaultPrediction:
        row = self._to_dataframe(sensor_values)
        label = str(self.model.predict(row)[0])

        probabilities = self._probabilities(row)
        confidence = probabilities.get(label, max(probabilities.values(), default=1.0))

        return FaultPrediction(
            fault=label,
            confidence=float(confidence),
            probabilities=probabilities,
            recommendation=RECOMMENDATIONS.get(label, "Inspect vehicle readings manually."),
        )

    def predict_batch(self, sensor_rows: list[Mapping[str, float]]) -> list[FaultPrediction]:
        return [self.predict(row) for row in sensor_rows]

    def _to_dataframe(self, sensor_values: Mapping[str, float]) -> pd.DataFrame:
        missing = [column for column in self.feature_columns if column not in sensor_values]
        if missing:
            raise ValueError(f"Missing sensor values: {', '.join(missing)}")

        row = {column: float(sensor_values[column]) for column in self.feature_columns}
        return pd.DataFrame([row], columns=self.feature_columns)

    def _probabilities(self, row: pd.DataFrame) -> dict[str, float]:
        if hasattr(self.model, "predict_proba"):
            raw = self.model.predict_proba(row)[0]
            classes = [str(label) for label in self.model.classes_]
            return {label: float(probability) for label, probability in zip(classes, raw)}

        label = str(self.model.predict(row)[0])
        return {known_label: float(known_label == label) for known_label in self.labels}
