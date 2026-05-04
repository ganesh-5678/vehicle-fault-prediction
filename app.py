from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from predict_vehicle_fault import SAMPLE_INPUTS
from src.vehicle_fault_predictor import FEATURE_COLUMNS, VehicleFaultPredictor


MODEL_PATH = Path("models/vehicle_fault_model.joblib")
DATA_PATH = Path("data/vehicle_sensor_data.csv")

FEATURE_LABELS = {
    "engine_temperature_c": "Engine temperature (C)",
    "rpm": "RPM",
    "vehicle_speed_kmph": "Vehicle speed (km/h)",
    "battery_voltage_v": "Battery voltage (V)",
    "oil_pressure_psi": "Oil pressure (psi)",
    "vibration_mm_s": "Vibration (mm/s)",
    "fuel_rate_lph": "Fuel rate (L/h)",
    "intake_air_temp_c": "Intake air temperature (C)",
    "coolant_level_pct": "Coolant level (%)",
}

SLIDER_RANGES = {
    "engine_temperature_c": (-30.0, 170.0, 88.0, 1.0),
    "rpm": (0.0, 7500.0, 2100.0, 50.0),
    "vehicle_speed_kmph": (0.0, 220.0, 64.0, 1.0),
    "battery_voltage_v": (6.0, 19.0, 13.6, 0.1),
    "oil_pressure_psi": (0.0, 110.0, 44.0, 1.0),
    "vibration_mm_s": (0.0, 13.0, 2.0, 0.1),
    "fuel_rate_lph": (0.0, 24.0, 6.1, 0.1),
    "intake_air_temp_c": (0.0, 85.0, 32.0, 1.0),
    "coolant_level_pct": (-10.0, 130.0, 82.0, 1.0),
}


@st.cache_resource
def load_predictor() -> VehicleFaultPredictor:
    return VehicleFaultPredictor(MODEL_PATH)


@st.cache_data
def load_dataset_preview() -> pd.DataFrame:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame()


def probability_chart(probabilities: dict[str, float]) -> plt.Figure:
    labels = list(probabilities.keys())
    values = [probabilities[label] for label in labels]

    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = ["#2f80ed" if value == max(values) else "#9aa7b3" for value in values]
    ax.barh(labels, values, color=colors)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    for index, value in enumerate(values):
        ax.text(min(value + 0.02, 0.96), index, f"{value:.0%}", va="center")
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(page_title="Vehicle Fault Prediction", layout="wide")

    st.title("Vehicle Fault Prediction Using Sensor Data")
    st.caption("Machine learning dashboard for classifying vehicle health from sensor readings.")

    if not MODEL_PATH.exists():
        st.error("Model file is missing. Run `python train_vehicle_fault_model.py` before launching the app.")
        st.stop()

    predictor = load_predictor()
    dataset = load_dataset_preview()

    with st.sidebar:
        st.header("Sensor Input")
        selected_sample = st.selectbox(
            "Load sample profile",
            ["custom", *SAMPLE_INPUTS.keys()],
            index=0,
        )
        defaults = SAMPLE_INPUTS.get(selected_sample, SAMPLE_INPUTS["normal"])

        sensor_values = {}
        for column in FEATURE_COLUMNS:
            min_value, max_value, default_value, step = SLIDER_RANGES[column]
            sensor_values[column] = st.slider(
                FEATURE_LABELS[column],
                min_value=min_value,
                max_value=max_value,
                value=float(defaults.get(column, default_value)),
                step=step,
            )

    prediction = predictor.predict(sensor_values)

    result_col, chart_col = st.columns([0.9, 1.1])
    with result_col:
        st.subheader("Prediction")
        st.metric("Fault class", prediction.fault)
        st.metric("Confidence", f"{prediction.confidence:.1%}")
        st.info(prediction.recommendation)

        st.subheader("Current sensor values")
        values = pd.DataFrame(
            [{"Sensor": FEATURE_LABELS[column], "Value": sensor_values[column]} for column in FEATURE_COLUMNS]
        )
        st.dataframe(values, hide_index=True, use_container_width=True)

    with chart_col:
        st.subheader("Class probabilities")
        st.pyplot(probability_chart(prediction.probabilities), use_container_width=True)

        if predictor.metrics:
            metric_a, metric_b, metric_c = st.columns(3)
            metric_a.metric("Best model", str(predictor.metrics.get("best_model", "N/A")))
            metric_b.metric("Accuracy", f"{float(predictor.metrics.get('holdout_accuracy', 0)):.1%}")
            metric_c.metric("Macro F1", f"{float(predictor.metrics.get('holdout_f1_macro', 0)):.1%}")

    if not dataset.empty:
        st.subheader("Dataset preview")
        st.dataframe(dataset.head(12), hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
