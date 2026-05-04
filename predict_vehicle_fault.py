from __future__ import annotations

import argparse

from src.vehicle_fault_predictor import FEATURE_COLUMNS, VehicleFaultPredictor


SAMPLE_INPUTS = {
    "normal": {
        "engine_temperature_c": 88,
        "rpm": 2100,
        "vehicle_speed_kmph": 64,
        "battery_voltage_v": 13.6,
        "oil_pressure_psi": 44,
        "vibration_mm_s": 2.0,
        "fuel_rate_lph": 6.1,
        "intake_air_temp_c": 32,
        "coolant_level_pct": 82,
    },
    "overheating": {
        "engine_temperature_c": 121,
        "rpm": 3350,
        "vehicle_speed_kmph": 92,
        "battery_voltage_v": 13.1,
        "oil_pressure_psi": 39,
        "vibration_mm_s": 2.9,
        "fuel_rate_lph": 9.8,
        "intake_air_temp_c": 55,
        "coolant_level_pct": 31,
    },
    "battery": {
        "engine_temperature_c": 87,
        "rpm": 1450,
        "vehicle_speed_kmph": 42,
        "battery_voltage_v": 10.4,
        "oil_pressure_psi": 41,
        "vibration_mm_s": 2.3,
        "fuel_rate_lph": 5.0,
        "intake_air_temp_c": 28,
        "coolant_level_pct": 78,
    },
    "oil": {
        "engine_temperature_c": 103,
        "rpm": 2600,
        "vehicle_speed_kmph": 58,
        "battery_voltage_v": 13.2,
        "oil_pressure_psi": 14,
        "vibration_mm_s": 5.2,
        "fuel_rate_lph": 6.7,
        "intake_air_temp_c": 35,
        "coolant_level_pct": 74,
    },
    "anomaly": {
        "engine_temperature_c": 154,
        "rpm": 0,
        "vehicle_speed_kmph": 188,
        "battery_voltage_v": 17.3,
        "oil_pressure_psi": 94,
        "vibration_mm_s": 10.4,
        "fuel_rate_lph": 20.1,
        "intake_air_temp_c": 39,
        "coolant_level_pct": 119,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict vehicle fault status from sensor readings.")
    parser.add_argument("--model", default="models/vehicle_fault_model.joblib", help="Trained model path.")
    parser.add_argument(
        "--sample",
        choices=sorted(SAMPLE_INPUTS),
        help="Use one built-in sample instead of entering every sensor value.",
    )
    for column in FEATURE_COLUMNS:
        parser.add_argument(f"--{column.replace('_', '-')}", type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sensor_values = SAMPLE_INPUTS[args.sample].copy() if args.sample else {}

    for column in FEATURE_COLUMNS:
        value = getattr(args, column)
        if value is not None:
            sensor_values[column] = value

    missing = [column for column in FEATURE_COLUMNS if column not in sensor_values]
    if missing:
        raise SystemExit(
            "Missing sensor values: "
            + ", ".join(missing)
            + "\nTip: run `python predict_vehicle_fault.py --sample overheating` for a quick demo."
        )

    predictor = VehicleFaultPredictor(args.model)
    prediction = predictor.predict(sensor_values)

    print(f"Prediction: {prediction.fault}")
    print(f"Confidence: {prediction.confidence:.1%}")
    print(f"Recommendation: {prediction.recommendation}")
    print("\nClass probabilities:")
    for label, probability in sorted(prediction.probabilities.items(), key=lambda item: item[1], reverse=True):
        print(f"- {label}: {probability:.1%}")


if __name__ == "__main__":
    main()
