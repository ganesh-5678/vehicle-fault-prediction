from pathlib import Path

from src.vehicle_fault_predictor import VehicleFaultPredictor


def test_project_model_predicts_overheating_sample() -> None:
    model_path = Path("models/vehicle_fault_model.joblib")
    assert model_path.exists()

    predictor = VehicleFaultPredictor(model_path)
    prediction = predictor.predict(
        {
            "engine_temperature_c": 120,
            "rpm": 3300,
            "vehicle_speed_kmph": 90,
            "battery_voltage_v": 13.1,
            "oil_pressure_psi": 37,
            "vibration_mm_s": 3.1,
            "fuel_rate_lph": 9.9,
            "intake_air_temp_c": 55,
            "coolant_level_pct": 28,
        }
    )

    assert prediction.fault == "Engine overheating"
    assert 0 <= prediction.confidence <= 1
    assert prediction.probabilities
    assert prediction.recommendation
