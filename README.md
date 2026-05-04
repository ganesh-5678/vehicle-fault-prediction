---
title: Vehicle Fault Prediction
sdk: docker
app_port: 7860
app_file: app.py
pinned: false
---

# Vehicle Fault Prediction Using Sensor Data

This project predicts vehicle health conditions from sensor readings using a supervised machine learning classifier. It includes synthetic dataset generation, model training, evaluation, a reusable prediction wrapper, a command-line demo, and an interactive Streamlit dashboard ready for Hugging Face Spaces deployment.

## Problem Statement

Modern software-defined vehicles generate continuous sensor data from the engine, battery, drivetrain, and supporting systems. This project uses those readings to classify whether a vehicle is operating normally or showing signs of a fault.

## Fault Classes

- Normal
- Engine overheating
- Battery issue
- Oil pressure issue
- Sensor anomaly

## Sensor Features

| Feature | Meaning |
| --- | --- |
| `engine_temperature_c` | Engine temperature in Celsius |
| `rpm` | Engine revolutions per minute |
| `vehicle_speed_kmph` | Vehicle speed in kilometers per hour |
| `battery_voltage_v` | Battery or charging system voltage |
| `oil_pressure_psi` | Engine oil pressure |
| `vibration_mm_s` | Vibration severity |
| `fuel_rate_lph` | Fuel consumption rate |
| `intake_air_temp_c` | Intake air temperature |
| `coolant_level_pct` | Coolant level percentage |

## Software Requirements

- Python 3.10 or newer
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Pytest

Install them with:

```powershell
pip install -r requirements.txt
```

## Project Structure

```text
.
|-- app.py
|-- predict_vehicle_fault.py
|-- train_vehicle_fault_model.py
|-- requirements.txt
|-- README.md
|-- data/
|   |-- vehicle_sensor_data.csv
|-- models/
|   |-- vehicle_fault_model.joblib
|   |-- metrics.json
|-- src/
|   |-- __init__.py
|   |-- vehicle_fault_predictor.py
|-- tests/
|   |-- test_vehicle_fault_predictor.py
```

## How It Works

1. `train_vehicle_fault_model.py` generates a realistic synthetic vehicle sensor dataset.
2. It trains and compares Logistic Regression, Random Forest, and Gradient Boosting classifiers.
3. The best model is selected using cross-validation macro F1 score.
4. The trained model, feature list, labels, and evaluation metrics are saved in `models/vehicle_fault_model.joblib`.
5. `app.py` loads the trained model and provides a Streamlit interface for real-time fault prediction.

## Train the Model

```powershell
python train_vehicle_fault_model.py
```

Optional:

```powershell
python train_vehicle_fault_model.py --rows 5000 --seed 7
```

The script creates:

- `data/vehicle_sensor_data.csv`
- `models/vehicle_fault_model.joblib`
- `models/metrics.json`

## Command-Line Prediction Demo

Use a built-in sample:

```powershell
python predict_vehicle_fault.py --sample overheating
```

Or pass every sensor value:

```powershell
python predict_vehicle_fault.py `
  --engine-temperature-c 118 `
  --rpm 3400 `
  --vehicle-speed-kmph 90 `
  --battery-voltage-v 13.2 `
  --oil-pressure-psi 39 `
  --vibration-mm-s 3.0 `
  --fuel-rate-lph 9.6 `
  --intake-air-temp-c 54 `
  --coolant-level-pct 30
```

## Run the Dashboard Locally

```powershell
streamlit run app.py
```

The dashboard lets users:

- choose sample vehicle conditions
- adjust sensor values with sliders
- view the predicted fault class
- inspect confidence and class probabilities
- see the generated dataset preview

## Hugging Face Spaces Deployment

This repository is prepared for Hugging Face Spaces using a Docker Space that runs Streamlit. The important files are:

- `README.md` with Spaces metadata at the top
- `Dockerfile`
- `app.py`
- `requirements.txt`
- `models/vehicle_fault_model.joblib`
- `data/vehicle_sensor_data.csv`
- `src/vehicle_fault_predictor.py`

Deployment with the Hugging Face CLI:

```powershell
hf auth login
hf repos create your-username/vehicle-fault-prediction --type space --space-sdk docker
hf upload your-username/vehicle-fault-prediction . --type space
```

After upload, the app will be available at:

```text
https://huggingface.co/spaces/your-username/vehicle-fault-prediction
```

## Model Output

The app returns:

- predicted fault class
- confidence score
- probability for each class
- recommended next action

## Resume Line

Built and deployed a vehicle fault prediction system using machine learning to classify sensor-based vehicle health conditions, with an interactive Streamlit dashboard for real-time inference.
