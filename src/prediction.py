"""Inference, traffic intensity classification, and weather-scenario simulation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from src.feature_engineering import build_inference_features
from src.train_model import MODELS_DIR

DEFAULT_INTENSITY_THRESHOLDS = {
    "low_max": 1500,
    "moderate_max": 3000,
    "high_max": 4500,
}

PROTOTYPE_THRESHOLD_DISCLAIMER = (
    "Note: These traffic intensity thresholds (0–1500 Low, 1501–3000 Moderate, "
    "3001–4500 High, >4500 Severe) are illustrative prototype ranges, not universal "
    "highway engineering standards. Thresholds should be calibrated to the specific "
    "road's lane capacity and local traffic conditions."
)


def validate_thresholds(thresholds: dict[str, int] | None) -> dict[str, int]:
    """Validate and return ordered traffic intensity thresholds."""
    if thresholds is None:
        return DEFAULT_INTENSITY_THRESHOLDS.copy()

    low_max = int(thresholds["low_max"])
    moderate_max = int(thresholds["moderate_max"])
    high_max = int(thresholds["high_max"])

    if not (0 < low_max < moderate_max < high_max):
        raise ValueError(
            "Thresholds must satisfy 0 < Low Max < Moderate Max < High Max."
        )
    return {
        "low_max": low_max,
        "moderate_max": moderate_max,
        "high_max": high_max,
    }


def classify_traffic_intensity(
    predicted_volume: float,
    thresholds: dict[str, int] | None = None,
) -> dict:
    """Convert predicted vehicle count into a traffic intensity category and guidance."""
    bounds = validate_thresholds(thresholds)
    vol = max(0.0, float(predicted_volume))

    if vol <= bounds["low_max"]:
        return {
            "category": "Low Traffic",
            "color": "#10B981",
            "badge": "FREE FLOW",
            "message": (
                "Smooth, free-flowing conditions expected next hour with minimal "
                "delays along the corridor."
            ),
        }
    if vol <= bounds["moderate_max"]:
        return {
            "category": "Moderate Traffic",
            "color": "#FACC15",
            "badge": "STEADY FLOW",
            "message": (
                "Moderate vehicle density expected. Travel times should remain "
                "predictable with minor slowdowns near merges."
            ),
        }
    if vol <= bounds["high_max"]:
        return {
            "category": "High Traffic",
            "color": "#F97316",
            "badge": "HEAVY CONGESTION",
            "message": (
                "High traffic volume anticipated. Expect slower speeds, queuing at "
                "interchanges, and possible peak-period delays."
            ),
        }
    return {
        "category": "Severe Traffic",
        "color": "#EF4444",
        "badge": "SEVERE CONGESTION",
        "message": (
            "Severe congestion levels predicted. Consider alternate routes, staggered "
            "departure times, or transit options if available."
        ),
    }


def load_prediction_artifacts(models_dir: Path | str = MODELS_DIR) -> dict:
    """Load saved best model, preprocessing pipeline, and evaluation metadata."""
    m_dir = Path(models_dir)
    best_model_path = m_dir / "best_model.pkl"
    preprocessor_path = m_dir / "preprocessing.pkl"
    eval_path = m_dir / "evaluation_artifacts.pkl"

    if not best_model_path.exists() or not preprocessor_path.exists():
        raise FileNotFoundError(
            "Saved model artifacts not found. Run 'python -m src.train_model' first."
        )

    eval_artifacts = joblib.load(eval_path) if eval_path.exists() else {}
    return {
        "best_model": joblib.load(best_model_path),
        "preprocessor": joblib.load(preprocessor_path),
        "best_model_name": eval_artifacts.get("best_model_name", "Best Saved Model"),
        "evaluation_artifacts": eval_artifacts,
    }


def predict_next_hour_traffic(
    prediction_datetime: datetime | pd.Timestamp,
    temp_celsius: float,
    rain_1h: float,
    snow_1h: float,
    clouds_all: float,
    weather_main: str,
    lag_1h: float,
    lag_2h: float,
    lag_3h: float,
    is_holiday: bool | int,
    thresholds: dict[str, int] | None = None,
    artifacts: dict | None = None,
    models_dir: Path | str = MODELS_DIR,
) -> dict:
    """Generate a one-hour-ahead prediction using the saved preprocessing & model."""
    loaded = artifacts or load_prediction_artifacts(models_dir=models_dir)

    features_df = build_inference_features(
        prediction_datetime=prediction_datetime,
        temp_celsius=temp_celsius,
        rain_1h=rain_1h,
        snow_1h=snow_1h,
        clouds_all=clouds_all,
        weather_main=weather_main,
        lag_1h=lag_1h,
        lag_2h=lag_2h,
        lag_3h=lag_3h,
        is_holiday=is_holiday,
    )

    X_processed = loaded["preprocessor"].transform(features_df)
    raw_pred = float(loaded["best_model"].predict(X_processed)[0])
    predicted_volume = max(0.0, raw_pred)

    intensity = classify_traffic_intensity(predicted_volume, thresholds=thresholds)
    ref_ts = pd.Timestamp(prediction_datetime)
    target_ts = ref_ts + pd.Timedelta(hours=1)

    return {
        "predicted_volume": round(predicted_volume, 1),
        "predicted_volume_int": int(round(predicted_volume)),
        "intensity": intensity,
        "model_used": loaded["best_model_name"],
        "reference_time": ref_ts.strftime("%Y-%m-%d %H:%M"),
        "target_time": target_ts.strftime("%Y-%m-%d %H:%M"),
        "horizon": "T + 1 Hour",
        "inputs_summary": {
            "Weather": weather_main,
            "Temperature (°C)": temp_celsius,
            "Rainfall (mm/h)": rain_1h,
            "Snowfall (mm/h)": snow_1h,
            "Cloud Coverage (%)": clouds_all,
            "Holiday": "Yes" if is_holiday else "No",
            "Lag T-1h": lag_1h,
            "Lag T-2h": lag_2h,
            "Lag T-3h": lag_3h,
        },
    }


def compare_weather_scenarios(
    prediction_datetime: datetime | pd.Timestamp,
    lag_1h: float,
    lag_2h: float,
    lag_3h: float,
    is_holiday: bool | int,
    base_temp_celsius: float = 15.0,
    custom_scenarios: list[dict] | None = None,
    thresholds: dict[str, int] | None = None,
    artifacts: dict | None = None,
    models_dir: Path | str = MODELS_DIR,
) -> pd.DataFrame:
    """Compare predicted traffic volume across different weather scenarios with fixed time & lags."""
    loaded = artifacts or load_prediction_artifacts(models_dir=models_dir)

    scenarios = custom_scenarios or [
        {
            "Scenario": "Normal Weather (Clear)",
            "weather_main": "Clear",
            "temp_celsius": base_temp_celsius,
            "rain_1h": 0.0,
            "snow_1h": 0.0,
            "clouds_all": 10.0,
        },
        {
            "Scenario": "Rainy Weather",
            "weather_main": "Rain",
            "temp_celsius": max(-5.0, base_temp_celsius - 3.0),
            "rain_1h": 5.0,
            "snow_1h": 0.0,
            "clouds_all": 80.0,
        },
        {
            "Scenario": "Heavy Rainfall",
            "weather_main": "Rain",
            "temp_celsius": max(-5.0, base_temp_celsius - 5.0),
            "rain_1h": 25.0,
            "snow_1h": 0.0,
            "clouds_all": 100.0,
        },
        {
            "Scenario": "Snowy Conditions",
            "weather_main": "Snow",
            "temp_celsius": min(0.0, base_temp_celsius - 16.0),
            "rain_1h": 0.0,
            "snow_1h": 4.0,
            "clouds_all": 90.0,
        },
    ]

    rows = []
    for item in scenarios:
        res = predict_next_hour_traffic(
            prediction_datetime=prediction_datetime,
            temp_celsius=item["temp_celsius"],
            rain_1h=item["rain_1h"],
            snow_1h=item["snow_1h"],
            clouds_all=item["clouds_all"],
            weather_main=item["weather_main"],
            lag_1h=lag_1h,
            lag_2h=lag_2h,
            lag_3h=lag_3h,
            is_holiday=is_holiday,
            thresholds=thresholds,
            artifacts=loaded,
        )
        rows.append(
            {
                "Scenario": item["Scenario"],
                "Weather": item["weather_main"],
                "Temp (°C)": item["temp_celsius"],
                "Rain (mm/h)": item["rain_1h"],
                "Snow (mm/h)": item["snow_1h"],
                "Clouds (%)": item["clouds_all"],
                "Predicted Volume": res["predicted_volume"],
                "Traffic Intensity": res["intensity"]["category"],
                "Color": res["intensity"]["color"],
            }
        )

    return pd.DataFrame(rows)
