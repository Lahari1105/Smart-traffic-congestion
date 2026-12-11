"""Comprehensive tests for Smart Traffic AI pipeline, models, and predictions."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_loader import EXPECTED_COLUMNS, load_raw_dataset
from src.evaluate_model import compute_regression_metrics, select_best_model
from src.feature_engineering import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_inference_features,
    compute_analytics_dataframe,
    identify_peak_hours,
)
from src.prediction import (
    classify_traffic_intensity,
    compare_weather_scenarios,
    load_prediction_artifacts,
    predict_next_hour_traffic,
)
from src.preprocessing import (
    build_preprocessor,
    chronological_train_test_split,
    clean_and_prepare_base_data,
    split_features_and_target,
)
from src.train_model import MODELS_DIR, saved_artifacts_exist


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return load_raw_dataset(auto_download=False)


@pytest.fixture(scope="module")
def prepared_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    return clean_and_prepare_base_data(raw_df)


def test_dataset_loads_with_expected_columns(raw_df: pd.DataFrame) -> None:
    assert not raw_df.empty
    assert len(raw_df) >= 48000
    for col in EXPECTED_COLUMNS:
        assert col in raw_df.columns


def test_missing_values_and_anomalies_handled(prepared_data: tuple[pd.DataFrame, dict]) -> None:
    model_df, _ = prepared_data
    assert model_df["holiday"].isna().sum() == 0
    assert model_df["weather_main"].isna().sum() == 0
    # Sensor anomalies (0 K temp, >100 mm rain) marked NaN before train-only imputation
    assert (model_df["temp"].dropna() >= 200.0).all()
    assert (model_df["rain_1h"].dropna() <= 100.0).all()


def test_features_and_next_hour_target_alignment(raw_df: pd.DataFrame) -> None:
    model_df, _ = clean_and_prepare_base_data(raw_df)
    for col in FEATURE_COLUMNS + [TARGET_COLUMN]:
        assert col in model_df.columns

    # Verify target at row t matches actual traffic_volume at t+1 hour in deduplicated series
    dedup = (
        raw_df.assign(date_time=pd.to_datetime(raw_df["date_time"]))
        .drop_duplicates()
        .sort_values("date_time")
        .drop_duplicates(subset=["date_time"], keep="first")
        .set_index("date_time")
    )
    sample = model_df.iloc[:100]
    for _, row in sample.iterrows():
        t_plus_1 = row["date_time"] + pd.Timedelta(hours=1)
        t_minus_1 = row["date_time"] - pd.Timedelta(hours=1)
        assert row[TARGET_COLUMN] == dedup.loc[t_plus_1, "traffic_volume"]
        assert row["lag_1h"] == dedup.loc[t_minus_1, "traffic_volume"]


def test_chronological_split_and_no_future_leakage(prepared_data: tuple[pd.DataFrame, dict]) -> None:
    model_df, _ = prepared_data
    train_df, test_df = chronological_train_test_split(model_df, test_size=0.2)

    assert len(train_df) > len(test_df)
    assert train_df["date_time"].is_monotonic_increasing
    assert test_df["date_time"].is_monotonic_increasing
    assert train_df["date_time"].max() < test_df["date_time"].min()

    # Preprocessor fitted only on train_df
    X_train, _ = split_features_and_target(train_df)
    X_test, _ = split_features_and_target(test_df)
    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    assert not np.isnan(X_train_proc).any()
    assert not np.isnan(X_test_proc).any()


def test_saved_models_and_evaluation_artifacts() -> None:
    assert saved_artifacts_exist(MODELS_DIR)
    eval_artifacts = joblib.load(Path(MODELS_DIR) / "evaluation_artifacts.pkl")
    metrics = eval_artifacts["metrics"]
    assert len(metrics) == 3

    best = select_best_model(metrics)
    assert best["Model"] == eval_artifacts["best_model_name"]
    assert best["RMSE"] == min(m["RMSE"] for m in metrics)
    assert best["R2"] > 0.90


def test_metric_computation_accuracy() -> None:
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])
    m = compute_regression_metrics(y_true, y_pred, "Dummy")
    assert m["MAE"] == pytest.approx(20.0 / 3.0, rel=1e-4)
    assert m["MSE"] == pytest.approx(200.0 / 3.0, rel=1e-4)
    assert m["RMSE"] == pytest.approx(np.sqrt(200.0 / 3.0), rel=1e-4)
    assert m["R2"] > 0.95


def test_user_prediction_and_weather_scenarios() -> None:
    artifacts = load_prediction_artifacts(MODELS_DIR)
    res = predict_next_hour_traffic(
        prediction_datetime=datetime(2018, 9, 14, 16, 0),
        temp_celsius=18.0,
        rain_1h=0.0,
        snow_1h=0.0,
        clouds_all=40.0,
        weather_main="Clouds",
        lag_1h=4800.0,
        lag_2h=4400.0,
        lag_3h=4100.0,
        is_holiday=False,
        artifacts=artifacts,
    )
    assert res["predicted_volume"] > 0
    assert res["horizon"] == "T + 1 Hour"
    assert res["intensity"]["category"] in {
        "Low Traffic",
        "Moderate Traffic",
        "High Traffic",
        "Severe Traffic",
    }

    scen_df = compare_weather_scenarios(
        prediction_datetime=datetime(2018, 9, 14, 16, 0),
        lag_1h=4800.0,
        lag_2h=4400.0,
        lag_3h=4100.0,
        is_holiday=False,
        artifacts=artifacts,
    )
    assert len(scen_df) == 4
    assert (scen_df["Predicted Volume"] >= 0).all()


def test_invalid_inputs_raise_helpful_errors() -> None:
    with pytest.raises(ValueError, match="Temperature"):
        build_inference_features(
            prediction_datetime=datetime(2018, 9, 14, 16, 0),
            temp_celsius=150.0,
            rain_1h=0.0,
            snow_1h=0.0,
            clouds_all=20.0,
            weather_main="Clear",
            lag_1h=3000.0,
            lag_2h=2900.0,
            lag_3h=2800.0,
            is_holiday=False,
        )

    with pytest.raises(ValueError, match="Cloud coverage"):
        build_inference_features(
            prediction_datetime=datetime(2018, 9, 14, 16, 0),
            temp_celsius=15.0,
            rain_1h=0.0,
            snow_1h=0.0,
            clouds_all=120.0,
            weather_main="Clear",
            lag_1h=3000.0,
            lag_2h=2900.0,
            lag_3h=2800.0,
            is_holiday=False,
        )

    with pytest.raises(ValueError, match="Thresholds"):
        classify_traffic_intensity(
            2000.0, thresholds={"low_max": 3000, "moderate_max": 2000, "high_max": 4500}
        )


def test_peak_hour_detection_is_data_driven(raw_df: pd.DataFrame) -> None:
    analytics_df = compute_analytics_dataframe(raw_df)
    peak_info = identify_peak_hours(analytics_df)
    assert 5 <= peak_info["morning_peak_hour"] <= 11
    assert 13 <= peak_info["evening_peak_hour"] <= 21
    assert peak_info["lowest_volume"] < peak_info["overall_peak_volume"]


def test_streamlit_app_renders_all_pages_and_predicts() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    # Navigate across all 7 sections and verify zero exceptions
    for page_name in [
        "Traffic Prediction",
        "Weather Analysis",
        "Peak Hour Analysis",
        "Model Comparison",
        "Dataset Insights",
        "About Project",
        "Home",
    ]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"

    # Verify prediction button submission works on Traffic Prediction page
    at.sidebar.radio[0].set_value("Traffic Prediction").run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) == 0

