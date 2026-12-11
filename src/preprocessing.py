"""Data cleaning, chronological splitting, and leak-free preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)

# Physical plausibility bounds for sensor anomaly detection in UCI weather readings
MIN_VALID_TEMP_KELVIN = 200.0  # -73.15 C; filters out 0.0 K sensor dropout records
MAX_VALID_RAIN_1H_MM = 100.0   # Filters single 9831.3 mm/h sensor spike in UCI dataset


def inspect_data_quality(df: pd.DataFrame) -> dict:
    """Compute raw dataset quality statistics before cleaning."""
    dt_series = pd.to_datetime(df["date_time"], errors="coerce")
    return {
        "total_rows": int(len(df)),
        "total_columns": int(df.shape[1]),
        "missing_values": df.isna().sum().to_dict(),
        "exact_duplicates": int(df.duplicated().sum()),
        "duplicate_timestamps": int(dt_series.duplicated().sum()),
        "invalid_timestamps": int(dt_series.isna().sum()),
        "zero_kelvin_temp_anomalies": int((df["temp"] < MIN_VALID_TEMP_KELVIN).sum()),
        "extreme_rain_anomalies": int((df["rain_1h"] > MAX_VALID_RAIN_1H_MM).sum()),
    }


def clean_and_prepare_base_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw data, sort chronologically, build lag features, and create T+1 target.

    Key leakage-prevention guarantees:
    1. Duplicate hourly timestamps (caused by multi-condition weather rows in UCI data)
       are deduplicated before lag/lead shifting so T+1 never points to the same hour.
    2. Only rows with verified 1-hour consecutive timestamps from T-3 through T+1 are
       retained, preventing gap misalignment across missing hours.
    3. Sensor anomalies (0 K temperatures, >100 mm/h rain spike) are marked NaN so they
       are imputed strictly using training-set medians later in the Pipeline.
    """
    working = df.copy()
    stats = inspect_data_quality(working)

    working["date_time"] = pd.to_datetime(working["date_time"], errors="coerce")
    working = working.dropna(subset=["date_time", "traffic_volume"]).copy()

    # In the UCI CSV, 'None' denotes a non-holiday and Pandas parses it as NaN by default.
    working["holiday"] = working["holiday"].fillna("None").astype(str)
    working["weather_main"] = working["weather_main"].fillna("Unknown").astype(str)

    # Drop exact duplicate rows, sort chronologically, then ensure one row per hour.
    working = working.drop_duplicates().sort_values("date_time").reset_index(drop=True)
    working = working.drop_duplicates(subset=["date_time"], keep="first").reset_index(drop=True)
    stats["unique_hourly_rows"] = int(len(working))

    # Flag physically impossible sensor values as NaN for train-only median imputation.
    working.loc[working["temp"] < MIN_VALID_TEMP_KELVIN, "temp"] = np.nan
    working.loc[working["rain_1h"] > MAX_VALID_RAIN_1H_MM, "rain_1h"] = np.nan
    working.loc[working["rain_1h"] < 0, "rain_1h"] = np.nan
    working.loc[working["snow_1h"] < 0, "snow_1h"] = np.nan
    working["clouds_all"] = working["clouds_all"].clip(lower=0, upper=100)

    # Extract calendar & holiday features for time T.
    working["hour"] = working["date_time"].dt.hour
    working["day"] = working["date_time"].dt.day
    working["day_of_week"] = working["date_time"].dt.dayofweek
    working["month"] = working["date_time"].dt.month
    working["is_weekend"] = (working["day_of_week"] >= 5).astype(int)
    working["is_holiday"] = (working["holiday"].str.strip().str.lower() != "none").astype(int)

    # Create strictly historical lag features (T-1, T-2, T-3) and 1-hour-ahead target (T+1).
    working["lag_1h"] = working["traffic_volume"].shift(1)
    working["lag_2h"] = working["traffic_volume"].shift(2)
    working["lag_3h"] = working["traffic_volume"].shift(3)
    working[TARGET_COLUMN] = working["traffic_volume"].shift(-1)

    # Verify exact 1-hour spacing across T-3, T-2, T-1, T, and T+1.
    one_hour = pd.Timedelta(hours=1)
    consecutive_mask = (
        (working["date_time"].shift(-1) - working["date_time"] == one_hour)
        & (working["date_time"] - working["date_time"].shift(1) == one_hour)
        & (working["date_time"].shift(1) - working["date_time"].shift(2) == one_hour)
        & (working["date_time"].shift(2) - working["date_time"].shift(3) == one_hour)
    )

    model_df = working.loc[consecutive_mask].dropna(
        subset=["lag_1h", "lag_2h", "lag_3h", TARGET_COLUMN]
    ).reset_index(drop=True)

    stats["modeling_rows_after_gap_check"] = int(len(model_df))
    stats["date_start"] = str(model_df["date_time"].min())
    stats["date_end"] = str(model_df["date_time"].max())
    return model_df, stats


def chronological_train_test_split(
    df: pd.DataFrame, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a chronologically ordered DataFrame without shuffling."""
    if not 0.05 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.05 and 0.5.")
    if not df["date_time"].is_monotonic_increasing:
        df = df.sort_values("date_time").reset_index(drop=True)

    split_idx = int(len(df) * (1.0 - test_size))
    if split_idx <= 0 or split_idx >= len(df):
        raise ValueError("Dataset too small for the requested chronological split.")

    train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)

    if train_df["date_time"].max() >= test_df["date_time"].min():
        raise AssertionError("Chronological split invariant violated: train overlaps test.")

    return train_df, test_df


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Create the Scikit-learn preprocessing ColumnTransformer.

    Fits median imputation + scaling for numeric features and mode imputation +
    one-hot encoding for categorical weather features.
    """
    num_cols = numeric_features or NUMERIC_FEATURES
    cat_cols = categorical_features or CATEGORICAL_FEATURES

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract the exact modeling feature matrix and target series."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y
