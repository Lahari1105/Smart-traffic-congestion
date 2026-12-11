"""Feature definitions, inference feature builder, and analytics transformations."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "lag_1h",
    "lag_2h",
    "lag_3h",
]

CATEGORICAL_FEATURES = ["weather_main"]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "target_traffic_next_hour"

WEATHER_CATEGORIES = [
    "Clear",
    "Clouds",
    "Drizzle",
    "Fog",
    "Haze",
    "Mist",
    "Rain",
    "Smoke",
    "Snow",
    "Squall",
    "Thunderstorm",
]

DAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

MONTH_NAMES = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]

FEATURE_DISPLAY_NAMES = {
    "hour": "Hour of Day",
    "day_of_week": "Day of Week",
    "month": "Month",
    "is_weekend": "Weekend Indicator",
    "is_holiday": "Holiday Indicator",
    "temp": "Temperature (K)",
    "rain_1h": "Rainfall (mm/h)",
    "snow_1h": "Snowfall (mm/h)",
    "clouds_all": "Cloud Coverage (%)",
    "lag_1h": "Previous 1h Traffic (T-1)",
    "lag_2h": "Previous 2h Traffic (T-2)",
    "lag_3h": "Previous 3h Traffic (T-3)",
    "weather_main": "Weather Condition",
}


def validate_prediction_inputs(
    temp_celsius: float,
    rain_1h: float,
    snow_1h: float,
    clouds_all: float,
    weather_main: str,
    lag_1h: float,
    lag_2h: float,
    lag_3h: float,
) -> None:
    """Validate user-supplied prediction inputs and raise descriptive errors."""
    if not (-50.0 <= temp_celsius <= 60.0):
        raise ValueError("Temperature must be between -50.0 °C and 60.0 °C.")
    if not (0.0 <= rain_1h <= 200.0):
        raise ValueError("Rainfall (rain_1h) must be between 0.0 and 200.0 mm/h.")
    if not (0.0 <= snow_1h <= 100.0):
        raise ValueError("Snowfall (snow_1h) must be between 0.0 and 100.0 mm/h.")
    if not (0.0 <= clouds_all <= 100.0):
        raise ValueError("Cloud coverage must be between 0% and 100%.")
    if not weather_main or not isinstance(weather_main, str):
        raise ValueError("Weather condition must be a non-empty category string.")
    for name, val in [
        ("Previous 1-hour traffic", lag_1h),
        ("Previous 2-hour traffic", lag_2h),
        ("Previous 3-hour traffic", lag_3h),
    ]:
        if val < 0 or val > 15000:
            raise ValueError(f"{name} must be between 0 and 15,000 vehicles/hour.")


def build_inference_features(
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
) -> pd.DataFrame:
    """Convert raw user inputs at reference time T into a 1-row feature DataFrame."""
    validate_prediction_inputs(
        temp_celsius=temp_celsius,
        rain_1h=rain_1h,
        snow_1h=snow_1h,
        clouds_all=clouds_all,
        weather_main=weather_main,
        lag_1h=lag_1h,
        lag_2h=lag_2h,
        lag_3h=lag_3h,
    )

    ts = pd.Timestamp(prediction_datetime)
    if pd.isna(ts):
        raise ValueError("Invalid prediction date/time provided.")

    day_of_week = int(ts.dayofweek)
    row = {
        "hour": int(ts.hour),
        "day_of_week": day_of_week,
        "month": int(ts.month),
        "is_weekend": int(day_of_week >= 5),
        "is_holiday": int(bool(is_holiday)),
        "temp": float(temp_celsius) + 273.15,
        "rain_1h": float(rain_1h),
        "snow_1h": float(snow_1h),
        "clouds_all": float(clouds_all),
        "lag_1h": float(lag_1h),
        "lag_2h": float(lag_2h),
        "lag_3h": float(lag_3h),
        "weather_main": str(weather_main),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def compute_analytics_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Prepare deduplicated hourly dataset with human-readable columns for EDA charts."""
    df = df_raw.copy()
    df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")
    df = df.dropna(subset=["date_time", "traffic_volume"]).copy()
    df["holiday"] = df["holiday"].fillna("None").astype(str)
    df = df.drop_duplicates().sort_values("date_time")
    df = df.drop_duplicates(subset=["date_time"], keep="first").reset_index(drop=True)

    # Clean obvious sensor glitches for accurate summary statistics and charts
    df["temp_clean"] = df["temp"].where(df["temp"] >= 200.0, np.nan)
    df["temp_celsius"] = df["temp_clean"] - 273.15
    df["rain_1h_clean"] = df["rain_1h"].where(df["rain_1h"] <= 100.0, np.nan)

    df["hour"] = df["date_time"].dt.hour
    df["day"] = df["date_time"].dt.day
    df["day_of_week"] = df["date_time"].dt.dayofweek
    df["day_name"] = df["day_of_week"].map(lambda idx: DAY_NAMES[idx])
    df["month"] = df["date_time"].dt.month
    df["month_name"] = df["month"].map(lambda m: MONTH_NAMES[m - 1])
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["day_type"] = np.where(df["is_weekend"] == 1, "Weekend", "Weekday")
    df["is_holiday"] = (df["holiday"].str.strip().str.lower() != "none").astype(int)
    return df


def identify_peak_hours(analytics_df: pd.DataFrame) -> dict:
    """Automatically detect morning peak, evening peak, highest, and lowest hours."""
    hourly_avg = analytics_df.groupby("hour")["traffic_volume"].mean()

    morning_slice = hourly_avg.loc[5:11]
    evening_slice = hourly_avg.loc[13:21]

    morning_peak_hour = int(morning_slice.idxmax())
    evening_peak_hour = int(evening_slice.idxmax())
    overall_peak_hour = int(hourly_avg.idxmax())
    lowest_hour = int(hourly_avg.idxmin())

    # Identify contiguous morning (5-11) and evening (13-21) hours within 85% of peak
    morning_window = [
        int(h)
        for h, v in morning_slice.items()
        if v >= 0.85 * morning_slice.max()
    ]
    evening_window = [
        int(h)
        for h, v in evening_slice.items()
        if v >= 0.85 * evening_slice.max()
    ]

    return {
        "hourly_averages": hourly_avg.to_dict(),
        "morning_peak_hour": morning_peak_hour,
        "morning_peak_volume": float(morning_slice.max()),
        "morning_window_hours": morning_window,
        "evening_peak_hour": evening_peak_hour,
        "evening_peak_volume": float(evening_slice.max()),
        "evening_window_hours": evening_window,
        "overall_peak_hour": overall_peak_hour,
        "overall_peak_volume": float(hourly_avg.max()),
        "lowest_hour": lowest_hour,
        "lowest_volume": float(hourly_avg.min()),
    }
