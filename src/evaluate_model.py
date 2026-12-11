"""Model evaluation metrics, best-model selection, and feature importance."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.feature_engineering import FEATURE_DISPLAY_NAMES


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    model_name: str,
) -> dict:
    """Compute MAE, MSE, RMSE, and R^2 score for a regression model."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    return {
        "Model": model_name,
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def select_best_model(metrics_list: list[dict]) -> dict:
    """Select the model with the lowest test-set RMSE."""
    if not metrics_list:
        raise ValueError("metrics_list cannot be empty.")
    return min(metrics_list, key=lambda row: row["RMSE"])


def format_transformed_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer output names into readable feature labels."""
    if raw_name.startswith("num__"):
        base = raw_name.replace("num__", "", 1)
        return FEATURE_DISPLAY_NAMES.get(base, base)
    if raw_name.startswith("cat__weather_main_"):
        weather = raw_name.replace("cat__weather_main_", "", 1)
        return f"Weather: {weather}"
    return raw_name


def get_feature_importance(model, feature_names: list[str]) -> pd.DataFrame | None:
    """Extract real feature importances from a fitted tree-based model."""
    if not hasattr(model, "feature_importances_"):
        return None

    importances = np.asarray(model.feature_importances_, dtype=float)
    if len(importances) != len(feature_names):
        raise ValueError(
            f"Mismatch between importances ({len(importances)}) and "
            f"feature names ({len(feature_names)})."
        )

    df = pd.DataFrame(
        {
            "RawFeature": feature_names,
            "Feature": [format_transformed_feature_name(name) for name in feature_names],
            "Importance": importances,
        }
    )
    return df.sort_values("Importance", ascending=False).reset_index(drop=True)
