"""End-to-end training pipeline for Smart Traffic AI regression models."""

from __future__ import annotations

from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from src.data_loader import DEFAULT_DATASET_PATH, load_raw_dataset
from src.evaluate_model import (
    compute_regression_metrics,
    get_feature_importance,
    select_best_model,
)
from src.preprocessing import (
    build_preprocessor,
    chronological_train_test_split,
    clean_and_prepare_base_data,
    split_features_and_target,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_FILE_MAP = {
    "Linear Regression": "linear_regression.pkl",
    "Decision Tree Regressor": "decision_tree.pkl",
    "Random Forest Regressor": "random_forest.pkl",
}


def build_candidate_models() -> dict[str, object]:
    """Instantiate the three regression models for comparison."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=12,
            min_samples_leaf=10,
            random_state=42,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            n_jobs=-1,
        ),
    }


def saved_artifacts_exist(models_dir: Path | str = MODELS_DIR) -> bool:
    """Return True if all required model and preprocessing artifacts already exist."""
    m_dir = Path(models_dir)
    required = [
        "best_model.pkl",
        "linear_regression.pkl",
        "decision_tree.pkl",
        "random_forest.pkl",
        "preprocessing.pkl",
        "evaluation_artifacts.pkl",
    ]
    return all((m_dir / fname).exists() for fname in required)


def train_and_save_models(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    models_dir: Path | str = MODELS_DIR,
    test_size: float = 0.2,
    auto_download: bool = True,
) -> dict:
    """Execute full preprocessing, chronological split, training, evaluation, and saving."""
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset(dataset_path=dataset_path, auto_download=auto_download)
    model_df, data_stats = clean_and_prepare_base_data(raw_df)

    train_df, test_df = chronological_train_test_split(model_df, test_size=test_size)
    X_train, y_train = split_features_and_target(train_df)
    X_test, y_test = split_features_and_target(test_df)

    # Fit preprocessing strictly on training observations to prevent data leakage.
    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    transformed_feature_names = list(preprocessor.get_feature_names_out())

    candidates = build_candidate_models()
    trained_models: dict[str, object] = {}
    metrics_list: list[dict] = []
    test_predictions: dict[str, np.ndarray] = {}

    for model_name, model in candidates.items():
        start_time = time.perf_counter()
        model.fit(X_train_processed, y_train)
        train_seconds = round(time.perf_counter() - start_time, 3)

        y_pred = model.predict(X_test_processed)
        metrics = compute_regression_metrics(y_test, y_pred, model_name)
        metrics["Train_Time_s"] = train_seconds

        metrics_list.append(metrics)
        trained_models[model_name] = model
        test_predictions[model_name] = y_pred

        joblib.dump(model, models_path / MODEL_FILE_MAP[model_name], compress=3)

    best_metric_row = select_best_model(metrics_list)
    best_model_name = best_metric_row["Model"]
    best_model = trained_models[best_model_name]

    joblib.dump(best_model, models_path / "best_model.pkl", compress=3)
    joblib.dump(preprocessor, models_path / "preprocessing.pkl", compress=3)

    rf_importance_df = get_feature_importance(
        trained_models["Random Forest Regressor"],
        transformed_feature_names,
    )

    evaluation_artifacts = {
        "metrics": metrics_list,
        "best_model_name": best_model_name,
        "best_model_metrics": best_metric_row,
        "data_stats": data_stats,
        "split_info": {
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_start": str(train_df["date_time"].min()),
            "train_end": str(train_df["date_time"].max()),
            "test_start": str(test_df["date_time"].min()),
            "test_end": str(test_df["date_time"].max()),
        },
        "transformed_feature_names": transformed_feature_names,
        "rf_feature_importance": rf_importance_df.to_dict(orient="records")
        if rf_importance_df is not None
        else [],
        "test_dates": test_df["date_time"].astype(str).tolist(),
        "y_test": y_test.to_numpy(dtype=float),
        "test_predictions": test_predictions,
    }
    joblib.dump(evaluation_artifacts, models_path / "evaluation_artifacts.pkl", compress=3)
    return evaluation_artifacts


def ensure_models_trained(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    models_dir: Path | str = MODELS_DIR,
) -> dict:
    """Load saved evaluation artifacts if present; train only when missing."""
    models_path = Path(models_dir)
    if saved_artifacts_exist(models_path):
        return joblib.load(models_path / "evaluation_artifacts.pkl")
    return train_and_save_models(dataset_path=dataset_path, models_dir=models_path)


if __name__ == "__main__":
    print("Starting Smart Traffic AI model training pipeline...")
    results = train_and_save_models()
    metrics_df = pd.DataFrame(results["metrics"])
    print("\nData Summary:")
    for k, v in results["data_stats"].items():
        if k != "missing_values":
            print(f"  {k}: {v}")
    print("\nChronological Split:")
    for k, v in results["split_info"].items():
        print(f"  {k}: {v}")
    print("\nModel Evaluation Results (Test Set):")
    print(metrics_df.to_string(index=False))
    print(f"\nBest Performing Model (Lowest RMSE): {results['best_model_name']}")
    print(f"Artifacts saved to: {MODELS_DIR}")
