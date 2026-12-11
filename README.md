# SMART TRAFFIC AI
### Smart Traffic Congestion Prediction and Analysis System Using Machine Learning

> **Predict. Analyse. Understand Traffic.**  
> A complete CSE-AIML microproject implementing a leak-free time-series machine learning pipeline, model benchmarking, weather-aware scenario forecasting, peak-hour analytics, and a dark-navy transportation dashboard built with Python, Scikit-learn, Plotly, and Streamlit.

---

## 1. Project Abstract

Urban highway corridors face recurring commuter bottlenecks and weather-sensitive slowdowns that static schedules cannot anticipate. **Smart Traffic AI** is an end-to-end machine learning forecasting and traffic analysis system designed to predict hourly highway traffic volume **one hour ahead (`T + 1h`)** using historical traffic momentum (`T - 1h`, `T - 2h`, `T - 3h`), temporal calendar signals, and meteorological observations. Trained and evaluated on the **UCI Metro Interstate Traffic Volume** dataset (48,204 hourly records from 2012 to 2018), the system resolves multi-weather timestamp duplicates, filters timestamp gaps, enforces a strictly chronological 80/20 train-test split, and benchmarks **Linear Regression**, **Decision Tree Regression**, and **Random Forest Regression**. The lowest-RMSE model (**Random Forest Regressor**, Test RMSE **289.45**, $R^2$ **0.9783**) is automatically selected and integrated into an interactive 7-page Streamlit dashboard.

---

## 2. Five Project Objectives

1. **Historical Data Ingestion & Cleaning:** Automatically load and validate the UCI Metro Interstate Traffic Volume dataset, handle missing values and duplicate timestamps, and isolate sensor anomalies.
2. **Leak-Free Time-Series Feature Engineering:** Extract calendar indicators (`hour`, `day_of_week`, `month`, `is_weekend`, `is_holiday`) alongside strictly historical lag features (`T-1h`, `T-2h`, `T-3h`) to predict traffic volume at `T+1h`.
3. **Comparative Model Benchmarking:** Train and evaluate Linear Regression, Decision Tree Regression, and Random Forest Regression on a chronological test set using MAE, MSE, RMSE, and $R^2$, selecting the best model by lowest test RMSE.
4. **Weather-Aware Forecasting & Congestion Classification:** Translate predicted vehicle counts into configurable intensity levels (Low, Moderate, High, Severe) and simulate predictions across Clear, Rainy, Heavy Rain, and Snowy scenarios.
5. **Interactive Analytics & Deployment:** Deliver a professional, responsive Streamlit application combining live model inference, data-driven peak-hour detection, model diagnostics, and dataset insights.

---

## 3. Problem Statement

Highway traffic managers and commuters lack lightweight, interpretable tools that combine short-term traffic momentum with weather and time-of-day context to anticipate congestion one hour before it builds up. Traditional statistical averages miss sudden transitions between off-peak and rush-hour periods, while naive ML pipelines often suffer from timestamp leakage and random shuffling of time-series data. This project solves that problem by constructing a leak-free, chronologically validated regression pipeline with an intuitive forecasting interface.

---

## 4. Literature Survey Structure

For academic reporting, the literature review can be structured across four themes:

| Survey Theme | Focus Areas | Key Takeaways for This Project |
| :--- | :--- | :--- |
| **1. Statistical Time-Series Forecasting** | ARIMA, SARIMA, Exponential Smoothing | Captures seasonality well, but struggles to incorporate nonlinear multi-feature interactions (weather + calendar + lags) cleanly. |
| **2. Classical Machine Learning Regression** | Linear Regression, SVR, Decision Trees | Linear models provide interpretable baselines (`R² ≈ 0.69`), while tree-based models capture nonlinear rush-hour thresholds. |
| **3. Ensemble Learning for Traffic Volume** | Random Forest, Gradient Boosting | Bagged decision trees reduce variance and handle mixed numeric/categorical inputs effectively without heavy hyperparameter tuning. |
| **4. Deep Sequence Models** | LSTM, GRU, Temporal Transformers | Powerful for very large multi-sensor networks, but computationally heavier and less transparent for a 7-day academic microproject. |

---

## 5. Dataset Description

- **Source:** [UCI Machine Learning Repository — Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume)
- **Raw Size:** 48,204 rows × 9 columns (hourly I-94 westbound traffic in Minneapolis–St. Paul, MN, USA, from `2012-10-02` to `2018-09-30`).
- **Columns:**
  - `holiday` — US national/regional holiday name (`None` for non-holidays; parsed by Pandas as `NaN` unless handled)
  - `temp` — Average temperature in Kelvin (`K`)
  - `rain_1h` — Rainfall in the last hour (`mm`)
  - `snow_1h` — Snowfall in the last hour (`mm`)
  - `clouds_all` — Cloud coverage percentage (`0–100%`)
  - `weather_main` — Short weather category (`Clear`, `Clouds`, `Rain`, `Snow`, `Mist`, etc.)
  - `weather_description` — Detailed weather text
  - `date_time` — Observation timestamp (`YYYY-MM-DD HH:MM:SS`)
  - `traffic_volume` — Hourly westbound vehicle count (`0–7,280` vehicles/hour)

### Manual Dataset Download Instructions
`src/data_loader.py` automatically downloads and extracts the dataset from UCI when `dataset/Metro_Interstate_Traffic_Volume.csv` is missing. If offline or if automatic download fails:
1. Open https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
2. Download and extract `Metro_Interstate_Traffic_Volume.csv`.
3. Place it at: `dataset/Metro_Interstate_Traffic_Volume.csv`.

---

## 6. System Architecture & Methodology

```text
Raw UCI CSV (48,204 rows)
   │
   ▼
[1. Data Cleaning & Quality Audit] (src/preprocessing.py)
   ├── Restore holiday 'None' values & drop 17 exact row duplicates
   ├── Sort chronologically & deduplicate 7,629 multi-weather timestamps -> 40,575 unique hours
   └── Flag impossible sensor spikes (temp < 200 K, rain_1h > 100 mm/h) as NaN
   │
   ▼
[2. Leak-Free Feature & Target Engineering] (src/preprocessing.py, src/feature_engineering.py)
   ├── Calendar features at T: hour, day_of_week, month, is_weekend, is_holiday
   ├── Historical lags: lag_1h (T-1), lag_2h (T-2), lag_3h (T-3)
   ├── Target: traffic_volume at T+1h
   └── Keep strictly consecutive 1-hour windows (T-3..T+1) -> 35,193 modeling rows
   │
   ▼
[3. Chronological Split & Preprocessing Pipeline]
   ├── Train (80%): 28,154 rows (2012-10-02 12:00 to 2017-12-08 15:00)
   ├── Test  (20%):  7,039 rows (2017-12-08 16:00 to 2018-09-30 22:00)
   └── ColumnTransformer fit ONLY on Train: Median Imputer + StandardScaler + OneHotEncoder
   │
   ▼
[4. Training, Evaluation & Persistence] (src/train_model.py, src/evaluate_model.py)
   ├── Linear Regression | Decision Tree Regressor | Random Forest Regressor
   ├── Select lowest-RMSE model on Test Set -> Random Forest Regressor
   └── Save models/*.pkl & preprocessing.pkl via Joblib
   │
   ▼
[5. Streamlit Dashboard & Inference] (app.py, src/prediction.py, src/visualization.py)
   └── 7 Interactive Pages: Home, Prediction, Weather Analysis, Peak Hours, Model Comparison, Insights, About
```

---

## 7. Modules Explanation

| Module | Responsibility |
| :--- | :--- |
| `src/data_loader.py` | Downloads UCI dataset automatically (with manual fallback instructions) and validates schema. |
| `src/preprocessing.py` | Audits data quality, deduplicates hourly timestamps, enforces consecutive 1h windows, splits chronologically, and builds the `ColumnTransformer`. |
| `src/feature_engineering.py` | Defines the 13 input features, validates prediction inputs, computes EDA tables, and auto-detects peak hours. |
| `src/train_model.py` | Trains Linear Regression, Decision Tree, and Random Forest models, selects the lowest-RMSE winner, and persists `.pkl` artifacts. |
| `src/evaluate_model.py` | Computes MAE, MSE, RMSE, $R^2$, selects best model, and extracts real Random Forest feature importances. |
| `src/prediction.py` | Loads saved artifacts, runs `T+1h` forecasts, classifies configurable traffic intensity levels, and runs weather scenario comparisons. |
| `src/visualization.py` | Generates interactive dark-theme Plotly charts across analytics, model diagnostics, and weather scenarios. |
| `app.py` | 7-page Streamlit intelligent transportation dashboard. |

---

## 8. Algorithms & Actual Model Evaluation Results

All three models were trained on **28,154** chronological observations (`2012-10-02` to `2017-12-08`) and evaluated on **7,039** future observations (`2017-12-08` to `2018-09-30`):

| Model | MAE | MSE | RMSE | $R^2$ Score | Train Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Linear Regression** | 864.2576 | 1,188,272.1586 | 1090.0790 | 0.6916 | 0.054 |
| **Decision Tree Regressor** (`max_depth=12, min_samples_leaf=10`) | 203.5335 | 99,736.6724 | 315.8111 | 0.9741 | 0.333 |
| **Random Forest Regressor** (`n_estimators=100, max_depth=15`) | **183.4977** | **83,782.2409** | **289.4516** | **0.9783** | 2.148 |

- **Automatically Selected Best Model (Lowest Test RMSE):** **Random Forest Regressor** (`RMSE = 289.4516`, `R² = 0.9783`).

---

## 9. Installation & Execution Instructions

### Installation
```bash
pip install -r requirements.txt
```

### Train & Evaluate Models (Only Needed Once or to Retrain)
```bash
python -m src.train_model
```

### Launch the Streamlit Application
```bash
streamlit run app.py
```

### Run Automated Verification Tests
```bash
pytest -v
```

---

## 10. Application Screenshots Section

After launching `streamlit run app.py`, capture and attach screenshots of:
1. **Home Dashboard** — KPI summary cards and hourly traffic overview.
2. **Traffic Prediction** — One-hour-ahead form, predicted volume, and congestion badge.
3. **Weather Analysis** — Scenario comparison bar chart and weather-vs-traffic analysis.
4. **Peak Hour Analysis** — Auto-detected morning/evening rush windows and weekday vs. weekend trends.
5. **Model Comparison** — Evaluation table, Actual vs. Predicted scatter plot, residuals, and Random Forest feature importance.
6. **Dataset Insights** — Missing-value audit, distribution histogram, and correlation heatmap.

---

## 11. Advantages, Limitations & Future Enhancements

### Advantages
- Zero data leakage: deduplicated timestamps, strict chronological split, and train-only preprocessor fitting.
- Fast inference via cached Joblib artifacts without retraining on app restarts.
- Interpretable outputs with configurable traffic intensity thresholds and weather scenario simulations.

### Limitations
- **Historical Training Window:** Trained on 2012–2018 I-94 Minnesota records; does not ingest live traffic loop detectors.
- **Prototype Intensity Thresholds:** Default bands (`0–1500` Low, `1501–3000` Moderate, `3001–4500` High, `>4500` Severe) are illustrative and must be calibrated to local road lane capacity.
- **Unobserved Incidents:** Accidents, road closures, and special events not marked as holidays are outside the feature set.
- **Associational Weather Insights:** Scenario comparisons show model sensitivity to historical correlations, not causal proof of weather effects.

### Future Enhancements
- Connect real-time DOT traffic sensors and live OpenWeather feeds.
- Extend forecasting horizons (`T+3h`, `T+6h`, `T+24h`) with Gradient Boosting / LightGBM comparisons.
- Add road-corridor capacity configuration and automated congestion alerts.

---

## 12. Viva Questions and Answers

1. **Q: Why did you use a chronological train-test split instead of `train_test_split(..., shuffle=True)`?**  
   **A:** Traffic volume is a time series. Random shuffling lets future hours leak into the training set, inflating accuracy unrealistically. Chronological splitting ensures the model is tested strictly on future dates (`2017–2018`) after the training cutoff (`2012–2017`).

2. **Q: Why is `date_time` deduplication necessary before creating `lag_1h` and the `T+1h` target?**  
   **A:** The raw UCI dataset contains 7,629 duplicate timestamps when multiple weather conditions occur in the same hour. Without deduplicating by `date_time`, `shift(-1)` would accidentally target the *same* hour `T` instead of `T+1h`, causing severe target leakage.

3. **Q: Why did Random Forest outperform Linear Regression by such a large margin?**  
   **A:** Highway traffic follows strongly nonlinear daily cycles (morning and evening rush hours, weekend shifts) combined with recent traffic momentum (`T-1h`). Linear Regression fits a single hyperplane, whereas Random Forest averages 100 decision trees that capture nonlinear interactions.

4. **Q: How did you prevent preprocessing data leakage?**  
   **A:** `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside the Scikit-learn `ColumnTransformer` are fitted exclusively on `X_train` using `fit_transform(X_train)` and only applied via `transform(X_test)` during evaluation and inference.

5. **Q: Are the Low/Moderate/High/Severe thresholds universal highway standards?**  
   **A:** No. They are illustrative prototype ranges (`0–1500`, `1501–3000`, `3001–4500`, `>4500` vehicles/hour) made configurable in the sidebar so they can be calibrated to any specific road's lane count and capacity.

6. **Q: What happens if automatic dataset download fails?**  
   **A:** `src/data_loader.py` raises a clear error message with the UCI dataset URL and step-by-step instructions to place `Metro_Interstate_Traffic_Volume.csv` inside the `dataset/` folder.
