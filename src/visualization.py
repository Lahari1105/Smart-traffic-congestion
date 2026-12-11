"""Plotly and Matplotlib/Seaborn visualizations for Smart Traffic AI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.feature_engineering import DAY_NAMES, MONTH_NAMES

DARK_BG = "#0A0F1E"
CARD_BG = "#111827"
GRID_COLOR = "rgba(148, 163, 184, 0.14)"
TEXT_COLOR = "#F8FAFC"
MUTED_TEXT = "#94A3B8"

TRAFFIC_GREEN = "#10B981"
TRAFFIC_YELLOW = "#FACC15"
TRAFFIC_ORANGE = "#F97316"
TRAFFIC_RED = "#EF4444"
ACCENT_CYAN = "#38BDF8"
ACCENT_INDIGO = "#818CF8"


def apply_dark_theme(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Apply consistent dark-navy transportation dashboard styling to a Plotly figure."""
    fig.update_layout(
        title={
            "text": title,
            "font": {"size": 16, "color": TEXT_COLOR, "family": "Inter, sans-serif"},
            "x": 0.02,
            "xanchor": "left",
        },
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=CARD_BG,
        font={"color": TEXT_COLOR, "family": "Inter, sans-serif", "size": 12},
        margin={"l": 50, "r": 25, "t": 55, "b": 45},
        hovermode="closest",
        legend={
            "bgcolor": "rgba(17, 24, 39, 0.75)",
            "bordercolor": "rgba(148, 163, 184, 0.2)",
            "borderwidth": 1,
        },
    )
    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont={"color": MUTED_TEXT},
        title_font={"color": TEXT_COLOR},
    )
    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont={"color": MUTED_TEXT},
        title_font={"color": TEXT_COLOR},
    )
    return fig


def plot_hourly_traffic_profile(
    analytics_df: pd.DataFrame, peak_info: dict
) -> go.Figure:
    """1. Hour vs Average Traffic Volume line chart with auto-detected peaks."""
    hourly = (
        analytics_df.groupby("hour", as_index=False)["traffic_volume"]
        .agg(["mean", "median", "std"])
        .reset_index()
    )
    fig = go.Figure()

    # Shaded auto-detected morning and evening peak zones
    m_hours = peak_info.get("morning_window_hours", [])
    e_hours = peak_info.get("evening_window_hours", [])
    if m_hours:
        fig.add_vrect(
            x0=min(m_hours) - 0.4,
            x1=max(m_hours) + 0.4,
            fillcolor="rgba(250, 204, 21, 0.10)",
            line_width=0,
            annotation_text="Morning Peak Window",
            annotation_position="top left",
            annotation_font_color=TRAFFIC_YELLOW,
        )
    if e_hours:
        fig.add_vrect(
            x0=min(e_hours) - 0.4,
            x1=max(e_hours) + 0.4,
            fillcolor="rgba(239, 68, 68, 0.12)",
            line_width=0,
            annotation_text="Evening Peak Window",
            annotation_position="top right",
            annotation_font_color=TRAFFIC_RED,
        )

    fig.add_trace(
        go.Scatter(
            x=hourly["hour"],
            y=hourly["mean"],
            mode="lines+markers",
            name="Mean Traffic Volume",
            line={"color": ACCENT_CYAN, "width": 3},
            marker={"size": 7, "color": ACCENT_CYAN},
            hovertemplate="Hour %{x}:00<br>Avg Volume: %{y:,.0f} veh/h<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hourly["hour"],
            y=hourly["median"],
            mode="lines",
            name="Median Traffic Volume",
            line={"color": TRAFFIC_GREEN, "width": 2, "dash": "dot"},
            hovertemplate="Hour %{x}:00<br>Median Volume: %{y:,.0f} veh/h<extra></extra>",
        )
    )

    m_peak = peak_info["morning_peak_hour"]
    e_peak = peak_info["evening_peak_hour"]
    fig.add_trace(
        go.Scatter(
            x=[m_peak, e_peak],
            y=[peak_info["morning_peak_volume"], peak_info["evening_peak_volume"]],
            mode="markers",
            name="Detected Peaks",
            marker={"size": 12, "color": [TRAFFIC_YELLOW, TRAFFIC_RED], "symbol": "diamond"},
            hovertemplate="Peak Hour %{x}:00<br>Avg Volume: %{y:,.0f} veh/h<extra></extra>",
        )
    )

    fig.update_xaxes(title_text="Hour of Day (0–23)", dtick=2)
    fig.update_yaxes(title_text="Traffic Volume (vehicles/hour)")
    return apply_dark_theme(fig, "Hourly Average Traffic Profile & Detected Peak Windows")


def plot_daily_traffic_bar(analytics_df: pd.DataFrame) -> go.Figure:
    """2. Day of Week vs Average Traffic Volume bar chart."""
    daily = (
        analytics_df.groupby(["day_of_week", "day_name"], as_index=False)["traffic_volume"]
        .mean()
        .sort_values("day_of_week")
    )
    colors = [
        TRAFFIC_ORANGE if d < 5 else TRAFFIC_GREEN for d in daily["day_of_week"]
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=daily["day_name"],
                y=daily["traffic_volume"],
                marker_color=colors,
                text=daily["traffic_volume"].round(0).astype(int),
                textposition="outside",
                hovertemplate="%{x}<br>Avg Volume: %{y:,.0f} veh/h<extra></extra>",
            )
        ]
    )
    fig.update_xaxes(title_text="Day of Week (Orange = Weekday, Green = Weekend)")
    fig.update_yaxes(title_text="Average Traffic Volume (vehicles/hour)", range=[0, daily["traffic_volume"].max() * 1.18])
    return apply_dark_theme(fig, "Average Traffic Volume by Day of Week")


def plot_weekday_vs_weekend(analytics_df: pd.DataFrame) -> go.Figure:
    """Hourly weekday vs weekend comparison line chart."""
    grouped = (
        analytics_df.groupby(["hour", "day_type"], as_index=False)["traffic_volume"]
        .mean()
    )
    fig = px.line(
        grouped,
        x="hour",
        y="traffic_volume",
        color="day_type",
        markers=True,
        color_discrete_map={"Weekday": TRAFFIC_ORANGE, "Weekend": TRAFFIC_GREEN},
        labels={"hour": "Hour of Day", "traffic_volume": "Avg Traffic Volume (veh/h)", "day_type": "Day Type"},
    )
    fig.update_xaxes(dtick=2)
    return apply_dark_theme(fig, "Weekday vs. Weekend Hourly Traffic Pattern")


def plot_monthly_traffic_trend(analytics_df: pd.DataFrame) -> go.Figure:
    """8. Monthly traffic volume bar/line chart."""
    monthly = (
        analytics_df.groupby(["month", "month_name"], as_index=False)["traffic_volume"]
        .mean()
        .sort_values("month")
    )
    fig = go.Figure(
        data=[
            go.Bar(
                x=monthly["month_name"],
                y=monthly["traffic_volume"],
                marker_color=ACCENT_CYAN,
                opacity=0.85,
                name="Monthly Avg",
                hovertemplate="%{x}<br>Avg Volume: %{y:,.0f} veh/h<extra></extra>",
            ),
            go.Scatter(
                x=monthly["month_name"],
                y=monthly["traffic_volume"],
                mode="lines+markers",
                line={"color": TRAFFIC_YELLOW, "width": 2.5},
                name="Trend",
                hoverinfo="skip",
            ),
        ]
    )
    fig.update_xaxes(title_text="Month", categoryorder="array", categoryarray=MONTH_NAMES)
    fig.update_yaxes(title_text="Average Traffic Volume (vehicles/hour)")
    return apply_dark_theme(fig, "Monthly Average Traffic Volume Trend")


def plot_weather_vs_traffic(analytics_df: pd.DataFrame) -> go.Figure:
    """3. Weather condition vs Traffic Volume summary chart."""
    weather_stats = (
        analytics_df.groupby("weather_main", as_index=False)
        .agg(
            avg_volume=("traffic_volume", "mean"),
            observations=("traffic_volume", "count"),
        )
        .sort_values("avg_volume", ascending=True)
    )
    fig = go.Figure(
        data=[
            go.Bar(
                x=weather_stats["avg_volume"],
                y=weather_stats["weather_main"],
                orientation="h",
                marker={
                    "color": weather_stats["avg_volume"],
                    "colorscale": [
                        [0.0, TRAFFIC_GREEN],
                        [0.5, TRAFFIC_YELLOW],
                        [1.0, TRAFFIC_ORANGE],
                    ],
                },
                customdata=weather_stats["observations"],
                hovertemplate=(
                    "<b>%{y}</b><br>Avg Volume: %{x:,.0f} veh/h<br>"
                    "Records: %{customdata:,}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_xaxes(title_text="Average Traffic Volume (vehicles/hour)")
    fig.update_yaxes(title_text="Weather Condition")
    return apply_dark_theme(fig, "Historical Average Traffic Volume by Weather Condition")


def plot_weather_scenario_comparison(scenario_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing predicted traffic volume across simulated weather scenarios."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=scenario_df["Scenario"],
                y=scenario_df["Predicted Volume"],
                marker_color=scenario_df["Color"],
                text=scenario_df["Predicted Volume"].round(0).astype(int),
                textposition="outside",
                customdata=scenario_df["Traffic Intensity"],
                hovertemplate=(
                    "<b>%{x}</b><br>Predicted Volume: %{y:,.0f} veh/h<br>"
                    "Intensity: %{customdata}<extra></extra>"
                ),
            )
        ]
    )
    max_val = max(scenario_df["Predicted Volume"].max(), 1000)
    fig.update_xaxes(title_text="Simulated Weather Scenario")
    fig.update_yaxes(title_text="Predicted T+1h Volume (vehicles/hour)", range=[0, max_val * 1.18])
    return apply_dark_theme(fig, "One-Hour-Ahead Prediction Across Weather Scenarios", height=400)


def plot_traffic_distribution(
    analytics_df: pd.DataFrame, thresholds: dict[str, int]
) -> go.Figure:
    """4. Traffic volume distribution histogram with intensity threshold markers."""
    fig = px.histogram(
        analytics_df,
        x="traffic_volume",
        nbins=50,
        color_discrete_sequence=[ACCENT_CYAN],
        labels={"traffic_volume": "Traffic Volume (vehicles/hour)"},
    )
    for val, label, color in [
        (thresholds["low_max"], f"Low Max ({thresholds['low_max']})", TRAFFIC_GREEN),
        (thresholds["moderate_max"], f"Mod Max ({thresholds['moderate_max']})", TRAFFIC_YELLOW),
        (thresholds["high_max"], f"High Max ({thresholds['high_max']})", TRAFFIC_RED),
    ]:
        fig.add_vline(
            x=val,
            line_dash="dash",
            line_color=color,
            annotation_text=label,
            annotation_position="top",
            annotation_font_color=color,
        )
    fig.update_yaxes(title_text="Hourly Observation Count")
    return apply_dark_theme(fig, "Historical Traffic Volume Distribution")


def plot_model_metric_comparison(
    metrics_df: pd.DataFrame, metric_col: str, title: str, color: str
) -> go.Figure:
    """6. Bar chart comparing models on a single metric (RMSE, MAE, or R2)."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=metrics_df["Model"],
                y=metrics_df[metric_col],
                marker_color=color,
                text=metrics_df[metric_col].round(3),
                textposition="outside",
                hovertemplate="%{x}<br>" + metric_col + ": %{y:.4f}<extra></extra>",
            )
        ]
    )
    max_y = max(metrics_df[metric_col].max(), 0.1)
    fig.update_xaxes(title_text="Regression Model")
    fig.update_yaxes(title_text=metric_col, range=[0, max_y * 1.2])
    return apply_dark_theme(fig, title, height=360)


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    sample_limit: int = 2500,
) -> go.Figure:
    """5. Actual vs Predicted traffic volume scatter plot with ideal y=x line."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if len(y_t) > sample_limit:
        step = max(1, len(y_t) // sample_limit)
        y_t = y_t[::step]
        y_p = y_p[::step]

    max_val = float(max(y_t.max(), y_p.max()))
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=y_t,
            y=y_p,
            mode="markers",
            name="Test Observations",
            marker={"size": 5, "color": ACCENT_CYAN, "opacity": 0.45},
            hovertemplate="Actual: %{x:,.0f}<br>Predicted: %{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            name="Ideal Fit (y = x)",
            line={"color": TRAFFIC_YELLOW, "width": 2, "dash": "dash"},
        )
    )
    fig.update_xaxes(title_text="Actual Next-Hour Traffic Volume (veh/h)")
    fig.update_yaxes(title_text="Predicted Next-Hour Traffic Volume (veh/h)")
    return apply_dark_theme(fig, f"Actual vs. Predicted Traffic Volume ({model_name})")


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    sample_limit: int = 2500,
) -> go.Figure:
    """Residual error (Actual - Predicted) vs Predicted scatter plot."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    residuals = y_t - y_p
    if len(y_t) > sample_limit:
        step = max(1, len(y_t) // sample_limit)
        y_p = y_p[::step]
        residuals = residuals[::step]

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=y_p,
            y=residuals,
            mode="markers",
            name="Residuals",
            marker={"size": 5, "color": TRAFFIC_ORANGE, "opacity": 0.45},
            hovertemplate="Predicted: %{x:,.0f}<br>Residual Error: %{y:,.0f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color=TRAFFIC_GREEN)
    fig.update_xaxes(title_text="Predicted Traffic Volume (veh/h)")
    fig.update_yaxes(title_text="Residual Error (Actual - Predicted)")
    return apply_dark_theme(fig, f"Residual Error Analysis ({model_name})")


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """7. Horizontal bar chart of actual Random Forest feature importances."""
    top_df = importance_df.head(top_n).sort_values("Importance", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=top_df["Importance"] * 100.0,
                y=top_df["Feature"],
                orientation="h",
                marker_color=TRAFFIC_GREEN,
                text=(top_df["Importance"] * 100.0).round(2).astype(str) + "%",
                textposition="outside",
                hovertemplate="%{y}<br>Importance: %{x:.2f}%<extra></extra>",
            )
        ]
    )
    max_x = max((top_df["Importance"] * 100.0).max(), 5.0)
    fig.update_xaxes(title_text="Relative Feature Importance (%)", range=[0, max_x * 1.18])
    fig.update_yaxes(title_text="Feature")
    return apply_dark_theme(fig, "Random Forest Feature Importance (Trained Model)", height=460)


def plot_correlation_heatmap(analytics_df: pd.DataFrame) -> go.Figure:
    """Correlation heatmap for numeric traffic, weather, and calendar features."""
    corr_cols = [
        "traffic_volume",
        "temp_clean",
        "rain_1h_clean",
        "snow_1h",
        "clouds_all",
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "is_holiday",
    ]
    available = [c for c in corr_cols if c in analytics_df.columns]
    corr_matrix = analytics_df[available].corr().round(2)

    rename_map = {
        "traffic_volume": "Traffic Volume",
        "temp_clean": "Temp (K)",
        "rain_1h_clean": "Rain (1h)",
        "snow_1h": "Snow (1h)",
        "clouds_all": "Clouds (%)",
        "hour": "Hour",
        "day_of_week": "Day of Week",
        "month": "Month",
        "is_weekend": "Weekend",
        "is_holiday": "Holiday",
    }
    labels = [rename_map.get(c, c) for c in corr_matrix.columns]

    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=labels,
            y=labels,
            colorscale="RdBu",
            zmid=0,
            text=corr_matrix.values,
            texttemplate="%{text}",
            hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>",
        )
    )
    return apply_dark_theme(fig, "Feature Correlation Matrix (Cleaned Hourly Data)", height=480)
