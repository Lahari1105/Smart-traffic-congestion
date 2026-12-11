"""SMART TRAFFIC AI — Road & Traffic Sign Themed Intelligent Transportation Dashboard."""

from __future__ import annotations

from datetime import datetime, time
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import load_raw_dataset
from src.feature_engineering import (
    WEATHER_CATEGORIES,
    compute_analytics_dataframe,
    identify_peak_hours,
)
from src.prediction import (
    DEFAULT_INTENSITY_THRESHOLDS,
    PROTOTYPE_THRESHOLD_DISCLAIMER,
    compare_weather_scenarios,
    load_prediction_artifacts,
    predict_next_hour_traffic,
)
from src.preprocessing import inspect_data_quality
from src.train_model import ensure_models_trained
from src.visualization import (
    ACCENT_CYAN,
    TRAFFIC_GREEN,
    TRAFFIC_ORANGE,
    TRAFFIC_YELLOW,
    plot_actual_vs_predicted,
    plot_correlation_heatmap,
    plot_daily_traffic_bar,
    plot_feature_importance,
    plot_hourly_traffic_profile,
    plot_model_metric_comparison,
    plot_monthly_traffic_trend,
    plot_residuals,
    plot_traffic_distribution,
    plot_weather_scenario_comparison,
    plot_weather_vs_traffic,
    plot_weekday_vs_weekend,
)

st.set_page_config(
    page_title="SMART TRAFFIC AI | Congestion Prediction & Analysis",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.stApp {
    background:
        radial-gradient(circle at 15% 10%, rgba(16, 185, 129, 0.08), transparent 40%),
        radial-gradient(circle at 85% 15%, rgba(250, 204, 21, 0.07), transparent 40%),
        linear-gradient(180deg, #090D16 0%, #0E1420 55%, #080B12 100%);
    color: #F8FAFC;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0C111C 0%, #090D16 100%);
    border-right: 3px dashed rgba(250, 204, 21, 0.45);
}
.hazard-stripe {
    height: 10px;
    border-radius: 6px;
    background: repeating-linear-gradient(
        -45deg,
        #FACC15,
        #FACC15 12px,
        #111827 12px,
        #111827 24px
    );
    border: 1px solid rgba(250, 204, 21, 0.5);
    margin-bottom: 0.9rem;
}
.gantry-sign {
    background: linear-gradient(135deg, #065F46 0%, #064E3B 65%, #043927 100%);
    border: 3px solid #F8FAFC;
    border-radius: 16px;
    padding: 1.25rem 1.6rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 0 0 4px #064E3B, 0 12px 30px rgba(0, 0, 0, 0.5);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.25rem;
    flex-wrap: wrap;
}
.gantry-left {
    display: flex;
    align-items: center;
    gap: 1.1rem;
}
.gantry-title {
    font-size: 2.0rem;
    font-weight: 900;
    letter-spacing: 0.06em;
    color: #FFFFFF;
    margin: 0;
    text-shadow: 0 2px 6px rgba(0, 0, 0, 0.45);
}
.gantry-sub {
    color: #D1FAE5;
    font-size: 0.98rem;
    margin: 0.25rem 0 0 0;
    font-weight: 500;
}
.gantry-tag {
    display: inline-block;
    background: #FACC15;
    color: #111827;
    font-weight: 800;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    padding: 0.18rem 0.55rem;
    border-radius: 4px;
    margin-bottom: 0.35rem;
    text-transform: uppercase;
}
.signal-housing {
    background: #111827;
    border: 2px solid #475569;
    border-radius: 14px;
    padding: 0.55rem 0.75rem;
    display: flex;
    align-items: center;
    gap: 10px;
    box-shadow: inset 0 2px 6px rgba(0, 0, 0, 0.8);
}
.lamp {
    width: 16px;
    height: 16px;
    border-radius: 50%;
    display: inline-block;
}
.road-divider {
    height: 14px;
    background: #161E2E;
    border-top: 2px solid rgba(248, 250, 252, 0.55);
    border-bottom: 2px solid rgba(248, 250, 252, 0.55);
    position: relative;
    margin: 1.25rem 0;
    border-radius: 3px;
}
.road-divider::after {
    content: "";
    position: absolute;
    left: 12px;
    right: 12px;
    top: 4px;
    border-top: 2px dashed #FACC15;
}
.sign-card {
    border-radius: 14px;
    padding: 1.05rem 1.15rem;
    height: 100%;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.38);
    position: relative;
}
.sign-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}
.sign-card-label {
    font-size: 0.76rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}
.sign-card-value {
    font-size: 1.65rem;
    font-weight: 800;
    line-height: 1.2;
    color: #FFFFFF;
}
.sign-card-sub {
    font-size: 0.82rem;
    margin-top: 0.35rem;
    font-weight: 500;
}
.vms-board {
    background: #070A10;
    border: 3px solid #334155;
    border-radius: 14px;
    padding: 1.35rem 1.5rem;
    box-shadow: inset 0 0 24px rgba(0, 0, 0, 0.9), 0 10px 28px rgba(0, 0, 0, 0.45);
}
.traffic-pill {
    display: inline-block;
    padding: 0.28rem 0.8rem;
    border-radius: 999px;
    font-weight: 800;
    font-size: 0.8rem;
    letter-spacing: 0.06em;
}
.info-card {
    background: #111827;
    border: 2px solid rgba(248, 250, 252, 0.22);
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.3);
}
.signal-post-box {
    background: #0B101B;
    border: 2px solid #475569;
    border-radius: 16px;
    padding: 0.9rem 0.65rem;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.65rem;
    box-shadow: inset 0 0 14px rgba(0, 0, 0, 0.85);
}
.signal-lens {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    border: 2px solid #1E293B;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

INTERSTATE_SHIELD_SVG = """<svg width="56" height="58" viewBox="0 0 64 66" xmlns="http://www.w3.org/2000/svg">
<path d="M8 10 C8 6, 56 6, 56 10 L56 32 C56 48, 32 60, 32 60 C32 60, 8 48, 8 32 Z" fill="#1D4ED8" stroke="#FFFFFF" stroke-width="3.5"/>
<path d="M9.5 10 C9.5 7, 54.5 7, 54.5 10 L54.5 21 L9.5 21 Z" fill="#DC2626"/>
<line x1="9" y1="21" x2="55" y2="21" stroke="#FFFFFF" stroke-width="2.5"/>
<text x="32" y="17.5" text-anchor="middle" fill="#FFFFFF" font-size="7.5" font-weight="800" font-family="Arial, sans-serif">INTERSTATE</text>
<text x="32" y="42" text-anchor="middle" fill="#FFFFFF" font-size="18" font-weight="900" font-family="Arial, sans-serif">I-94</text>
</svg>"""


def _sign_svg(kind: str) -> str:
    """Return compact inline road-sign SVG icons for KPI sign cards."""
    if kind == "guide":
        return """<svg width="28" height="28" viewBox="0 0 32 32"><rect x="3" y="5" width="26" height="22" rx="4" fill="#1E3A8A" stroke="#FFFFFF" stroke-width="2"/><text x="16" y="20" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="800" font-family="Arial">INFO</text></svg>"""
    if kind == "speed":
        return """<svg width="28" height="28" viewBox="0 0 32 32"><rect x="4" y="2" width="24" height="28" rx="3" fill="#F8FAFC" stroke="#111827" stroke-width="2"/><text x="16" y="13" text-anchor="middle" fill="#111827" font-size="6.5" font-weight="800" font-family="Arial">AVG</text><text x="16" y="24" text-anchor="middle" fill="#111827" font-size="9.5" font-weight="900" font-family="Arial">FLOW</text></svg>"""
    if kind == "warning":
        return """<svg width="28" height="28" viewBox="0 0 32 32"><polygon points="16,2 30,16 16,30 2,16" fill="#FACC15" stroke="#111827" stroke-width="2"/><text x="16" y="20.5" text-anchor="middle" fill="#111827" font-size="13" font-weight="900" font-family="Arial">!</text></svg>"""
    return """<svg width="28" height="28" viewBox="0 0 32 32"><polygon points="10,3 22,3 29,10 29,22 22,29 10,29 3,22 3,10" fill="#DC2626" stroke="#FFFFFF" stroke-width="2"/><text x="16" y="19.5" text-anchor="middle" fill="#FFFFFF" font-size="8.5" font-weight="900" font-family="Arial">AI</text></svg>"""


@st.cache_data(show_spinner="Loading historical traffic dataset...")
def get_cached_datasets() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """Load raw dataset, quality stats, analytics DataFrame, and peak analysis."""
    raw_df = load_raw_dataset()
    quality_stats = inspect_data_quality(raw_df)
    analytics_df = compute_analytics_dataframe(raw_df)
    peak_info = identify_peak_hours(analytics_df)
    return raw_df, analytics_df, quality_stats, peak_info


@st.cache_resource(show_spinner="Loading trained ML models...")
def get_cached_models() -> tuple[dict, dict]:
    """Load saved models without retraining unless artifacts are missing."""
    eval_artifacts = ensure_models_trained()
    prediction_artifacts = load_prediction_artifacts()
    return eval_artifacts, prediction_artifacts


def render_road_divider() -> None:
    """Render an asphalt highway lane divider between sections."""
    st.markdown('<div class="road-divider"></div>', unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    sign_style: str = "guide",
) -> None:
    """Render a KPI card styled after MUTCD highway guide, regulatory, and warning signs."""
    styles = {
        "guide": {
            "bg": "linear-gradient(135deg, #1E3A8A 0%, #172554 100%)",
            "border": "#F8FAFC",
            "label": "#BFDBFE",
            "sub": "#93C5FD",
            "icon": _sign_svg("guide"),
        },
        "highway": {
            "bg": "linear-gradient(135deg, #065F46 0%, #064E3B 100%)",
            "border": "#F8FAFC",
            "label": "#A7F3D0",
            "sub": "#6EE7B7",
            "icon": _sign_svg("speed"),
        },
        "warning": {
            "bg": "linear-gradient(135deg, #422006 0%, #271504 100%)",
            "border": "#FACC15",
            "label": "#FDE047",
            "sub": "#FACC15",
            "icon": _sign_svg("warning"),
        },
        "priority": {
            "bg": "linear-gradient(135deg, #431407 0%, #271007 100%)",
            "border": "#F97316",
            "label": "#FDBA74",
            "sub": "#FB923C",
            "icon": _sign_svg("priority"),
        },
    }
    cfg = styles.get(sign_style, styles["guide"])
    st.markdown(
        f'<div class="sign-card" style="background:{cfg["bg"]}; border: 2px solid {cfg["border"]};">'
        f'<div class="sign-card-header">'
        f'<span class="sign-card-label" style="color:{cfg["label"]};">{label}</span>'
        f'{cfg["icon"]}'
        f'</div>'
        f'<div class="sign-card-value">{value}</div>'
        f'<div class="sign-card-sub" style="color:{cfg["sub"]};">{subtext}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render the overhead Interstate highway gantry header sign."""
    st.markdown(
        f'<div class="gantry-sign">'
        f'<div class="gantry-left">'
        f'{INTERSTATE_SHIELD_SVG}'
        f'<div>'
        f'<span class="gantry-tag">Corridor Control &amp; Next-Hour Forecast</span>'
        f'<h1 class="gantry-title">SMART TRAFFIC AI</h1>'
        f'<p class="gantry-sub">Predict. Analyse. Understand Traffic. &mdash; Highway Congestion Monitoring</p>'
        f'</div>'
        f'</div>'
        f'<div class="signal-housing" title="Traffic Signal Status Palette">'
        f'<span class="lamp" style="background:#EF4444; box-shadow:0 0 10px #EF4444;"></span>'
        f'<span class="lamp" style="background:#F97316; box-shadow:0 0 10px #F97316;"></span>'
        f'<span class="lamp" style="background:#FACC15; box-shadow:0 0 10px #FACC15;"></span>'
        f'<span class="lamp" style="background:#10B981; box-shadow:0 0 10px #10B981;"></span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, dict[str, int]]:
    """Render highway-control sidebar navigation and configurable thresholds."""
    with st.sidebar:
        st.markdown('<div class="hazard-stripe"></div>', unsafe_allow_html=True)
        st.markdown("### 🛣️ Highway Control Panel")
        page = st.radio(
            "Select Module",
            options=[
                "Home",
                "Traffic Prediction",
                "Weather Analysis",
                "Peak Hour Analysis",
                "Model Comparison",
                "Dataset Insights",
                "About Project",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        with st.expander("🚧 Signal Thresholds (veh/h)", expanded=False):
            st.caption("Adjust traffic signal trigger bands:")
            low_max = st.number_input(
                "🟢 Green — Low Max",
                min_value=100,
                max_value=4000,
                value=DEFAULT_INTENSITY_THRESHOLDS["low_max"],
                step=100,
            )
            mod_max = st.number_input(
                "🟡 Yellow — Moderate Max",
                min_value=int(low_max) + 100,
                max_value=6000,
                value=max(DEFAULT_INTENSITY_THRESHOLDS["moderate_max"], int(low_max) + 500),
                step=100,
            )
            high_max = st.number_input(
                "🟠 Orange — High Max",
                min_value=int(mod_max) + 100,
                max_value=9000,
                value=max(DEFAULT_INTENSITY_THRESHOLDS["high_max"], int(mod_max) + 500),
                step=100,
            )
            st.caption(
                "Illustrative prototype bands; calibrate to road lane capacity for production use."
            )

        st.markdown("---")
        st.markdown(
            """
            <div style="background:#111827; border:1px solid #334155; border-radius:10px; padding:0.75rem; font-size:0.8rem; color:#CBD5E1;">
                <b style="color:#FACC15;">SIGNAL LEGEND</b><br>
                🟢 0–{low:,} : Low Flow<br>
                🟡 {low_p1:,}–{mod:,} : Moderate<br>
                🟠 {mod_p1:,}–{high:,} : High<br>
                🔴 &gt;{high:,} : Severe
            </div>
            """.format(
                low=int(low_max),
                low_p1=int(low_max) + 1,
                mod=int(mod_max),
                mod_p1=int(mod_max) + 1,
                high=int(high_max),
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            "Corridor Data: UCI Metro Interstate I-94 (2012–2018). "
            "Predictions use historical patterns, not live loop detectors."
        )

    thresholds = {
        "low_max": int(low_max),
        "moderate_max": int(mod_max),
        "high_max": int(high_max),
    }
    return page, thresholds


def render_home_page(
    raw_df: pd.DataFrame,
    analytics_df: pd.DataFrame,
    peak_info: dict,
    eval_artifacts: dict,
) -> None:
    """Render Home overview page."""
    best_name = eval_artifacts["best_model_name"]
    best_metrics = eval_artifacts["best_model_metrics"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Corridor Records",
            f"{len(raw_df):,}",
            f"{len(analytics_df):,} unique hourly logs",
            "guide",
        )
    with c2:
        render_kpi_card(
            "Average Corridor Flow",
            f"{analytics_df['traffic_volume'].mean():,.0f} veh/h",
            f"Median: {analytics_df['traffic_volume'].median():,.0f} veh/h",
            "highway",
        )
    with c3:
        render_kpi_card(
            "Max Recorded Surge",
            f"{analytics_df['traffic_volume'].max():,.0f} veh/h",
            f"Peak Hour Avg: {peak_info['overall_peak_hour']:02d}:00",
            "warning",
        )
    with c4:
        render_kpi_card(
            "Active Forecast Engine",
            best_name.replace(" Regressor", ""),
            f"RMSE: {best_metrics['RMSE']:.2f} | R²: {best_metrics['R2']:.4f}",
            "priority",
        )

    render_road_divider()
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown(
            """
            <div class="info-card" style="border-left: 5px solid #10B981;">
                <h3 style="margin-top:0; color:#38BDF8;">🛣️ Highway Corridor Control Overview</h3>
                <p style="color:#CBD5E1; line-height:1.6;">
                    <b>Smart Traffic AI</b> operates like an Intelligent Transportation System (ITS)
                    corridor monitor. Using the current hour, weather conditions, and the past three
                    hours of observed flow (<code>T-1h</code>, <code>T-2h</code>, <code>T-3h</code>),
                    it forecasts vehicle volume <b>one hour ahead (T+1h)</b> and drives dynamic
                    traffic signal alerts.
                </p>
                <p style="color:#94A3B8; margin-bottom:0;">
                    <b>Leak-Free Time-Series Pipeline:</b> Multi-weather duplicate timestamps are
                    deduplicated before lag creation, missing-hour gaps are filtered, and models are
                    benchmarked on a strictly chronological 80/20 split.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            plot_hourly_traffic_profile(analytics_df, peak_info),
            use_container_width=True,
        )

    with right:
        st.markdown(
            f"""
            <div class="info-card" style="border-left: 5px solid #FACC15;">
                <h3 style="margin-top:0; color:#FACC15;">⚠️ Detected Corridor Peaks</h3>
                <ul style="color:#CBD5E1; line-height:1.85; padding-left:1.2rem;">
                    <li><b>Morning Rush Peak:</b> {peak_info['morning_peak_hour']:02d}:00
                        ({peak_info['morning_peak_volume']:,.0f} avg veh/h)</li>
                    <li><b>Evening Rush Peak:</b> {peak_info['evening_peak_hour']:02d}:00
                        ({peak_info['evening_peak_volume']:,.0f} avg veh/h)</li>
                    <li><b>Free-Flow Minimum:</b> {peak_info['lowest_hour']:02d}:00
                        ({peak_info['lowest_volume']:,.0f} avg veh/h)</li>
                    <li><b>Training Window:</b> {eval_artifacts['split_info']['train_start'][:10]}
                        to {eval_artifacts['split_info']['train_end'][:10]}</li>
                    <li><b>Evaluation Window:</b> {eval_artifacts['split_info']['test_start'][:10]}
                        to {eval_artifacts['split_info']['test_end'][:10]}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        metrics_df = pd.DataFrame(eval_artifacts["metrics"])
        st.markdown("#### Model Benchmark Snapshot (Test Set)")
        st.dataframe(
            metrics_df[["Model", "MAE", "RMSE", "R2"]],
            use_container_width=True,
            hide_index=True,
        )
        st.info(
            "Notice: Forecasts are computed from historical 2012–2018 UCI traffic patterns "
            "and are not connected to live roadside loop detectors."
        )


def _render_traffic_signal_post(active_category: str) -> str:
    """Build a 4-lamp vertical traffic signal mast highlighting the predicted state."""
    lamps = [
        ("Severe Traffic", "#EF4444"),
        ("High Traffic", "#F97316"),
        ("Moderate Traffic", "#FACC15"),
        ("Low Traffic", "#10B981"),
    ]
    lens_html = []
    for cat, color in lamps:
        if cat == active_category:
            style = f"background:{color}; box-shadow: 0 0 18px {color}, 0 0 6px #FFFFFF;"
        else:
            style = f"background:{color}22; opacity:0.35;"
        lens_html.append(f'<div class="signal-lens" style="{style}"></div>')
    return '<div class="signal-post-box">' + "".join(lens_html) + "</div>"


def render_prediction_page(
    prediction_artifacts: dict, thresholds: dict[str, int]
) -> None:
    """Render One-Hour-Ahead Traffic Prediction module with Variable Message Sign output."""
    st.subheader("🚦 One-Hour-Ahead Traffic Signal & Volume Forecast (T + 1 Hour)")
    st.caption(
        "Enter the reference date/time (T), roadside weather readings, and the previous 3 hours "
        "of traffic volume to compute the next-hour Variable Message Sign (VMS) forecast."
    )

    with st.form("traffic_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**1. Reference Date & Time (T)**")
            pred_date = st.date_input("Date", value=datetime(2018, 9, 14).date())
            pred_time = st.time_input("Reference Hour (T)", value=time(16, 0))
            is_holiday = st.checkbox("Public Holiday", value=False)

        with col2:
            st.markdown("**2. Roadside Weather Conditions at T**")
            weather_main = st.selectbox("Weather Condition", options=WEATHER_CATEGORIES, index=1)
            temp_celsius = st.number_input(
                "Temperature (°C)",
                min_value=-50.0,
                max_value=60.0,
                value=18.0,
                step=0.5,
                help="Converted internally to Kelvin (K) to match the UCI training data.",
            )
            rain_1h = st.number_input(
                "Rainfall in last 1h (mm/h)", min_value=0.0, max_value=200.0, value=0.0, step=0.5
            )
            snow_1h = st.number_input(
                "Snowfall in last 1h (mm/h)", min_value=0.0, max_value=100.0, value=0.0, step=0.5
            )
            clouds_all = st.slider("Cloud Coverage (%)", min_value=0, max_value=100, value=40)

        with col3:
            st.markdown("**3. Upstream Lag Flow (vehicles/hour)**")
            lag_1h = st.number_input(
                "Previous 1-Hour Traffic (T-1h)",
                min_value=0,
                max_value=15000,
                value=4800,
                step=50,
            )
            lag_2h = st.number_input(
                "Previous 2-Hour Traffic (T-2h)",
                min_value=0,
                max_value=15000,
                value=4450,
                step=50,
            )
            lag_3h = st.number_input(
                "Previous 3-Hour Traffic (T-3h)",
                min_value=0,
                max_value=15000,
                value=4100,
                step=50,
            )
            st.caption(f"Converted Temperature: {temp_celsius + 273.15:.2f} K")

        submitted = st.form_submit_button("🚦 Predict Traffic", use_container_width=True, type="primary")

    if submitted:
        ref_dt = datetime.combine(pred_date, pred_time)
        try:
            result = predict_next_hour_traffic(
                prediction_datetime=ref_dt,
                temp_celsius=float(temp_celsius),
                rain_1h=float(rain_1h),
                snow_1h=float(snow_1h),
                clouds_all=float(clouds_all),
                weather_main=weather_main,
                lag_1h=float(lag_1h),
                lag_2h=float(lag_2h),
                lag_3h=float(lag_3h),
                is_holiday=is_holiday,
                thresholds=thresholds,
                artifacts=prediction_artifacts,
            )
        except ValueError as err:
            st.error(f"Invalid input: {err}")
            return

        intensity = result["intensity"]
        render_road_divider()
        sig_col, vms_col, table_col = st.columns([0.32, 1.45, 1.0])

        with sig_col:
            st.markdown(_render_traffic_signal_post(intensity["category"]), unsafe_allow_html=True)

        with vms_col:
            st.markdown(
                f'<div class="vms-board" style="border-color:{intensity["color"]};">'
                f'<span class="traffic-pill" style="background:{intensity["color"]}22; color:{intensity["color"]}; border: 1px solid {intensity["color"]};">'
                f'{intensity["badge"]} &bull; {intensity["category"].upper()}'
                f'</span>'
                f'<h2 style="margin:0.75rem 0 0.25rem 0; font-size:2.6rem; color:{intensity["color"]}; font-family:monospace;">'
                f'{result["predicted_volume_int"]:,} <span style="font-size:1.05rem; color:#94A3B8;">VEH / HR</span>'
                f'</h2>'
                f'<p style="color:#38BDF8; font-weight:600; margin-bottom:0.7rem;">'
                f'Forecast Horizon: {result["horizon"]} &nbsp;|&nbsp; '
                f'{result["reference_time"]} &rarr; {result["target_time"]}'
                f'</p>'
                f'<p style="color:#E2E8F0; font-size:0.98rem; line-height:1.55; margin-bottom:0.65rem;">'
                f'{intensity["message"]}'
                f'</p>'
                f'<p style="color:#94A3B8; font-size:0.82rem; margin-bottom:0;">'
                f'Forecast Engine: <b>{result["model_used"]}</b>'
                f'</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with table_col:
            st.markdown("**Selected Roadside Conditions**")
            summary_df = pd.DataFrame(
                [{"Parameter": k, "Value": str(v)} for k, v in result["inputs_summary"].items()]
            )
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

        st.warning(
            "Disclaimer: This forecast is generated from historical traffic patterns (2012–2018) "
            "and is NOT a live traffic observation. " + PROTOTYPE_THRESHOLD_DISCLAIMER
        )


def render_weather_analysis_page(
    analytics_df: pd.DataFrame,
    prediction_artifacts: dict,
    thresholds: dict[str, int],
) -> None:
    """Render Weather-Aware Forecasting and Historical Weather Impact page."""
    st.subheader("🌦️ Weather Advisory & Scenario Forecasting")
    st.caption(
        "Compare how the trained ML model responds across Clear, Rainy, Heavy Rainfall, and Snowy "
        "roadway advisories while holding time and upstream traffic history constant."
    )

    with st.expander("Configure Baseline Time & Historical Traffic Inputs", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            scen_date = st.date_input("Scenario Date", value=datetime(2018, 9, 14).date(), key="w_date")
            scen_time = st.time_input("Reference Hour (T)", value=time(16, 0), key="w_time")
        with c2:
            base_temp = st.number_input("Baseline Clear Temp (°C)", -30.0, 45.0, 18.0, 0.5)
            scen_holiday = st.checkbox("Public Holiday", value=False, key="w_hol")
        with c3:
            w_lag1 = st.number_input("Lag T-1h (veh/h)", 0, 15000, 4500, 50, key="w_l1")
            w_lag2 = st.number_input("Lag T-2h (veh/h)", 0, 15000, 4200, 50, key="w_l2")
        with c4:
            w_lag3 = st.number_input("Lag T-3h (veh/h)", 0, 15000, 3900, 50, key="w_l3")

    ref_dt = datetime.combine(scen_date, scen_time)
    scenario_df = compare_weather_scenarios(
        prediction_datetime=ref_dt,
        lag_1h=float(w_lag1),
        lag_2h=float(w_lag2),
        lag_3h=float(w_lag3),
        is_holiday=scen_holiday,
        base_temp_celsius=float(base_temp),
        thresholds=thresholds,
        artifacts=prediction_artifacts,
    )

    st.plotly_chart(
        plot_weather_scenario_comparison(scenario_df),
        use_container_width=True,
    )

    st.markdown("#### Weather Advisory Scenario Breakdown")
    display_cols = [
        "Scenario",
        "Weather",
        "Temp (°C)",
        "Rain (mm/h)",
        "Snow (mm/h)",
        "Clouds (%)",
        "Predicted Volume",
        "Traffic Intensity",
    ]
    st.dataframe(scenario_df[display_cols], use_container_width=True, hide_index=True)

    st.info(
        "Interpretation Note: Differences across scenarios reflect statistical associations learned "
        "from historical observations. Model sensitivity does NOT prove that weather directly caused "
        "a traffic change independently of seasonal or time-of-day factors."
    )

    render_road_divider()
    st.plotly_chart(plot_weather_vs_traffic(analytics_df), use_container_width=True)


def render_peak_hour_page(analytics_df: pd.DataFrame, peak_info: dict) -> None:
    """Render Peak-Hour & Temporal Traffic Analysis page."""
    st.subheader("📈 Peak-Hour & Rush-Corridor Traffic Analysis")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Morning Rush Peak",
            f"{peak_info['morning_peak_hour']:02d}:00",
            f"Avg: {peak_info['morning_peak_volume']:,.0f} veh/h",
            "warning",
        )
    with c2:
        render_kpi_card(
            "Evening Rush Peak",
            f"{peak_info['evening_peak_hour']:02d}:00",
            f"Avg: {peak_info['evening_peak_volume']:,.0f} veh/h",
            "priority",
        )
    with c3:
        render_kpi_card(
            "Maximum Corridor Hour",
            f"{peak_info['overall_peak_hour']:02d}:00",
            f"Avg: {peak_info['overall_peak_volume']:,.0f} veh/h",
            "guide",
        )
    with c4:
        render_kpi_card(
            "Free-Flow Hour",
            f"{peak_info['lowest_hour']:02d}:00",
            f"Avg: {peak_info['lowest_volume']:,.0f} veh/h",
            "highway",
        )

    render_road_divider()
    m_hours = ", ".join(f"{h:02d}:00" for h in peak_info["morning_window_hours"])
    e_hours = ", ".join(f"{h:02d}:00" for h in peak_info["evening_window_hours"])
    st.success(
        f"**Automatically Detected Peak Windows (≥85% of window peak):** "
        f"Morning Peak Window: **{m_hours}** | Evening Peak Window: **{e_hours}**"
    )

    st.plotly_chart(
        plot_hourly_traffic_profile(analytics_df, peak_info),
        use_container_width=True,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(plot_daily_traffic_bar(analytics_df), use_container_width=True)
    with col_right:
        st.plotly_chart(plot_weekday_vs_weekend(analytics_df), use_container_width=True)

    st.plotly_chart(plot_monthly_traffic_trend(analytics_df), use_container_width=True)


def render_model_comparison_page(eval_artifacts: dict) -> None:
    """Render ML Model Comparison & Diagnostics page."""
    st.subheader("🤖 Machine Learning Model Comparison & Diagnostics")

    metrics_df = pd.DataFrame(eval_artifacts["metrics"]).sort_values("RMSE")
    best_name = eval_artifacts["best_model_name"]
    split_info = eval_artifacts["split_info"]

    st.success(
        f"**Automatically Selected Best Model (Lowest Test RMSE):** **{best_name}** "
        f"(RMSE: **{eval_artifacts['best_model_metrics']['RMSE']:.2f}**, "
        f"MAE: **{eval_artifacts['best_model_metrics']['MAE']:.2f}**, "
        f"R²: **{eval_artifacts['best_model_metrics']['R2']:.4f}**)"
    )
    st.caption(
        f"Chronological Evaluation Split — Train: {split_info['train_rows']:,} rows "
        f"({split_info['train_start'][:10]} to {split_info['train_end'][:10]}) | "
        f"Test: {split_info['test_rows']:,} rows "
        f"({split_info['test_start'][:10]} to {split_info['test_end'][:10]})"
    )

    st.markdown("#### Test-Set Performance Comparison Table")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.plotly_chart(
            plot_model_metric_comparison(
                metrics_df, "MAE", "MAE Comparison (Lower is Better)", TRAFFIC_YELLOW
            ),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            plot_model_metric_comparison(
                metrics_df, "RMSE", "RMSE Comparison (Lower is Better)", TRAFFIC_ORANGE
            ),
            use_container_width=True,
        )
    with c3:
        st.plotly_chart(
            plot_model_metric_comparison(
                metrics_df, "R2", "R² Score Comparison (Higher is Better)", TRAFFIC_GREEN
            ),
            use_container_width=True,
        )

    render_road_divider()
    selected_model = st.selectbox(
        "Inspect Diagnostic Plots for Model:",
        options=[m["Model"] for m in eval_artifacts["metrics"]],
        index=[m["Model"] for m in eval_artifacts["metrics"]].index(best_name),
    )
    y_test = np.asarray(eval_artifacts["y_test"], dtype=float)
    y_pred = np.asarray(eval_artifacts["test_predictions"][selected_model], dtype=float)

    diag_left, diag_right = st.columns(2)
    with diag_left:
        st.plotly_chart(
            plot_actual_vs_predicted(y_test, y_pred, selected_model),
            use_container_width=True,
        )
    with diag_right:
        st.plotly_chart(
            plot_residuals(y_test, y_pred, selected_model),
            use_container_width=True,
        )

    render_road_divider()
    importance_records = eval_artifacts.get("rf_feature_importance", [])
    if importance_records:
        imp_df = pd.DataFrame(importance_records)
        st.plotly_chart(plot_feature_importance(imp_df), use_container_width=True)

    with st.expander("📖 Plain-Language Interpretation of Model Results", expanded=True):
        st.markdown(
            """
            - **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual
              hourly vehicle counts. Lower values mean closer hour-ahead estimates.
            - **RMSE (Root Mean Squared Error):** Penalizes large prediction errors more heavily than MAE.
              It is the primary selection criterion in this system.
            - **R² Score (Coefficient of Determination):** Measures how much of the variation in next-hour
              traffic volume is explained by the model (1.0 is a perfect fit).
            - **Why Tree Ensembles Outperform Linear Regression:** Highway traffic follows strongly
              nonlinear daily cycles (morning/evening rush hours, weekend shifts) and interacts closely
              with recent 1-hour momentum (`T-1h`). Random Forest captures these nonlinear interactions
              far better than a single straight-line equation.
            """
        )


def render_dataset_insights_page(
    raw_df: pd.DataFrame,
    analytics_df: pd.DataFrame,
    quality_stats: dict,
    thresholds: dict[str, int],
) -> None:
    """Render Dataset Insights & EDA page."""
    st.subheader("🗂️ Corridor Dataset Insights & Quality Audit")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Raw CSV Records", f"{quality_stats['total_rows']:,}", "9 columns", "guide")
    with c2:
        render_kpi_card(
            "Unique Hourly Logs",
            f"{len(analytics_df):,}",
            f"{quality_stats['duplicate_timestamps']:,} multi-weather overlaps resolved",
            "highway",
        )
    with c3:
        render_kpi_card(
            "Exact Row Duplicates",
            f"{quality_stats['exact_duplicates']:,}",
            "Removed during cleaning",
            "warning",
        )
    with c4:
        anomalies = quality_stats["zero_kelvin_temp_anomalies"] + quality_stats["extreme_rain_anomalies"]
        render_kpi_card(
            "Sensor Glitches Flagged",
            f"{anomalies:,}",
            f"{quality_stats['zero_kelvin_temp_anomalies']} zero-K temps, {quality_stats['extreme_rain_anomalies']} rain spike",
            "priority",
        )

    render_road_divider()
    preview_rows = st.slider("Preview rows from raw dataset:", 5, 50, 10)
    st.dataframe(raw_df.head(preview_rows), use_container_width=True)

    col_info, col_missing = st.columns(2)
    with col_info:
        st.markdown("#### Column Information")
        col_df = pd.DataFrame(
            {
                "Column": raw_df.columns,
                "Data Type": [str(dt) for dt in raw_df.dtypes],
                "Non-Null Count": [int(raw_df[c].notna().sum()) for c in raw_df.columns],
                "Unique Values": [int(raw_df[c].nunique(dropna=True)) for c in raw_df.columns],
            }
        )
        st.dataframe(col_df, use_container_width=True, hide_index=True)

    with col_missing:
        st.markdown("#### Missing-Value Analysis (Raw CSV)")
        missing_df = pd.DataFrame(
            [
                {
                    "Column": col,
                    "Missing Count": int(cnt),
                    "Missing (%)": round(100.0 * cnt / len(raw_df), 2),
                }
                for col, cnt in quality_stats["missing_values"].items()
            ]
        )
        st.dataframe(missing_df, use_container_width=True, hide_index=True)
        st.caption(
            "Note: Pandas parses the literal string 'None' in the `holiday` column as NaN. "
            "Preprocessing restores these to 'None' (non-holiday) and imputes flagged sensor "
            "anomalies using training-set medians."
        )

    st.plotly_chart(
        plot_traffic_distribution(analytics_df, thresholds),
        use_container_width=True,
    )
    st.plotly_chart(plot_correlation_heatmap(analytics_df), use_container_width=True)


def render_about_page() -> None:
    """Render About Project documentation page."""
    st.subheader("ℹ️ About Smart Traffic AI")

    sections = [
        (
            "Problem Statement",
            "Urban highway corridors experience severe recurring and weather-sensitive congestion. "
            "Static timetables cannot anticipate sudden volume surges one hour ahead. This project "
            "develops a machine learning system that forecasts next-hour traffic volume (T+1h) from "
            "historical traffic momentum, calendar context, and weather observations.",
        ),
        (
            "Project Objectives",
            "1. Ingest and clean the UCI Metro Interstate Traffic Volume dataset (48,204 records).\n"
            "2. Engineer leak-free lag features (T-1h, T-2h, T-3h) and calendar/weather predictors.\n"
            "3. Train and compare Linear Regression, Decision Tree, and Random Forest Regressors "
            "using a strict chronological split.\n"
            "4. Automatically select the lowest-RMSE model and map predictions into configurable "
            "traffic intensity bands.\n"
            "5. Deliver an interactive, transportation-grade Streamlit analytics and prediction dashboard.",
        ),
        (
            "Proposed Methodology",
            "Raw records are sorted chronologically, deduplicated by hourly timestamp, and checked for "
            "consecutive 1-hour spacing across T-3h through T+1h so no missing-hour gap corrupts lags "
            "or targets. An 80/20 chronological split separates 2012–2017 training data from 2017–2018 "
            "test data. Median imputation, standard scaling, and one-hot encoding are fitted strictly on "
            "training data via Scikit-learn ColumnTransformer.",
        ),
        (
            "Algorithms & Technology Stack",
            "- **Algorithms:** Linear Regression (baseline), Decision Tree Regressor, Random Forest Regressor (primary).\n"
            "- **Stack:** Python 3.11, Pandas, NumPy, Scikit-learn, Joblib, Plotly, Matplotlib/Seaborn, Streamlit.",
        ),
        (
            "Limitations",
            "- Predictions reflect historical patterns from I-94 westbound traffic in Minnesota (2012–2018), "
            "not real-time loop-detector feeds.\n"
            "- Traffic intensity thresholds (Low/Moderate/High/Severe) are illustrative prototype values "
            "and must be calibrated to local road capacity.\n"
            "- Unscheduled incidents (accidents, roadwork) are not captured in weather/calendar features.",
        ),
        (
            "Future Enhancements",
            "- Integration with live DOT traffic APIs and real-time weather feeds.\n"
            "- Multi-horizon forecasting (T+1h, T+3h, T+6h) and gradient boosting / LSTM benchmarks.\n"
            "- Road-segment capacity calibration and automated anomaly alerting.",
        ),
    ]

    for title, body in sections:
        with st.container():
            st.markdown(f"#### {title}")
            st.markdown(body)


def main() -> None:
    """Main Streamlit application entrypoint."""
    render_header()
    page, thresholds = render_sidebar()

    try:
        raw_df, analytics_df, quality_stats, peak_info = get_cached_datasets()
        eval_artifacts, prediction_artifacts = get_cached_models()
    except Exception as exc:
        st.error(f"Application initialization error: {exc}")
        st.stop()

    if page == "Home":
        render_home_page(raw_df, analytics_df, peak_info, eval_artifacts)
    elif page == "Traffic Prediction":
        render_prediction_page(prediction_artifacts, thresholds)
    elif page == "Weather Analysis":
        render_weather_analysis_page(analytics_df, prediction_artifacts, thresholds)
    elif page == "Peak Hour Analysis":
        render_peak_hour_page(analytics_df, peak_info)
    elif page == "Model Comparison":
        render_model_comparison_page(eval_artifacts)
    elif page == "Dataset Insights":
        render_dataset_insights_page(raw_df, analytics_df, quality_stats, thresholds)
    elif page == "About Project":
        render_about_page()


if __name__ == "__main__":
    main()
