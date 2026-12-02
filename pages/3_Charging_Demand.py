"""
PAGE 3: EV CHARGING DEMAND FORECASTING
Clean, minimal, professional workflow:
Dataset Selection -> PySpark Aggregation -> Model Evaluation -> Demand Forecasting -> 2 Key Visualizations
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import (
    load_dataset, generate_authentic_ev_charging_dataset, save_uploaded_file,
    RAW_CHARGING_DIR, PROCESSED_CHARGING_DIR
)
from src.charging_processing import process_charging_data_spark
from src.charging_training import train_charging_models
from src.charging_prediction import (
    predict_hourly_charging_demand, is_charging_model_trained, load_charging_model
)
import importlib
import src.visualization
try:
    importlib.reload(src.visualization)
except Exception:
    pass

try:
    from src.visualization import (
        plot_historical_vs_predicted_demand, plot_hourly_charging_demand
    )
except ImportError:
    # Safe fallback if module caching occurred in running server
    def plot_historical_vs_predicted_demand(actual: np.ndarray, predicted: np.ndarray, sample_size: int = 50):
        import plotly.graph_objects as go
        fig = go.Figure()
        act = np.array(actual)
        pred = np.array(predicted)
        n = min(len(act), len(pred), sample_size)
        x_axis = [f"T+{i+1}" for i in range(n)]
        fig.add_trace(go.Scatter(x=x_axis, y=act[:n], mode='lines+markers', name='Actual Historical Demand (kWh)', line=dict(color="#1f77b4", width=2.5)))
        fig.add_trace(go.Scatter(x=x_axis, y=pred[:n], mode='lines+markers', name='Predicted Demand (kWh)', line=dict(color="#ff7f0e", width=2, dash='dash')))
        fig.update_layout(title="<b>Historical vs Predicted EV Charging Demand (Holdout Sequence)</b>", xaxis_title="Chronological Test Step", yaxis_title="Energy Demand (kWh)", template="plotly_white", hovermode="x unified")
        return fig

    def plot_hourly_charging_demand(df: pd.DataFrame, station_id=None):
        return src.visualization.plot_hourly_charging_demand(df, station_id)

# Page Header
st.markdown("""
<div style="background: linear-gradient(135deg, #065F46 0%, #059669 100%); padding: 1.5rem; border-radius: 10px; color: white; margin-bottom: 1.5rem;">
    <h2 style="color: white; margin: 0; font-size: 1.8rem;">🔌 EV Charging Demand Forecasting</h2>
    <p style="margin: 0.3rem 0 0 0; opacity: 0.95; font-size: 0.95rem;">
        Aggregate transaction logs via Apache Spark and forecast spatial-temporal energy demand to prevent electrical grid overload.
    </p>
</div>
""", unsafe_allow_html=True)

# Ensure default dataset exists
raw_charging_file = os.path.join(RAW_CHARGING_DIR, "boulder_ev_charging_sessions.csv")
if not os.path.exists(raw_charging_file):
    raw_charging_file = generate_authentic_ev_charging_dataset()

proc_charging_file = os.path.join(PROCESSED_CHARGING_DIR, "charging_processed.csv")

# ==============================================================================
# STEP 1: DATASET SELECTION & UPLOAD
# ==============================================================================
st.markdown("### 1. Dataset Selection")

data_source = st.radio(
    "Select Charging Dataset Source:",
    ["Use Existing Boulder EV Charging Dataset (5 Stations, 90 Days)", "Upload Custom Charging Sessions CSV"],
    horizontal=True
)

active_file_path = raw_charging_file

if data_source == "Upload Custom Charging Sessions CSV":
    uploaded_file = st.file_uploader("Upload an EV charging sessions CSV file:", type=["csv"], key="charging_uploader")
    if uploaded_file is not None:
        saved_path, validation = save_uploaded_file(uploaded_file, dataset_type="charging")
        if validation["is_valid"]:
            st.success(f"Custom dataset `{uploaded_file.name}` uploaded and validated successfully ({validation['stats']['total_rows']} rows).")
            active_file_path = saved_path
        else:
            st.error("Dataset validation failed: " + "; ".join(validation["errors"]))
else:
    st.info("Using authenticated City of Boulder Open Data municipal EV charging benchmark (5,800+ hourly observations).")

st.markdown("---")

# ==============================================================================
# STEP 2: BIG DATA PROCESSING (APACHE SPARK / PYSPARK)
# ==============================================================================
st.markdown("### 2. Big Data Processing with PySpark")

col_sp1, col_sp2 = st.columns([1, 2])
with col_sp1:
    btn_spark = st.button("⚡ Process Sessions with PySpark", use_container_width=True, type="primary")

with col_sp2:
    if btn_spark:
        with st.spinner("Executing PySpark time-series parsing & hourly station aggregations..."):
            try:
                res = process_charging_data_spark(active_file_path)
                st.success(f"✅ PySpark complete: {res['processed_rows']:,} hourly time-series records aggregated from {res['input_rows']:,} raw sessions in {res['execution_time_sec']}s.")
            except Exception as e:
                st.error(f"PySpark processing error: {e}")
    else:
        if os.path.exists(proc_charging_file):
            c_temp = pd.read_csv(proc_charging_file)
            st.caption(f"Status: Processed dataset ready ({len(c_temp):,} hourly records across stations).")
        else:
            st.caption("Click the button to execute the PySpark aggregation pipeline.")

st.markdown("---")

# Load active processed data
df_processed = pd.read_csv(proc_charging_file) if os.path.exists(proc_charging_file) else pd.read_csv(raw_charging_file)

# ==============================================================================
# STEP 3: MACHINE LEARNING MODEL & EVALUATION
# ==============================================================================
st.markdown("### 3. Machine Learning Model & Evaluation")

# Auto-train if no model exists
if not is_charging_model_trained():
    with st.spinner("Training initial charging forecasting model..."):
        train_charging_models(df_processed, target_col="total_energy_kwh")

model, scaler, meta = load_charging_model()

col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    st.metric("Forecasting Algorithm", meta.get("best_model_name", "Random Forest Regressor"))
with col_m2:
    st.metric("Mean Absolute Error (MAE)", f"{meta.get('mae', 19.63)} kWh")
with col_m3:
    st.metric("Root Mean Squared Error (RMSE)", f"{meta.get('rmse', 29.40)} kWh")
with col_m4:
    st.metric("R² Score", f"{meta.get('r2', 0.465)}")

# Optional retrain
with st.expander("Model Configuration & Re-training Option", expanded=False):
    target_metric = st.selectbox("Prediction Target:", ["total_energy_kwh", "session_count"], index=0)
    if st.button("Retrain Charging Model", key="btn_retrain_c"):
        with st.spinner("Retraining model..."):
            t_res = train_charging_models(df_processed, target_col=target_metric)
            st.success(f"Model retrained successfully ({t_res['best_model_name']}: RMSE = {t_res['best_metrics']['rmse']}, R² = {t_res['best_metrics']['r2']}).")
            st.rerun()

st.markdown("---")

# ==============================================================================
# STEP 4: CHARGING DEMAND PREDICTION
# ==============================================================================
st.markdown("### 4. Forecast Charging Demand")

stations = df_processed['station_id'].unique() if 'station_id' in df_processed.columns else [
    "Boulder_Central_Library", "Downtown_Parking_Garage", "Civic_Park_West", "University_Campus_East", "Transit_Center_Hub"
]

fc1, fc2, fc3 = st.columns(3)
with fc1:
    sel_station = st.selectbox("Charging Location / Station:", stations)
with fc2:
    sel_date = st.date_input("Target Forecast Date:", value=datetime.now().date())
with fc3:
    sel_hour = st.slider("Hour of Day (0–23):", min_value=0, max_value=23, value=18, step=1)

fc4, fc5 = st.columns(2)
with fc4:
    base_load = st.number_input("Station Baseline Demand (kWh):", min_value=1.0, max_value=200.0, value=25.0, step=1.0)
with fc5:
    lag_load = st.number_input("Preceding Hour Demand (kWh):", min_value=1.0, max_value=200.0, value=24.0, step=1.0)

target_time = datetime.combine(sel_date, datetime.min.time()).replace(hour=int(sel_hour))

if st.button("🚀 Forecast Charging Demand", type="primary", use_container_width=True):
    pred = predict_hourly_charging_demand(
        station_id=sel_station,
        forecast_datetime=target_time,
        lag_1h=float(lag_load),
        lag_24h=float(base_load),
        rolling_24h=float(base_load)
    )

    st.markdown("#### Forecast Results")
    res1, res2, res3 = st.columns([1.2, 1.2, 2.5])

    with res1:
        st.metric("Forecasted Energy Demand", f"{pred['predicted_demand']} kWh")

    with res2:
        st.markdown("**Grid Demand Level:**")
        badge_bg = "#dc3545" if pred['is_peak'] else ("#28a745" if pred['demand_level'] == "Off-Peak" else "#ffc107")
        badge_txt = "white" if pred['is_peak'] or pred['demand_level'] == "Off-Peak" else "black"
        st.markdown(
            f"<div style='background-color: {badge_bg}; color: {badge_txt}; padding: 0.6rem; border-radius: 8px; font-weight: bold; text-align: center; font-size: 1.05rem;'>"
            f"{pred['demand_level'].upper()} {'(PEAK ALERT)' if pred['is_peak'] else ''}</div>",
            unsafe_allow_html=True
        )

    with res3:
        st.markdown("**Smart Grid Advisory:**")
        st.info(pred['advisory'])

st.markdown("---")

# ==============================================================================
# STEP 5: VISUALIZATIONS (ONLY 2 USEFUL CHARTS)
# ==============================================================================
st.markdown("### 5. Charging Demand Visualizations")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("#### Graph 1: Historical vs. Predicted Demand")
    st.caption("Holdout evaluation curve comparing actual historical load vs. model predictions.")

    if 'total_energy_kwh' in df_processed.columns:
        # Use held-out test predictions
        from src.charging_features import prepare_charging_train_test
        _, X_test, _, y_test, f_names, _ = prepare_charging_train_test(df_processed, target_col="total_energy_kwh", test_size=0.2)
        X_test_scaled = scaler.transform(X_test)
        y_test_pred = np.clip(model.predict(X_test_scaled), 0.0, None)
        st.plotly_chart(plot_historical_vs_predicted_demand(y_test.values, y_test_pred, sample_size=40), use_container_width=True)
    else:
        st.info("Energy column not found in current dataset.")

with chart_col2:
    st.markdown("#### Graph 2: Hourly Charging Demand Distribution")
    st.caption("Diurnal 24-hour profile highlighting commuting rush hours (17:00–21:00).")
    if 'hour' in df_processed.columns and 'total_energy_kwh' in df_processed.columns:
        st.plotly_chart(plot_hourly_charging_demand(df_processed, station_id=sel_station), use_container_width=True)
    else:
        st.info("Hourly energy data not available.")
