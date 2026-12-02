"""
EV Charging Demand Inference and Forecasting Engine.
Provides hourly demand forecasting, 24-hour profile projection, peak demand detection,
grid stress advisory, and prediction logging to SQLite.
"""

import os
import uuid
import joblib
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional

from src.charging_features import engineer_charging_features
from src.database import log_charging_prediction

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "charging_model")
MODEL_PATH = os.path.join(MODEL_DIR, "best_charging_model.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "charging_scaler.joblib")
META_PATH = os.path.join(MODEL_DIR, "charging_model_meta.json")


def is_charging_model_trained() -> bool:
    """Checks if a trained charging demand model is present."""
    return os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(META_PATH)


def load_charging_model():
    """Loads the trained model, scaler, and metadata."""
    if not is_charging_model_trained():
        raise FileNotFoundError(
            "Trained charging model not found. Please train a model via the Charging Demand or Model Performance page."
        )
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(META_PATH, "r") as f:
        meta = json.load(f)
    return model, scaler, meta


def predict_hourly_charging_demand(
    station_id: str,
    forecast_datetime: datetime,
    lag_1h: float = 20.0,
    lag_24h: float = 22.0,
    rolling_24h: float = 21.0,
    actual_demand: Optional[float] = None
) -> Dict[str, Any]:
    """
    Predicts single-hour charging demand for a specific station and time.
    """
    model, scaler, meta = load_charging_model()
    feature_names = meta.get("feature_names", [])
    target = meta.get("target", "total_energy_kwh")

    hour = forecast_datetime.hour
    day_of_week = forecast_datetime.isoweekday()  # 1 (Monday) to 7 (Sunday)
    month = forecast_datetime.month
    is_weekend = 1 if day_of_week in [6, 7] else 0

    input_df = pd.DataFrame([{
        'station_id': station_id,
        'hour': hour,
        'day_of_week': day_of_week,
        'month': month,
        'is_weekend': is_weekend
    }])

    enriched_df = engineer_charging_features(input_df, target_col=target)
    # Overwrite lags with explicit arguments
    enriched_df['lag_1h_demand'] = lag_1h
    enriched_df['lag_24h_demand'] = lag_24h
    enriched_df['rolling_mean_24h'] = rolling_24h

    X_input = enriched_df[feature_names]
    X_scaled = scaler.transform(X_input)

    pred_raw = model.predict(X_scaled)[0]
    predicted_demand = round(float(np.clip(pred_raw, 0.0, None)), 2)

    # Peak detection logic: demand > 1.25 * rolling baseline
    is_peak = 1 if predicted_demand > (rolling_24h * 1.25) or (17 <= hour <= 21 and predicted_demand > 15.0) else 0

    prediction_id = f"CHG-{uuid.uuid4().hex[:8].upper()}"

    # Log to SQLite
    log_charging_prediction(
        prediction_id=prediction_id,
        station_id=station_id,
        forecast_timestamp=forecast_datetime.strftime("%Y-%m-%d %H:00"),
        hour=hour,
        day_of_week=day_of_week,
        month=month,
        is_weekend=is_weekend,
        predicted_demand=predicted_demand,
        actual_demand=actual_demand,
        target_metric="Energy (kWh)" if "energy" in target else "Sessions",
        is_peak=is_peak,
        model_used=meta.get("best_model_name", "Best Charging Model")
    )

    error = round(abs(actual_demand - predicted_demand), 2) if actual_demand is not None else None

    # Advisory recommendation
    if is_peak:
        advisory = "HIGH DEMAND / PEAK PERIOD: High grid stress anticipated. Advise smart charging coordination, vehicle-to-grid (V2G) buffer discharge, or dynamic time-of-use (TOU) peak tariff rates."
        level = "Peak"
    elif predicted_demand > (rolling_24h * 0.8):
        advisory = "MODERATE DEMAND: Charging station operating at standard daytime capacity. Grid supply is balanced."
        level = "Normal"
    else:
        advisory = "OFF-PEAK DEMAND: Ideal window for renewable energy integration and scheduled commercial fleet fast charging."
        level = "Off-Peak"

    return {
        "prediction_id": prediction_id,
        "station_id": station_id,
        "forecast_time": forecast_datetime.strftime("%Y-%m-%d %H:00"),
        "hour": hour,
        "day_of_week": day_of_week,
        "is_weekend": bool(is_weekend),
        "predicted_demand": predicted_demand,
        "target_metric": target,
        "actual_demand": actual_demand,
        "error": error,
        "is_peak": bool(is_peak),
        "demand_level": level,
        "advisory": advisory,
        "model_name": meta.get("best_model_name"),
        "rmse": meta.get("rmse"),
        "r2": meta.get("r2")
    }


def forecast_24h_profile(
    station_id: str,
    start_date: datetime,
    baseline_energy: float = 20.0
) -> List[Dict[str, Any]]:
    """
    Projects an hourly demand curve for the next 24 consecutive hours.
    """
    forecasts = []
    current_lag = baseline_energy

    for h in range(24):
        target_time = start_date + timedelta(hours=h)
        pred = predict_hourly_charging_demand(
            station_id=station_id,
            forecast_datetime=target_time,
            lag_1h=current_lag,
            lag_24h=baseline_energy,
            rolling_24h=baseline_energy
        )
        current_lag = pred['predicted_demand']
        forecasts.append(pred)

    return forecasts
