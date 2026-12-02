"""
Battery State of Health (SOH) Inference and Diagnostics Engine.
Provides real-time regression inference, health condition classification,
advisory recommendations, and prediction logging to SQLite.
"""

import os
import uuid
import joblib
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple

from src.battery_features import engineer_battery_features
from src.database import log_battery_prediction

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "battery_model")
MODEL_PATH = os.path.join(MODEL_DIR, "best_battery_model.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "battery_scaler.joblib")
META_PATH = os.path.join(MODEL_DIR, "battery_model_meta.json")


def is_battery_model_trained() -> bool:
    """Checks if a trained battery model is available."""
    return os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(META_PATH)


def load_battery_model():
    """Loads the trained battery model, scaler, and metadata."""
    if not is_battery_model_trained():
        raise FileNotFoundError(
            "Trained battery model not found. Please train a model via the Battery Health or Model Performance page."
        )
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(META_PATH, "r") as f:
        meta = json.load(f)
    return model, scaler, meta


def classify_battery_condition(soh: float) -> Tuple[str, str, str]:
    """
    Classifies battery condition based on standard EV warranty and retirement thresholds:
    - Good: SOH >= 80% (primary automotive EV usage)
    - Moderate: 70% <= SOH < 80% (suitable for secondary stationary energy storage)
    - Poor: SOH < 70% (degraded, cell retirement / replacement required)
    Returns (condition_category, badge_color, advisory_text).
    """
    if soh >= 80.0:
        return (
            "Good (Healthy)",
            "#28a745",
            "Optimal condition. SOH is ≥80%. The battery is within healthy automotive operating limits."
        )
    elif soh >= 70.0:
        return (
            "Moderate (Warning)",
            "#ffc107",
            "Moderate degradation. SOH is between 70% and 80%. Recommended for second-life stationary storage."
        )
    else:
        return (
            "Poor (Degraded)",
            "#dc3545",
            "Degraded condition. SOH is below 70%. The battery has reached end-of-life and requires replacement."
        )


def predict_battery_soh(
    cycle_number: int,
    voltage_measured: float,
    current_measured: float,
    temperature_measured: float,
    discharge_duration: float,
    battery_id: str = "Cell_Manual",
    actual_soh: Optional[float] = None
) -> Dict[str, Any]:
    """
    Predicts battery State of Health (SOH %) for input parameters and logs result into SQLite.
    """
    model, scaler, meta = load_battery_model()
    feature_names = meta.get("feature_names", [])

    # Create single-row DataFrame
    input_dict = {
        'cycle_number': cycle_number,
        'voltage_measured': voltage_measured,
        'current_measured': current_measured,
        'temperature_measured': temperature_measured,
        'discharge_duration': discharge_duration
    }
    input_df = pd.DataFrame([input_dict])
    enriched_df = engineer_battery_features(input_df)

    # Align features exactly with trained model
    X_input = enriched_df[feature_names]
    X_scaled = scaler.transform(X_input)

    pred_raw = model.predict(X_scaled)[0]
    predicted_soh = round(float(np.clip(pred_raw, 0.0, 110.0)), 2)

    condition, color, advisory = classify_battery_condition(predicted_soh)

    prediction_id = f"BAT-{uuid.uuid4().hex[:8].upper()}"

    # Log to SQLite
    log_battery_prediction(
        prediction_id=prediction_id,
        battery_id=battery_id,
        cycle_number=cycle_number,
        voltage_measured=voltage_measured,
        current_measured=current_measured,
        temperature_measured=temperature_measured,
        charge_duration=3600.0,
        discharge_duration=discharge_duration,
        predicted_soh=predicted_soh,
        actual_soh=actual_soh,
        condition_category=condition,
        model_used=meta.get("best_model_name", "Best Battery Model")
    )

    error = round(abs(actual_soh - predicted_soh), 2) if actual_soh is not None else None

    return {
        "prediction_id": prediction_id,
        "battery_id": battery_id,
        "cycle_number": cycle_number,
        "predicted_soh": predicted_soh,
        "actual_soh": actual_soh,
        "error": error,
        "condition": condition,
        "badge_color": color,
        "advisory": advisory,
        "model_name": meta.get("best_model_name"),
        "rmse": meta.get("rmse"),
        "r2": meta.get("r2")
    }
