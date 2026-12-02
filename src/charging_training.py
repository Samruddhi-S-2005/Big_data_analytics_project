"""
EV Charging Demand Model Training and Evaluation Pipeline.
Trains Linear Regression, Random Forest, and XGBoost/GradientBoosting Regressors.
Computes MAE, RMSE, and R2 on chronological holdout sets, persists the best model,
and registers performance logs into SQLite.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.charging_features import prepare_charging_train_test
from src.database import register_model

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "charging_model")


def train_charging_models(
    df: pd.DataFrame,
    target_col: str = "total_energy_kwh"
) -> Dict[str, Any]:
    """
    Trains multiple time-series regression models for EV charging demand,
    evaluates generalization on future holdout records, and saves the champion model.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test, feature_names, scaler = prepare_charging_train_test(
        df, target_col=target_col, test_size=0.2
    )

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    candidate_models = {
        "Linear Regression (Baseline)": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
        "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.08, random_state=42)
    }

    if HAS_XGB:
        candidate_models["XGBoost Regressor"] = XGBRegressor(
            n_estimators=120, max_depth=6, learning_rate=0.08, random_state=42, n_jobs=-1
        )

    results = []
    trained_objects = {}
    predictions_map = {}

    for name, model in candidate_models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        # Charging demand cannot be negative
        y_pred = np.clip(y_pred, 0.0, None)

        mae = float(mean_absolute_error(y_test, y_pred))
        mse = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, y_pred))

        metrics = {
            "model_name": name,
            "algorithm": type(model).__name__,
            "mae": round(mae, 4),
            "mse": round(mse, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
            "train_samples": len(X_train),
            "test_samples": len(X_test)
        }
        results.append(metrics)
        trained_objects[name] = model
        predictions_map[name] = y_pred

    # Champion model selection
    best_candidate = max(results, key=lambda r: (r['r2'], -r['rmse']))
    best_name = best_candidate['model_name']
    best_model = trained_objects[best_name]

    # Save artifacts
    best_model_path = os.path.join(MODEL_DIR, "best_charging_model.joblib")
    scaler_path = os.path.join(MODEL_DIR, "charging_scaler.joblib")
    meta_path = os.path.join(MODEL_DIR, "charging_model_meta.json")

    joblib.dump(best_model, best_model_path)
    joblib.dump(scaler, scaler_path)

    # Feature importances
    feature_importances = {}
    if hasattr(best_model, "feature_importances_"):
        for fname, imp in zip(feature_names, best_model.feature_importances_):
            feature_importances[fname] = round(float(imp), 4)
    elif hasattr(best_model, "coef_"):
        for fname, imp in zip(feature_names, np.abs(best_model.coef_)):
            feature_importances[fname] = round(float(imp), 4)

    meta_info = {
        "best_model_name": best_name,
        "algorithm": best_candidate["algorithm"],
        "feature_names": feature_names,
        "target": target_col,
        "mae": best_candidate["mae"],
        "mse": best_candidate["mse"],
        "rmse": best_candidate["rmse"],
        "r2": best_candidate["r2"],
        "feature_importances": feature_importances
    }

    with open(meta_path, "w") as f:
        json.dump(meta_info, f, indent=2)

    # Register into SQLite
    for res in results:
        reg_path = best_model_path if res["model_name"] == best_name else ""
        register_model(
            module_type="charging",
            model_name=res["model_name"],
            algorithm=res["algorithm"],
            feature_names=feature_names,
            target_column=target_col,
            mae=res["mae"],
            mse=res["mse"],
            rmse=res["rmse"],
            r2=res["r2"],
            training_rows=len(X_train),
            model_path=reg_path,
            scaler_path=scaler_path,
            hyperparameters={"target": target_col}
        )

    comparison_df = pd.DataFrame({
        "actual_demand": y_test.values,
        "predicted_demand": np.round(predictions_map[best_name], 2),
        "error": np.round(np.abs(y_test.values - predictions_map[best_name]), 2)
    })
    if 'hour' in X_test.columns:
        comparison_df['hour'] = X_test['hour'].values

    return {
        "best_model_name": best_name,
        "best_metrics": best_candidate,
        "comparison_table": results,
        "feature_importances": feature_importances,
        "model_path": best_model_path,
        "scaler_path": scaler_path,
        "comparison_df": comparison_df.head(50).to_dict(orient="records")
    }
