"""
Battery Health Model Training and Evaluation Pipeline.
Trains Linear Regression (baseline), Random Forest Regressor, and XGBoost Regressor.
Computes MAE, MSE, RMSE, R2, saves the best model artifacts, and registers metrics in SQLite.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.battery_features import prepare_battery_train_test
from src.database import register_model

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "battery_model")


def train_battery_models(
    df: pd.DataFrame,
    split_strategy: str = "chronological"
) -> Dict[str, Any]:
    """
    Trains multiple regression models for battery SOH, evaluates them on unseen data,
    identifies the champion model, and serializes artifacts for deployment.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test, feature_names, scaler = prepare_battery_train_test(
        df, test_size=0.2, split_strategy=split_strategy
    )

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    candidate_models = {
        "Linear Regression (Baseline)": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    }

    if HAS_XGB:
        candidate_models["XGBoost Regressor"] = XGBRegressor(
            n_estimators=120, max_depth=6, learning_rate=0.08, random_state=42, n_jobs=-1
        )

    results = []
    trained_objects = {}
    predictions_map = {}

    for name, model in candidate_models.items():
        # Train
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        # SOH cannot physically be negative
        y_pred = np.clip(y_pred, 0.0, 110.0)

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

    # Identify best model: highest R2 with lowest RMSE
    best_candidate = max(results, key=lambda r: (r['r2'], -r['rmse']))
    best_name = best_candidate['model_name']
    best_model = trained_objects[best_name]

    # Save artifacts
    best_model_path = os.path.join(MODEL_DIR, "best_battery_model.joblib")
    scaler_path = os.path.join(MODEL_DIR, "battery_scaler.joblib")
    meta_path = os.path.join(MODEL_DIR, "battery_model_meta.json")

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
        "target": "soh",
        "mae": best_candidate["mae"],
        "mse": best_candidate["mse"],
        "rmse": best_candidate["rmse"],
        "r2": best_candidate["r2"],
        "feature_importances": feature_importances,
        "split_strategy": split_strategy
    }

    with open(meta_path, "w") as f:
        json.dump(meta_info, f, indent=2)

    # Register all models in database
    for res in results:
        m_obj = trained_objects[res["model_name"]]
        reg_path = best_model_path if res["model_name"] == best_name else ""
        register_model(
            module_type="battery",
            model_name=res["model_name"],
            algorithm=res["algorithm"],
            feature_names=feature_names,
            target_column="soh",
            mae=res["mae"],
            mse=res["mse"],
            rmse=res["rmse"],
            r2=res["r2"],
            training_rows=len(X_train),
            model_path=reg_path,
            scaler_path=scaler_path,
            hyperparameters={"split_strategy": split_strategy}
        )

    # Prepare actual vs predicted sample comparison dataframe for visualization
    comparison_df = pd.DataFrame({
        "actual_soh": y_test.values,
        "predicted_soh": np.round(predictions_map[best_name], 2),
        "error": np.round(np.abs(y_test.values - predictions_map[best_name]), 2)
    })
    if 'cycle_number' in X_test.columns:
        comparison_df['cycle_number'] = X_test['cycle_number'].values

    return {
        "best_model_name": best_name,
        "best_metrics": best_candidate,
        "comparison_table": results,
        "feature_importances": feature_importances,
        "model_path": best_model_path,
        "scaler_path": scaler_path,
        "comparison_df": comparison_df.head(50).to_dict(orient="records")
    }
