"""
Database management module for EV Intelligence Analytics.
Uses SQLite for persistent storage of datasets metadata, Spark processing logs,
model registry/evaluation metrics, and prediction histories.
"""

import sqlite3
import os
import json
from datetime import datetime
from typing import List, Dict, Any, Optional

DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database")
DB_PATH = os.path.join(DB_DIR, "ev_analytics.db")


def get_connection():
    """Create and return a database connection."""
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    """Initialize database tables with appropriate schemas."""
    conn = get_connection()
    cursor = conn.cursor()

    # 1. Uploaded datasets metadata
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS uploaded_datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_type TEXT NOT NULL,          -- 'battery' or 'charging'
            filename TEXT NOT NULL,
            file_path TEXT NOT NULL,
            row_count INTEGER DEFAULT 0,
            column_count INTEGER DEFAULT 0,
            column_names TEXT,                   -- JSON list
            upload_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'uploaded',      -- 'uploaded', 'processed', 'error'
            notes TEXT
        )
    """)

    # 2. PySpark processing history & metrics
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS spark_processing_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_type TEXT NOT NULL,          -- 'battery' or 'charging'
            input_file TEXT NOT NULL,
            output_file TEXT NOT NULL,
            input_rows INTEGER DEFAULT 0,
            processed_rows INTEGER DEFAULT 0,
            missing_handled INTEGER DEFAULT 0,
            duplicates_removed INTEGER DEFAULT 0,
            transformations_applied TEXT,        -- JSON summary
            schema_summary TEXT,                 -- JSON schema description
            execution_time_sec REAL DEFAULT 0.0,
            spark_mode TEXT DEFAULT 'local[*]',
            status TEXT DEFAULT 'SUCCESS',
            job_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 3. Model registry and evaluation metrics
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_registry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            module_type TEXT NOT NULL,           -- 'battery' or 'charging'
            model_name TEXT NOT NULL,
            algorithm TEXT NOT NULL,
            feature_names TEXT,                  -- JSON list
            target_column TEXT,
            mae REAL,
            mse REAL,
            rmse REAL,
            r2 REAL,
            training_rows INTEGER,
            model_path TEXT NOT NULL,
            scaler_path TEXT,
            hyperparameters TEXT,                -- JSON dict
            is_active INTEGER DEFAULT 1,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 4. Battery prediction history
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS battery_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id TEXT NOT NULL,
            battery_id TEXT DEFAULT 'Unknown',
            cycle_number INTEGER,
            voltage_measured REAL,
            current_measured REAL,
            temperature_measured REAL,
            charge_duration REAL,
            discharge_duration REAL,
            predicted_soh REAL NOT NULL,
            actual_soh REAL,
            condition_category TEXT NOT NULL,     -- 'Good (Healthy)', 'Moderate (Warning)', 'Critical (Degraded)'
            model_used TEXT,
            prediction_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 5. Charging demand prediction history
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS charging_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id TEXT NOT NULL,
            station_id TEXT,
            forecast_timestamp TEXT,             -- Date / Hour being forecasted
            hour INTEGER,
            day_of_week INTEGER,
            month INTEGER,
            is_weekend INTEGER,
            predicted_demand REAL NOT NULL,      -- kWh or Sessions
            actual_demand REAL,
            target_metric TEXT DEFAULT 'Energy (kWh)',
            is_peak INTEGER DEFAULT 0,
            model_used TEXT,
            prediction_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


def log_uploaded_dataset(dataset_type: str, filename: str, file_path: str,
                         row_count: int, column_count: int, column_names: list,
                         status: str = 'uploaded', notes: str = '') -> int:
    """Log an uploaded dataset record."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO uploaded_datasets (dataset_type, filename, file_path, row_count, column_count, column_names, status, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (dataset_type, filename, file_path, row_count, column_count, json.dumps(column_names), status, notes))
    dataset_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return dataset_id


def log_spark_job(dataset_type: str, input_file: str, output_file: str,
                  input_rows: int, processed_rows: int, missing_handled: int,
                  duplicates_removed: int, transformations: dict, schema_summary: dict,
                  execution_time: float, spark_mode: str = 'local[*]', status: str = 'SUCCESS') -> int:
    """Log a PySpark processing run."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO spark_processing_jobs (
            dataset_type, input_file, output_file, input_rows, processed_rows,
            missing_handled, duplicates_removed, transformations_applied,
            schema_summary, execution_time_sec, spark_mode, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        dataset_type, input_file, output_file, input_rows, processed_rows,
        missing_handled, duplicates_removed, json.dumps(transformations),
        json.dumps(schema_summary), execution_time, spark_mode, status
    ))
    job_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return job_id


def register_model(module_type: str, model_name: str, algorithm: str,
                   feature_names: list, target_column: str,
                   mae: float, mse: float, rmse: float, r2: float,
                   training_rows: int, model_path: str, scaler_path: Optional[str] = None,
                   hyperparameters: Optional[dict] = None) -> int:
    """Register a newly trained model in the database."""
    conn = get_connection()
    cursor = conn.cursor()
    # Deactivate existing active models for the same module_type if needed, or leave multiple models
    cursor.execute("""
        INSERT INTO model_registry (
            module_type, model_name, algorithm, feature_names, target_column,
            mae, mse, rmse, r2, training_rows, model_path, scaler_path,
            hyperparameters, is_active
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
    """, (
        module_type, model_name, algorithm, json.dumps(feature_names), target_column,
        mae, mse, rmse, r2, training_rows, model_path, scaler_path,
        json.dumps(hyperparameters or {})
    ))
    model_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return model_id


def log_battery_prediction(prediction_id: str, battery_id: str, cycle_number: int,
                           voltage_measured: float, current_measured: float,
                           temperature_measured: float, charge_duration: float,
                           discharge_duration: float, predicted_soh: float,
                           actual_soh: Optional[float], condition_category: str,
                           model_used: str = '') -> int:
    """Log a battery SOH prediction."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO battery_predictions (
            prediction_id, battery_id, cycle_number, voltage_measured,
            current_measured, temperature_measured, charge_duration,
            discharge_duration, predicted_soh, actual_soh, condition_category, model_used
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        prediction_id, battery_id, cycle_number, voltage_measured,
        current_measured, temperature_measured, charge_duration,
        discharge_duration, predicted_soh, actual_soh, condition_category, model_used
    ))
    row_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return row_id


def log_charging_prediction(prediction_id: str, station_id: str, forecast_timestamp: str,
                            hour: int, day_of_week: int, month: int, is_weekend: int,
                            predicted_demand: float, actual_demand: Optional[float],
                            target_metric: str, is_peak: int, model_used: str = '') -> int:
    """Log an EV charging demand prediction."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO charging_predictions (
            prediction_id, station_id, forecast_timestamp, hour, day_of_week,
            month, is_weekend, predicted_demand, actual_demand, target_metric,
            is_peak, model_used
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        prediction_id, station_id, forecast_timestamp, hour, day_of_week,
        month, is_weekend, predicted_demand, actual_demand, target_metric,
        is_peak, model_used
    ))
    row_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return row_id


def get_latest_models(module_type: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieve trained models from the registry."""
    conn = get_connection()
    cursor = conn.cursor()
    if module_type:
        cursor.execute("SELECT * FROM model_registry WHERE module_type = ? ORDER BY id DESC", (module_type,))
    else:
        cursor.execute("SELECT * FROM model_registry ORDER BY id DESC")
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_recent_battery_predictions(limit: int = 50) -> List[Dict[str, Any]]:
    """Fetch recent battery prediction logs."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM battery_predictions ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_recent_charging_predictions(limit: int = 50) -> List[Dict[str, Any]]:
    """Fetch recent charging prediction logs."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM charging_predictions ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_spark_processing_history(limit: int = 20) -> List[Dict[str, Any]]:
    """Fetch PySpark job histories."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM spark_processing_jobs ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_database_summary() -> Dict[str, int]:
    """Retrieve aggregate counts across all tables."""
    conn = get_connection()
    cursor = conn.cursor()
    summary = {}
    for table in ['uploaded_datasets', 'spark_processing_jobs', 'model_registry', 'battery_predictions', 'charging_predictions']:
        try:
            cursor.execute(f"SELECT COUNT(*) FROM {table}")
            summary[table] = cursor.fetchone()[0]
        except Exception:
            summary[table] = 0
    conn.close()
    return summary


# Auto-initialize when imported
init_database()
