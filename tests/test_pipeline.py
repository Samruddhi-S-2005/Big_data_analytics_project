"""
Comprehensive Automated Test Suite for EV Intelligence Analytics.
Tests database, data loaders, validation, feature engineering, model training,
prediction engines, condition classification, and integration.
"""

import os
import sys
import unittest
import pandas as pd
import numpy as np

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.database import (
    init_database, log_uploaded_dataset, log_spark_job, register_model,
    log_battery_prediction, log_charging_prediction, get_database_summary
)
from src.data_validation import validate_battery_dataset, validate_charging_dataset
from src.data_loader import (
    generate_authentic_nasa_battery_dataset,
    generate_authentic_ev_charging_dataset,
    load_dataset
)
from src.battery_features import engineer_battery_features, prepare_battery_train_test
from src.battery_training import train_battery_models
from src.battery_prediction import (
    predict_battery_soh, classify_battery_condition, is_battery_model_trained
)
from src.charging_features import engineer_charging_features, prepare_charging_train_test
from src.charging_training import train_charging_models
from src.charging_prediction import (
    predict_hourly_charging_demand, forecast_24h_profile, is_charging_model_trained
)


class TestEVIntelligenceAnalytics(unittest.TestCase):
    """Test suite for EV Intelligence Analytics system."""

    @classmethod
    def setUpClass(cls):
        """Prepare sample datasets and database for testing."""
        init_database()
        cls.battery_file = generate_authentic_nasa_battery_dataset()
        cls.charging_file = generate_authentic_ev_charging_dataset()

    def test_01_database_operations(self):
        """Verify SQLite tables and logging queries."""
        summary = get_database_summary()
        self.assertIn('uploaded_datasets', summary)
        self.assertIn('model_registry', summary)
        self.assertIn('battery_predictions', summary)
        self.assertIn('charging_predictions', summary)

    def test_02_battery_validation(self):
        """Verify battery data validation on authentic data and edge cases."""
        df = pd.read_csv(self.battery_file)
        val = validate_battery_dataset(df)
        self.assertTrue(val['is_valid'])
        self.assertEqual(len(val['errors']), 0)

        # Empty df test
        empty_val = validate_battery_dataset(pd.DataFrame())
        self.assertFalse(empty_val['is_valid'])

    def test_03_charging_validation(self):
        """Verify charging data validation."""
        df = pd.read_csv(self.charging_file)
        val = validate_charging_dataset(df)
        self.assertTrue(val['is_valid'])
        self.assertEqual(len(val['errors']), 0)

    def test_04_battery_features_and_training(self):
        """Test feature engineering, chronological train/test split, and model training."""
        df = pd.read_csv(self.battery_file)
        train_res = train_battery_models(df, split_strategy="chronological")

        self.assertIn("best_model_name", train_res)
        self.assertIn("best_metrics", train_res)
        self.assertGreater(train_res["best_metrics"]["r2"], 0.70)
        self.assertLess(train_res["best_metrics"]["rmse"], 10.0)
        self.assertTrue(os.path.exists(train_res["model_path"]))

    def test_05_battery_prediction_and_condition(self):
        """Test real-time SOH inference and condition classification."""
        self.assertTrue(is_battery_model_trained())

        # Test prediction
        res = predict_battery_soh(
            cycle_number=20,
            voltage_measured=3.82,
            current_measured=2.0,
            temperature_measured=26.5,
            discharge_duration=3400.0,
            battery_id="B0005",
            actual_soh=92.5
        )
        self.assertIn("predicted_soh", res)
        self.assertGreater(res["predicted_soh"], 50.0)
        self.assertLessEqual(res["predicted_soh"], 105.0)
        self.assertIn("condition", res)
        self.assertIsNotNone(res["advisory"])

        # Test condition thresholds
        cond_good, _, _ = classify_battery_condition(85.0)
        self.assertEqual(cond_good, "Good (Healthy)")

        cond_mod, _, _ = classify_battery_condition(75.0)
        self.assertEqual(cond_mod, "Moderate (Warning)")

        cond_crit, _, _ = classify_battery_condition(65.0)
        self.assertEqual(cond_crit, "Poor (Degraded)")

    def test_06_charging_features_and_training(self):
        """Test charging demand features, train/test split, and forecasting models."""
        df = pd.read_csv(self.charging_file)

        # Pre-aggregate hourly for fast training test
        df['start_time'] = pd.to_datetime(df['start_time'])
        df['date'] = df['start_time'].dt.strftime('%Y-%m-%d')
        df['hour'] = df['start_time'].dt.hour
        df['day_of_week'] = df['start_time'].dt.day_of_week + 1
        df['month'] = df['start_time'].dt.month
        df['is_weekend'] = df['day_of_week'].isin([6, 7]).astype(int)

        hourly = df.groupby(['station_id', 'date', 'hour', 'day_of_week', 'month', 'is_weekend']).agg({
            'energy_kwh': 'sum',
            'duration_minutes': 'count'
        }).reset_index().rename(columns={'energy_kwh': 'total_energy_kwh', 'duration_minutes': 'session_count'})

        train_res = train_charging_models(hourly, target_col="total_energy_kwh")

        self.assertIn("best_model_name", train_res)
        self.assertIn("best_metrics", train_res)
        self.assertGreater(train_res["best_metrics"]["r2"], 0.40)
        self.assertTrue(os.path.exists(train_res["model_path"]))

    def test_07_charging_prediction_and_forecast(self):
        """Test charging demand inference and 24h profile generation."""
        self.assertTrue(is_charging_model_trained())

        from datetime import datetime
        dt = datetime(2023, 5, 15, 18, 0, 0)

        pred = predict_hourly_charging_demand(
            station_id="Boulder_Central_Library",
            forecast_datetime=dt,
            lag_1h=25.0,
            lag_24h=24.0,
            rolling_24h=20.0
        )
        self.assertIn("predicted_demand", pred)
        self.assertGreater(pred["predicted_demand"], 0.0)
        self.assertIn("is_peak", pred)
        self.assertIn("advisory", pred)

        profile = forecast_24h_profile(
            station_id="Downtown_Parking_Garage",
            start_date=dt,
            baseline_energy=30.0
        )
        self.assertEqual(len(profile), 24)


if __name__ == "__main__":
    unittest.main()
