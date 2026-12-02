"""
EV Charging Demand Feature Engineering Module.
Creates temporal, cyclical (sin/cos), station encoding, lag, and rolling demand indicators for time-series forecasting.
Enforces chronological train/test splitting to prevent future data leakage.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any, Optional
from sklearn.preprocessing import StandardScaler


CHARGING_BASE_FEATURES = [
    'station_encoded',
    'hour',
    'day_of_week',
    'month',
    'is_weekend',
    'is_peak_commute',
    'hour_sin',
    'hour_cos',
    'dow_sin',
    'dow_cos',
    'lag_1h_demand',
    'lag_24h_demand',
    'rolling_mean_24h'
]

# Canonical station code dictionary for consistent test/inference mapping
STATION_CODE_MAP = {
    "Boulder_Central_Library": 1,
    "Downtown_Parking_Garage": 2,
    "Civic_Park_West": 3,
    "University_Campus_East": 4,
    "Transit_Center_Hub": 5
}


def engineer_charging_features(df: pd.DataFrame, target_col: str = "total_energy_kwh") -> pd.DataFrame:
    """
    Constructs cyclical temporal features, station encodings, and historical lag/rolling demand indicators.
    """
    data = df.copy()

    # Ensure required base columns exist
    if 'hour' not in data.columns:
        data['hour'] = 12
    if 'day_of_week' not in data.columns:
        data['day_of_week'] = 3
    if 'month' not in data.columns:
        data['month'] = 6
    if 'is_weekend' not in data.columns:
        data['is_weekend'] = 0

    # Station categorical encoding
    if 'station_id' in data.columns:
        data['station_encoded'] = data['station_id'].map(STATION_CODE_MAP).fillna(0).astype(int)
    else:
        data['station_encoded'] = 1

    # Commute peak window indicator (7-9 AM and 4-8 PM on weekdays)
    data['is_peak_commute'] = (
        ((data['hour'].between(7, 9)) | (data['hour'].between(16, 20))) &
        (data['is_weekend'] == 0)
    ).astype(int)

    # Cyclical encodings for smooth periodic transitions across 24h day and 7d week
    data['hour_sin'] = np.sin(2 * np.pi * data['hour'] / 24.0).round(4)
    data['hour_cos'] = np.cos(2 * np.pi * data['hour'] / 24.0).round(4)
    data['dow_sin'] = np.sin(2 * np.pi * data['day_of_week'] / 7.0).round(4)
    data['dow_cos'] = np.cos(2 * np.pi * data['day_of_week'] / 7.0).round(4)

    # Sort chronologically by station and time if date is available
    sort_cols = [c for c in ['station_id', 'date', 'hour'] if c in data.columns]
    if sort_cols:
        data = data.sort_values(sort_cols).reset_index(drop=True)

    # Calculate lag and rolling features per station
    target = target_col if target_col in data.columns else 'session_count'
    if target in data.columns:
        if 'station_id' in data.columns:
            data['lag_1h_demand'] = data.groupby('station_id')[target].shift(1)
            data['lag_24h_demand'] = data.groupby('station_id')[target].shift(24)
            data['rolling_mean_24h'] = data.groupby('station_id')[target].shift(1).rolling(24, min_periods=1).mean()
        else:
            data['lag_1h_demand'] = data[target].shift(1)
            data['lag_24h_demand'] = data[target].shift(24)
            data['rolling_mean_24h'] = data[target].shift(1).rolling(24, min_periods=1).mean()

        # Fill initial shifted NaNs with target median
        data['lag_1h_demand'] = data['lag_1h_demand'].fillna(data[target].median())
        data['lag_24h_demand'] = data['lag_24h_demand'].fillna(data[target].median())
        data['rolling_mean_24h'] = data['rolling_mean_24h'].fillna(data[target].median())
    else:
        data['lag_1h_demand'] = 15.0
        data['lag_24h_demand'] = 15.0
        data['rolling_mean_24h'] = 15.0

    return data


def prepare_charging_train_test(
    df: pd.DataFrame,
    target_col: str = "total_energy_kwh",
    test_size: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str], StandardScaler]:
    """
    Applies chronological time-series splitting (train on past, evaluate on future).
    """
    data = engineer_charging_features(df, target_col=target_col)

    if target_col not in data.columns:
        if 'session_count' in data.columns:
            target_col = 'session_count'
        else:
            raise ValueError(f"Target column '{target_col}' not found in dataset.")

    available_features = [f for f in CHARGING_BASE_FEATURES if f in data.columns]
    X = data[available_features]
    y = data[target_col]

    # Chronological date-based split across all stations
    if 'date' in data.columns and data['date'].nunique() > 5:
        sorted_dates = sorted(data['date'].unique())
        split_date_idx = int(len(sorted_dates) * (1 - test_size))
        split_date = sorted_dates[split_date_idx]
        train_mask = data['date'] < split_date
        test_mask = data['date'] >= split_date
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
    else:
        split_index = int(len(data) * (1 - test_size))
        X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
        y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    # Scale features
    scaler = StandardScaler()
    scaler.fit(X_train)

    return X_train, X_test, y_train, y_test, available_features, scaler
