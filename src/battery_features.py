"""
Battery Feature Engineering and Dataset Splitting Module.
Constructs physically grounded electro-thermal degradation features for SOH regression.
Prevents data leakage through cross-cell or chronological cycle-based splitting.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    'cycle_number',
    'voltage_measured',
    'current_measured',
    'temperature_measured',
    'discharge_duration',
    'energy_estimate_wh',
    'thermal_stress_factor'
]


def engineer_battery_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates physically meaningful electrochemical & thermodynamic features from battery cycling data:
    - energy_estimate_wh: Approximate discharge energy delivered in Watt-hours (V * I * t / 3600).
    - thermal_stress_factor: Product of temperature and current squared (Joule heating proxy).
    """
    data = df.copy()

    # Fill defaults if missing
    if 'voltage_measured' not in data.columns:
        data['voltage_measured'] = 3.65
    if 'current_measured' not in data.columns:
        data['current_measured'] = 1.0
    if 'temperature_measured' not in data.columns:
        data['temperature_measured'] = 24.0
    if 'discharge_duration' not in data.columns:
        data['discharge_duration'] = 3200.0

    # Ensure numeric
    for col in ['voltage_measured', 'current_measured', 'temperature_measured', 'discharge_duration', 'cycle_number']:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce')

    # Fill remaining NaNs with column medians
    data = data.fillna(data.median(numeric_only=True))

    # Derived physical features
    # Energy estimate (Wh) = Voltage (V) * Current (A) * Time (hours)
    data['energy_estimate_wh'] = (data['voltage_measured'] * data['current_measured'].abs() * (data['discharge_duration'] / 3600.0)).round(3)

    # Thermal stress = Temperature (°C) * Current^2 (A^2)
    data['thermal_stress_factor'] = (data['temperature_measured'] * (data['current_measured'] ** 2)).round(3)

    return data


def prepare_battery_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    split_strategy: str = "chronological"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str], StandardScaler]:
    """
    Splits battery dataset into training and evaluation sets.
    Supports:
    1. 'cell_id': Leaves out one battery cell entirely (tests cross-cell generalization).
    2. 'chronological': Splits by cycle progression (train on early cycles, test on late aging cycles).
    3. 'random': Standard stratified/random split.
    """
    data = engineer_battery_features(df)

    # Target is soh
    if 'soh' not in data.columns:
        if 'capacity' in data.columns:
            data['soh'] = (data['capacity'] / 2.0) * 100.0
        else:
            raise ValueError("Target SOH column could not be derived from the dataset.")

    available_features = [f for f in FEATURE_COLUMNS if f in data.columns]
    X = data[available_features]
    y = data['soh']

    if split_strategy == "cell_id" and 'battery_id' in data.columns and data['battery_id'].nunique() > 1:
        # Hold out the last battery cell for testing
        batteries = sorted(data['battery_id'].unique())
        test_battery = batteries[-1]
        train_mask = data['battery_id'] != test_battery
        test_mask = data['battery_id'] == test_battery
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
    elif split_strategy == "chronological" and 'cycle_number' in data.columns:
        # Chronological cycle split per battery
        train_indices = []
        test_indices = []
        if 'battery_id' in data.columns:
            for b_id, group in data.groupby('battery_id'):
                sorted_idx = group.sort_values('cycle_number').index
                split_point = int(len(sorted_idx) * (1 - test_size))
                train_indices.extend(sorted_idx[:split_point])
                test_indices.extend(sorted_idx[split_point:])
        else:
            sorted_idx = data.sort_values('cycle_number').index
            split_point = int(len(sorted_idx) * (1 - test_size))
            train_indices = sorted_idx[:split_point]
            test_indices = sorted_idx[split_point:]

        X_train, X_test = X.loc[train_indices], X.loc[test_indices]
        y_train, y_test = y.loc[train_indices], y.loc[test_indices]
    else:
        # Random split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, shuffle=True
        )

    # Scale features
    scaler = StandardScaler()
    scaler.fit(X_train)

    return X_train, X_test, y_train, y_test, available_features, scaler
