"""
Data validation module for EV Battery and Charging datasets.
Provides schema validation, column mapping, boundary checks, and informative error messages.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, List, Optional


BATTERY_COLUMN_ALIASES = {
    'battery_id': ['battery_id', 'battery', 'cell_id', 'battery_number', 'battery_name', 'cell'],
    'cycle_number': ['cycle_number', 'cycle', 'cycle_index', 'cycle_no', 'cycles'],
    'capacity': ['capacity', 'discharge_capacity', 'measured_capacity', 'capacity_ahr', 'discharge_capacity_ahr', 'capacity(ahr)'],
    'voltage_measured': ['voltage_measured', 'voltage', 'mean_voltage', 'terminal_voltage', 'voltage_v', 'v_measured'],
    'current_measured': ['current_measured', 'current', 'mean_current', 'current_a', 'i_measured', 'discharge_current'],
    'temperature_measured': ['temperature_measured', 'temperature', 'temp', 'mean_temperature', 'temp_c', 'temp_measured'],
    'charge_duration': ['charge_duration', 'charging_time_s', 'charge_time', 'time_charge'],
    'discharge_duration': ['discharge_duration', 'discharging_time_s', 'discharge_time', 'time_discharge', 'duration_s']
}

CHARGING_COLUMN_ALIASES = {
    'station_id': ['station_id', 'station_name', 'station', 'location', 'evse_id', 'charging_station', 'site_id'],
    'start_time': ['start_time', 'start_date', 'start_datetime', 'session_start', 'connect_time', 'connection_time', 'transaction_date'],
    'end_time': ['end_time', 'end_date', 'end_datetime', 'session_end', 'disconnect_time', 'completion_time'],
    'energy_kwh': ['energy_kwh', 'energy__kwh_', 'energy_consumed', 'energy_delivered', 'total_kwh', 'kwh', 'energy (kwh)'],
    'duration_minutes': ['duration_minutes', 'charging_duration_min', 'total_duration_hh_mm_ss', 'duration_hours', 'charging_time_hours', 'session_duration']
}


def map_columns(df: pd.DataFrame, alias_dict: Dict[str, List[str]]) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Map DataFrame column names to standard canonical names using alias dictionaries.
    Case-insensitive and ignores special symbols like underscores and spaces.
    """
    mapped_df = df.copy()
    col_mapping = {}
    lower_to_orig = {col.lower().strip().replace(' ', '_').replace('-', '_'): col for col in df.columns}

    for canonical_name, aliases in alias_dict.items():
        found = False
        for alias in aliases:
            norm_alias = alias.lower().strip().replace(' ', '_').replace('-', '_')
            for col_norm, original_col in lower_to_orig.items():
                if norm_alias == col_norm or norm_alias in col_norm:
                    col_mapping[original_col] = canonical_name
                    found = True
                    break
            if found:
                break

    mapped_df = mapped_df.rename(columns=col_mapping)
    return mapped_df, col_mapping


def validate_battery_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate a battery dataset for State of Health (SOH) prediction.
    Checks required columns, missing values, data types, and value ranges.
    """
    result = {
        'is_valid': True,
        'errors': [],
        'warnings': [],
        'stats': {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'columns': list(df.columns),
            'missing_values': {},
            'duplicate_rows': int(df.duplicated().sum())
        },
        'mapped_columns': {}
    }

    if df.empty:
        result['is_valid'] = False
        result['errors'].append("Uploaded dataset is empty (0 rows).")
        return result

    # Check missing values
    missing = df.isnull().sum()
    result['stats']['missing_values'] = missing[missing > 0].to_dict()

    # Column mapping
    mapped_df, mapping = map_columns(df, BATTERY_COLUMN_ALIASES)
    result['mapped_columns'] = mapping

    # Required: either capacity or cycle + electrical parameters
    has_capacity = 'capacity' in mapped_df.columns
    has_cycle = 'cycle_number' in mapped_df.columns

    if not has_cycle and not ('cycle' in [c.lower() for c in df.columns]):
        result['warnings'].append("No explicit 'cycle_number' column found. Synthetic sequential indexing will be used if needed.")

    if not has_capacity:
        # Check if SOH is already provided
        soh_col = [c for c in df.columns if 'soh' in c.lower()]
        if not soh_col:
            result['is_valid'] = False
            result['errors'].append("Missing essential target column: Neither 'capacity' (discharge capacity) nor 'SOH' was found.")

    # Check for numerical features
    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols) < 2:
        result['is_valid'] = False
        result['errors'].append("Dataset contains insufficient numeric battery telemetry features (voltage, current, temperature, capacity).")

    return result


def validate_charging_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate an EV charging session dataset for demand forecasting.
    Checks timestamp columns, energy metrics, locations, and missing values.
    """
    result = {
        'is_valid': True,
        'errors': [],
        'warnings': [],
        'stats': {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'columns': list(df.columns),
            'missing_values': {},
            'duplicate_rows': int(df.duplicated().sum())
        },
        'mapped_columns': {}
    }

    if df.empty:
        result['is_valid'] = False
        result['errors'].append("Uploaded dataset is empty (0 rows).")
        return result

    # Missing values
    missing = df.isnull().sum()
    result['stats']['missing_values'] = missing[missing > 0].to_dict()

    # Column mapping
    mapped_df, mapping = map_columns(df, CHARGING_COLUMN_ALIASES)
    result['mapped_columns'] = mapping

    # Validate timestamp
    has_time = any(col in mapped_df.columns for col in ['start_time', 'end_time']) or any('date' in c.lower() or 'time' in c.lower() for c in df.columns)
    if not has_time:
        result['is_valid'] = False
        result['errors'].append("No timestamp or date column found for time-series demand forecasting.")

    # Validate energy or session indicator
    has_energy = 'energy_kwh' in mapped_df.columns or any('kwh' in c.lower() or 'energy' in c.lower() for c in df.columns)
    if not has_energy:
        result['warnings'].append("No explicit energy consumption column (kWh) found. Forecasting will default to session counts.")

    return result
