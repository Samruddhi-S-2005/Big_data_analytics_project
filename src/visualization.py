"""
Interactive Visualization Module for EV Battery Health and Charging Demand.
Generates publication-quality Plotly figures with a cohesive, professional styling.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional

# Consistent theme constants
COLOR_PRIMARY = "#1f77b4"
COLOR_ACCENT = "#2ca02c"
COLOR_WARNING = "#ff7f0e"
COLOR_DANGER = "#d62728"
COLOR_GRID = "rgba(128, 128, 128, 0.15)"


def plot_battery_soh_trend(df: pd.DataFrame, battery_id: Optional[str] = None) -> go.Figure:
    """
    Plots Battery SOH (%) over cycle progression with annotated health zones:
    Healthy (>=80%), Warning (70-80%), Critical (<70%).
    """
    plot_df = df.copy()
    if battery_id and 'battery_id' in plot_df.columns:
        plot_df = plot_df[plot_df['battery_id'] == battery_id]

    if 'cycle_number' not in plot_df.columns or 'soh' not in plot_df.columns:
        fig = go.Figure()
        fig.add_annotation(text="Insufficient data for SOH trend (requires cycle_number and soh)", showarrow=False)
        return fig

    plot_df = plot_df.sort_values('cycle_number')

    fig = go.Figure()

    # Health Zone Shading
    max_cycle = plot_df['cycle_number'].max()
    min_cycle = plot_df['cycle_number'].min()

    # Good Zone (>80%)
    fig.add_hrect(y0=80.0, y1=110.0, fillcolor="rgba(40, 167, 69, 0.12)", line_width=0, annotation_text="Healthy Zone (SOH ≥ 80%)", annotation_position="top left")
    # Warning Zone (70-80%)
    fig.add_hrect(y0=70.0, y1=80.0, fillcolor="rgba(255, 193, 7, 0.12)", line_width=0, annotation_text="Warning Zone (70% - 80%)", annotation_position="top left")
    # Critical Zone (<70%)
    fig.add_hrect(y0=40.0, y1=70.0, fillcolor="rgba(220, 53, 69, 0.12)", line_width=0, annotation_text="Critical / Retirement (SOH < 70%)", annotation_position="bottom left")

    # Trend line
    fig.add_trace(go.Scatter(
        x=plot_df['cycle_number'],
        y=plot_df['soh'],
        mode='lines+markers',
        name=f"{battery_id or 'Battery'} SOH",
        line=dict(color=COLOR_PRIMARY, width=2.5),
        marker=dict(size=5, color=COLOR_PRIMARY)
    ))

    fig.update_layout(
        title=f"<b>Battery Degradation & State of Health (SOH) Curve</b> {f'[{battery_id}]' if battery_id else ''}",
        xaxis_title="Aging Cycle Number",
        yaxis_title="State of Health (SOH %)",
        yaxis=dict(range=[50, 105], gridcolor=COLOR_GRID),
        xaxis=dict(gridcolor=COLOR_GRID),
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def plot_battery_comparison(df: pd.DataFrame) -> go.Figure:
    """
    Compares multiple battery cells (e.g. NASA B0005, B0006, B0007, B0018) side-by-side.
    """
    fig = go.Figure()
    if 'battery_id' not in df.columns:
        return plot_battery_soh_trend(df)

    batteries = df['battery_id'].unique()
    colors = px.colors.qualitative.Plotly

    for idx, b_id in enumerate(batteries):
        cell_df = df[df['battery_id'] == b_id].sort_values('cycle_number')
        fig.add_trace(go.Scatter(
            x=cell_df['cycle_number'],
            y=cell_df['soh'],
            mode='lines',
            name=str(b_id),
            line=dict(width=2, color=colors[idx % len(colors)])
        ))

    fig.add_hline(y=80.0, line_dash="dash", line_color="orange", annotation_text="80% EV Retirement Threshold")
    fig.update_layout(
        title="<b>Multi-Cell Battery Degradation Comparison</b>",
        xaxis_title="Cycle Number",
        yaxis_title="State of Health (SOH %)",
        yaxis=dict(range=[50, 105], gridcolor=COLOR_GRID),
        xaxis=dict(gridcolor=COLOR_GRID),
        template="plotly_white",
        hovermode="x unified"
    )
    return fig


def plot_temperature_vs_performance(df: pd.DataFrame) -> go.Figure:
    """
    Plots cell operating temperature vs SOH to assess thermal acceleration of battery aging.
    """
    if 'temperature_measured' not in df.columns or 'soh' not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="Temperature telemetry not available", showarrow=False)
        return fig

    fig = px.scatter(
        df,
        x='temperature_measured',
        y='soh',
        color='cycle_number' if 'cycle_number' in df.columns else None,
        color_continuous_scale="Viridis",
        title="<b>Cell Temperature vs State of Health (SOH)</b>",
        labels={'temperature_measured': "Operating Temperature (°C)", 'soh': "SOH (%)", 'cycle_number': "Cycle"},
        template="plotly_white"
    )
    fig.update_layout(hovermode="closest")
    return fig


def plot_model_comparison(results: List[Dict[str, Any]], title: str = "Model Performance Comparison") -> go.Figure:
    """
    Grouped bar chart comparing MAE, RMSE, and R2 across algorithms.
    """
    model_names = [r['model_name'] for r in results]
    maes = [r['mae'] for r in results]
    rmses = [r['rmse'] for r in results]
    r2s = [r['r2'] for r in results]

    fig = go.Figure(data=[
        go.Bar(name='RMSE (Lower is Better)', x=model_names, y=rmses, marker_color='#ef553b'),
        go.Bar(name='MAE (Lower is Better)', x=model_names, y=maes, marker_color='#ffa15a'),
        go.Bar(name='R² Score (Higher is Better)', x=model_names, y=r2s, marker_color='#00cc96')
    ])

    fig.update_layout(
        barmode='group',
        title=f"<b>{title}</b>",
        yaxis_title="Metric Value",
        template="plotly_white",
        hovermode="x unified"
    )
    return fig


def plot_actual_vs_predicted(actual: np.ndarray, predicted: np.ndarray, target_label: str = "SOH (%)") -> go.Figure:
    """
    Plots actual values vs model predictions alongside the 45-degree parity reference line.
    """
    fig = go.Figure()

    # Scatter points
    fig.add_trace(go.Scatter(
        x=actual,
        y=predicted,
        mode='markers',
        name='Predictions',
        marker=dict(color=COLOR_PRIMARY, size=7, opacity=0.7)
    ))

    # Reference 45-degree parity line
    min_val = min(np.min(actual), np.min(predicted))
    max_val = max(np.max(actual), np.max(predicted))
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='Ideal Parity (y = x)',
        line=dict(color='red', dash='dash', width=2)
    ))

    fig.update_layout(
        title=f"<b>Actual vs Predicted {target_label}</b>",
        xaxis_title=f"Actual {target_label}",
        yaxis_title=f"Predicted {target_label}",
        template="plotly_white",
        hovermode="closest"
    )
    return fig


def plot_historical_vs_predicted_demand(actual: np.ndarray, predicted: np.ndarray, sample_size: int = 50) -> go.Figure:
    """
    Plots Historical (Actual) vs Predicted Charging Demand over holdout time intervals.
    """
    fig = go.Figure()
    act = np.array(actual)
    pred = np.array(predicted)
    n = min(len(act), len(pred), sample_size)
    x_axis = [f"T+{i+1}" for i in range(n)]

    fig.add_trace(go.Scatter(
        x=x_axis,
        y=act[:n],
        mode='lines+markers',
        name='Actual Historical Demand (kWh)',
        line=dict(color=COLOR_PRIMARY, width=2.5)
    ))

    fig.add_trace(go.Scatter(
        x=x_axis,
        y=pred[:n],
        mode='lines+markers',
        name='Predicted Demand (kWh)',
        line=dict(color=COLOR_WARNING, width=2, dash='dash')
    ))

    fig.update_layout(
        title="<b>Historical vs Predicted EV Charging Demand (Holdout Sequence)</b>",
        xaxis_title="Chronological Test Step",
        yaxis_title="Energy Demand (kWh)",
        template="plotly_white",
        hovermode="x unified"
    )
    return fig


def plot_hourly_charging_demand(df: pd.DataFrame, station_id: Optional[str] = None) -> go.Figure:
    """
    Hourly profile of charging demand (energy kWh and sessions) highlighting peak hours.
    """
    plot_df = df.copy()
    if station_id and 'station_id' in plot_df.columns:
        plot_df = plot_df[plot_df['station_id'] == station_id]

    if 'hour' not in plot_df.columns or 'total_energy_kwh' not in plot_df.columns:
        fig = go.Figure()
        fig.add_annotation(text="Required hourly energy data not found", showarrow=False)
        return fig

    # Group by hour across dates
    hourly = plot_df.groupby('hour').agg({
        'total_energy_kwh': ['mean', 'max'],
        'session_count': 'mean'
    }).reset_index()
    hourly.columns = ['hour', 'avg_energy', 'max_energy', 'avg_sessions']

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=hourly['hour'],
        y=hourly['avg_energy'],
        name='Avg Hourly Energy (kWh)',
        marker_color=COLOR_PRIMARY
    ))

    fig.add_trace(go.Scatter(
        x=hourly['hour'],
        y=hourly['max_energy'],
        mode='lines+markers',
        name='Peak Observed Energy (kWh)',
        line=dict(color=COLOR_DANGER, width=2, dash='dot')
    ))

    # Highlight typical peak evening window
    fig.add_vrect(x0=16.5, x1=21.5, fillcolor="rgba(239, 85, 59, 0.15)", line_width=0, annotation_text="Peak Window (17:00 - 21:00)", annotation_position="top left")

    fig.update_layout(
        title=f"<b>Diurnal Hourly EV Charging Demand Profile</b> {f'[{station_id}]' if station_id else ''}",
        xaxis=dict(title="Hour of Day (00:00 - 23:00)", tickmode='linear', dtick=2),
        yaxis_title="Energy Consumption (kWh)",
        template="plotly_white",
        hovermode="x unified"
    )
    return fig


def plot_24h_forecast(forecast_items: List[Dict[str, Any]]) -> go.Figure:
    """
    Plots consecutive 24-hour ahead forecasted demand curve with peak flags.
    """
    hours = [item['forecast_time'] for item in forecast_items]
    demands = [item['predicted_demand'] for item in forecast_items]
    is_peaks = [item['is_peak'] for item in forecast_items]
    colors = [COLOR_DANGER if p else COLOR_PRIMARY for p in is_peaks]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=hours,
        y=demands,
        mode='lines+markers',
        name='Forecasted Demand (kWh)',
        line=dict(color=COLOR_PRIMARY, width=2.5),
        marker=dict(size=8, color=colors)
    ))

    fig.update_layout(
        title="<b>Intelligent 24-Hour Ahead EV Charging Demand Forecast</b>",
        xaxis_title="Forecast Window (Hour)",
        yaxis_title="Predicted Energy (kWh)",
        template="plotly_white",
        hovermode="x unified"
    )
    return fig


def plot_station_energy_distribution(station_summary: List[Dict[str, Any]]) -> go.Figure:
    """
    Bar chart comparing total energy consumption across charging stations.
    """
    if not station_summary:
        fig = go.Figure()
        fig.add_annotation(text="No station summary available", showarrow=False)
        return fig

    summary_df = pd.DataFrame(station_summary)

    # Determine available session count column name if present
    color_col = None
    if 'total_sessions' in summary_df.columns:
        color_col = 'total_sessions'
    elif 'session_count' in summary_df.columns:
        color_col = 'session_count'

    labels = {'station_id': "Charging Station", 'total_energy_kwh': "Total Energy (kWh)"}
    if color_col:
        labels[color_col] = "Sessions"

    fig = px.bar(
        summary_df,
        x='station_id',
        y='total_energy_kwh',
        color=color_col,
        color_continuous_scale="Blues" if color_col else None,
        title="<b>Location-Wise Energy Consumption & Session Volume</b>",
        labels=labels,
        template="plotly_white"
    )
    fig.update_layout(xaxis_tickangle=-45)
    return fig
