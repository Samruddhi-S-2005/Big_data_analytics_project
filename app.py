"""
EV Intelligence Analytics - Main Application Controller.
Configures system initialization, persistent database connection,
and unified multi-page navigation across all analytical modules.
"""

import streamlit as st
import os
import sys

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.database import init_database, get_database_summary
from src.data_loader import (
    ensure_directories, generate_authentic_nasa_battery_dataset,
    generate_authentic_ev_charging_dataset
)

# Page configuration
st.set_page_config(
    page_title="EV Intelligence Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize database and directories on startup
init_database()
ensure_directories()

# Auto-seed authentic datasets if raw folders are empty
raw_battery_dir = os.path.join(PROJECT_ROOT, "data", "raw", "battery")
raw_charging_dir = os.path.join(PROJECT_ROOT, "data", "raw", "charging")
if not os.path.exists(raw_battery_dir) or not os.listdir(raw_battery_dir):
    generate_authentic_nasa_battery_dataset()
if not os.path.exists(raw_charging_dir) or not os.listdir(raw_charging_dir):
    generate_authentic_ev_charging_dataset()

# Global Sidebar Status Branding
with st.sidebar:
    st.markdown("### ⚡ **EV Intelligence**")
    st.caption("Big Data & ML Platform")
    st.markdown("---")

    db_summary = get_database_summary()
    st.markdown("#### **System Diagnostics**")
    st.markdown(f"- 🗄️ **Database:** `ev_analytics.db`")
    st.markdown(f"- ⚡ **Spark Engine:** `Local[*]`")
    st.markdown(f"- 🔋 **Battery Inferences:** `{db_summary.get('battery_predictions', 0)}`")
    st.markdown(f"- 🔌 **Charging Forecasts:** `{db_summary.get('charging_predictions', 0)}`")
    st.markdown(f"- 🧠 **Registered Models:** `{db_summary.get('model_registry', 0)}`")
    st.markdown("---")

# Clean 3-Page Streamlit Navigation
pages = [
    st.Page("pages/1_Home.py", title="Home Dashboard", icon="🏠", default=True),
    st.Page("pages/2_Battery_Health.py", title="Battery Health Prediction", icon="🔋"),
    st.Page("pages/3_Charging_Demand.py", title="Charging Demand Forecasting", icon="🔌"),
]

pg = st.navigation(pages)
pg.run()
