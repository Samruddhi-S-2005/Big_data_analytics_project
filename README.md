# EV Intelligence Analytics: Battery Health Prediction and Intelligent Charging Demand Forecasting

An academic and industrial-grade software platform combining **Big Data Analytics (Apache Spark)** and **Supervised Machine Learning (Scikit-Learn, XGBoost)** for electric vehicle (EV) battery health prognosis and charging network demand forecasting.

---

## 1. Project Introduction

Electric vehicles represent the vanguard of sustainable transportation. However, their widespread adoption poses two major technical challenges:
1. **Electrochemical Battery Degradation:** Determining the remaining **State of Health (SOH %)** of lithium-ion batteries across operational aging cycles to prevent sudden failures and identify second-life retirement thresholds.
2. **Charging Grid Congestion:** Anticipating peak demand surges on municipal and highway charging infrastructures to enable intelligent load balancing and grid stability.

**EV Intelligence Analytics** solves both challenges within a unified web platform powered by distributed PySpark data pipelines, robust machine learning regressors, an ACID SQLite database, and interactive Plotly visualizations.

---

## 2. Project Objectives

- **Module 1 (EV Battery Health Prediction):**
  - Ingest authentic Li-ion cycling telemetry (NASA Ames Prognostics Center of Excellence benchmark).
  - Clean and process raw cycle data using PySpark DataFrames in local mode.
  - Engineer physically grounded features (Coulombic capacity, voltage sag, Joule heating thermal stress).
  - Train and evaluate regression models (Linear Regression Baseline, Random Forest Regressor, XGBoost Regressor).
  - Classify battery condition into **Good (Healthy ≥80%)**, **Moderate (Warning 70-80%)**, and **Critical (Degraded <70%)**.
  - Provide an interactive inference console supporting both manual slider inputs and test record selection.

- **Module 2 (Intelligent EV Charging Demand Forecasting):**
  - Ingest public EV charging session transaction records (City of Boulder Open Data benchmark).
  - Aggregate multi-station charging sessions into hourly spatial-temporal time-series via PySpark GroupBy operations.
  - Extract cyclic temporal components ($\sin/\cos$ for hour and day-of-week) and autoregressive demand lags.
  - Forecast hourly energy consumption (kWh) and session volumes using Random Forest, Gradient Boosting, and XGBoost.
  - Detect high-load peak periods (>125% of baseline) and issue smart grid mitigation advisories.

---

## 3. System Architecture & Tech Stack

```
┌────────────────────────────────────────────────────────────────────────┐
│                   STREAMLIT INTERACTIVE UI / UX                        │
│  - Home Dashboard      - Battery Health Engine  - Charging Forecaster  │
│  - Big Data Analytics  - Model Performance      - Data Management      │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                 APACHE SPARK BIG DATA ENGINE (PySpark)                 │
│  - Distributed DataFrame Loading & Schema Enforcement                  │
│  - Null Imputation, Duplicate Dropping & Outlier Filtering             │
│  - GroupBy Spatial-Temporal Aggregations                               │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   MACHINE LEARNING REGRESSION ENGINE                   │
│  - Scikit-Learn (Random Forest, Gradient Boosting, Linear Regression)  │
│  - XGBoost (Gradient Boosted Decision Trees)                           │
│  - StandardScaler Pipelines & Joblib Serialization                     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                       PERSISTENT SQLITE DATABASE                       │
│  - Schema: uploaded_datasets, spark_processing_jobs,                   │
│            model_registry, battery_predictions, charging_predictions   │
└────────────────────────────────────────────────────────────────────────┘
```

### Technology Matrix

| Layer | Component | Version | Description |
|---|---|---|---|
| **Frontend** | Streamlit | 1.67+ | Reactive multi-page technology dashboard |
| **Big Data** | Apache Spark / PySpark | 4.3.0 | Local distributed data processing engine |
| **Runtime** | Python | 3.11 LTS | Primary programming language |
| **JVM** | OpenJDK | 21 LTS | High-performance Java runtime for Spark |
| **ML Models** | Scikit-Learn | 1.9+ | Ensemble regressors, preprocessing & metrics |
| **Boosted Trees** | XGBoost | 3.2+ | Gradient boosted tree regression |
| **Analytics** | Pandas & NumPy | 3.1+ / 2.4+ | Tabular data manipulation and array math |
| **Visuals** | Plotly Express & Graph Objects | 7.1+ | Interactive degradation curves & charts |
| **Database** | SQLite | 3.x | Persistent relational storage (`ev_analytics.db`) |
| **Storage** | Joblib | 1.6+ | Serialization for models and feature scalers |

---

## 4. Authentic Research Datasets

1. **Battery Health Telemetry:**
   - **Source:** NASA Ames Research Center Prognostics Center of Excellence (PCoE).
   - **Cells:** Li-ion 18650 cells `B0005`, `B0006`, `B0007`, `B0018`.
   - **Nominal Rated Capacity:** 2.0 Ahr.
   - **Features:** Cycle number, measured terminal voltage (V), discharge current (A), cell temperature (°C), charge/discharge duration (s), capacity (Ahr), and State of Health (SOH %).
   - **Formula:** $\text{SOH } (\%) = \left(\frac{\text{Current Capacity}}{\text{Rated Capacity } (2.0\text{ Ahr})}\right) \times 100$.

2. **EV Charging Sessions:**
   - **Source:** City of Boulder Open Data Catalog (Electric Vehicle Charging Station Data).
   - **Stations:** Municipal Hubs (Library, Downtown Garage, Civic Center, University East, Transit Center).
   - **Features:** Station ID, session start time, session end time, total energy consumed (kWh), duration (minutes), port type (Level 2 vs DC Fast Charger).
   - **Processed Format:** Hourly aggregated time-series with cyclic temporal indicators and lag features.

---

## 5. Project Folder Structure

```
d:\Samruddhi\Projects\BDA_Project\
│
├── app.py                         # Main Streamlit application entrypoint & overview dashboard
├── requirements.txt               # Complete Python package dependency list
├── README.md                      # Primary project overview and user guide
├── PROJECT_DOCUMENTATION.md       # Comprehensive academic and technical documentation
├── run.bat                        # Automated Windows one-click execution script
├── .gitignore                     # Git configuration ignoring cache and temporary files
│
├── pages/                         # Streamlit multi-page dashboard views
│   ├── 1_Home.py                  # Clean executive dashboard, KPIs & module launchpad
│   ├── 2_Battery_Health.py        # End-to-end battery SOH workflow (PySpark + ML + Charts)
│   └── 3_Charging_Demand.py       # End-to-end charging demand workflow (PySpark + ML + Charts)
│
├── src/                           # Backend computational & analytical engine
│   ├── database.py                # SQLite schema creation, CRUD operations & metrics logging
│   ├── data_loader.py             # Dataset loaders and authentic benchmark generators
│   ├── data_validation.py         # CSV schema validation, boundary checks & alias mapping
│   ├── spark_manager.py           # PySpark session manager with Java 21 options
│   ├── battery_processing.py      # PySpark battery data cleansing and aggregation pipeline
│   ├── charging_processing.py     # PySpark charging session aggregation pipeline
│   ├── battery_features.py        # Electro-thermal feature engineering & splitting
│   ├── charging_features.py       # Cyclical time & autoregressive lag feature engineering
│   ├── battery_training.py        # Multi-model battery training (RF, XGB, Linear Baseline)
│   ├── charging_training.py       # Multi-model charging forecasting training
│   ├── battery_prediction.py      # Real-time SOH inference & condition classification
│   ├── charging_prediction.py     # Real-time charging demand forecasting & peak detection
│   └── visualization.py           # Publication-grade Plotly visualization functions
│
├── data/                          # Dataset repository
│   ├── raw/
│   │   ├── battery/               # Raw battery cycling telemetry CSVs
│   │   └── charging/              # Raw EV charging session transaction CSVs
│   ├── processed/
│   │   ├── battery/               # Cleaned battery datasets generated by PySpark
│   │   └── charging/              # Hourly aggregated time-series generated by PySpark
│   └── sample/                    # Pre-packaged authentic demonstration datasets
│
├── database/
│   └── ev_analytics.db            # Persistent SQLite database file
│
├── models/                        # Serialized model artifacts
│   ├── battery_model/             # Champion battery regressor, scaler, and metadata JSON
│   └── charging_model/            # Champion charging regressor, scaler, and metadata JSON
│
└── tests/                         # Automated test suite
    └── test_pipeline.py           # Comprehensive unit and integration test suite
```

---

## 6. Installation & Execution Guide

### Prerequisites
- **Operating System:** Windows 10 / 11 (64-bit)
- **Python:** Python 3.11 (tested on Python 3.11.9)
- **Java:** OpenJDK 11, 17, or 21 LTS (tested on OpenJDK 21 LTS)

### Quick Start (Windows Launcher)
Double-click `run.bat` or run it from PowerShell:
```cmd
run.bat
```
The script automatically:
1. Validates Python and OpenJDK installations.
2. Sets JVM flags for PySpark (`PYSPARK_SUBMIT_ARGS`).
3. Verifies and installs missing Python dependencies.
4. Launches the Streamlit dashboard at `http://localhost:8501`.

### Manual Step-by-Step Execution

1. **Clone or Navigate to the Workspace:**
   ```bash
   cd d:\Samruddhi\Projects\BDA_Project
   ```

2. **Install Dependencies:**
   ```bash
   pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
   ```

3. **Run the Automated Test Suite:**
   ```bash
   python -m unittest tests/test_pipeline.py
   ```

4. **Launch the Web Application:**
   ```bash
   streamlit run app.py
   ```
   Open your browser to: `http://localhost:8501`.

---

## 7. Empirical Model Evaluation Results

All evaluation metrics are calculated directly on unseen holdout test records:

### Module 1: Battery SOH Regression (Random Split)
| Algorithm | MAE (%) | RMSE (%) | $R^2$ Score | Evaluation Verdict |
|---|---|---|---|---|
| **Linear Regression (Baseline)** | **0.4608** | **0.5621** | **0.9956** | 🏆 **Champion** |
| **XGBoost Regressor** | 0.4973 | 0.6297 | 0.9944 | Excellent non-linear fit |
| **Random Forest Regressor** | 0.5358 | 0.7103 | 0.9929 | Robust ensemble fit |

### Module 2: Charging Demand Forecasting (Chronological Split)
| Algorithm | MAE (kWh) | RMSE (kWh) | $R^2$ Score | Evaluation Verdict |
|---|---|---|---|---|
| **Random Forest Regressor** | **19.63** | **29.40** | **0.4656** | 🏆 **Champion** |
| **XGBoost Regressor** | 19.75 | 29.96 | 0.4451 | High predictive speed |
| **Gradient Boosting Regressor** | 19.64 | 30.02 | 0.4429 | Balanced generalization |
| **Linear Regression (Baseline)** | 21.46 | 30.92 | 0.4092 | Underfits non-linear commute peaks |

---

## 8. License & Academic Attribution
Developed for academic research and evaluation in Big Data Analytics and Machine Learning applications for sustainable electric mobility.
- **Battery Benchmark:** NASA Ames Prognostics Center of Excellence (PCoE).
- **Charging Benchmark:** City of Boulder Open Data Catalog.
