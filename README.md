# RenewableAI — Solar & Wind Energy Prediction and Smart Grid Platform

**RenewableAI** is an end-to-end machine learning, reinforcement learning, and computer vision platform for **All-India solar and wind power generation forecasting**, **battery energy storage (BESS) smart-grid dispatch**, and **photovoltaic panel defect inspection**.

Developed as a BTech Computer Science and Engineering project at **Techno India University, Salt Lake, Kolkata**.

---

## Core Architecture (4 Pillars)

| Pillar | Module | Model / Method | Purpose |
| :--- | :--- | :--- | :--- |
| **1. Solar Weather AI** | `train_models.py`, `api.py` | Random Forest Regressor (`solar_weather_model.pkl`) & Profile RF (`solar_model.pkl`) | Forecasts All-India solar generation (MW) from GHI radiation, temperature, cloud cover, astronomical solar elevation, and IST time, or from capacity factor profiles. |
| **2. Wind Regression** | `train_models.py`, `api.py` | Random Forest Regressor (`wind_model.pkl`) + IEC Power Curve | Forecasts All-India wind generation (MW) from wind capacity profiles or hub-height wind speed (`m/s`). |
| **3. Smart Grid RL** | `smart_grid_rl.py`, `smart_grid_policy.json` | Tabular Q-Learning (`QLearningGridAgent`) in `SmartGridEnv` | Optimizes 24-hour 50 MWh / 15 MW BESS dispatch (`HOLD`, `CHARGE`, `DISCHARGE`, `PEAK_SHAVE`) under dynamic Time-of-Use tariffs. |
| **4. Predictive Maintenance CV** | `solar_panel_cv.py`, `solar_cv_model.pkl` | Random Forest Classifier (`18` multi-spectral/gradient/patch features) | Classifies PV panels (`clean`, `dust`, `crack`, `hotspot`, `delamination`), renders anomaly bounding-box overlays, and prescribes maintenance actions. |

---

## Dataset

- **Grid-India (NLDC) Hourly Power System Data**: `12,984` hourly observations (Jan 2024 – Jun 2025, Mendeley Data DOI: `10.17632/y58jknpgs8.2`) covering All-India demand, solar capacity/generation, and wind capacity/generation.
- **Open-Meteo Meteorological Data**: Historical hourly irradiance (`solar_radiation` GHI in W/m²), ambient `temperature` (°C), `cloud_cover` (%), and `wind_speed_100m_ms` across major Indian renewable energy hubs (Rajasthan, Gujarat, Karnataka, Tamil Nadu, and Madhya Pradesh).
- **Cleaned Datasets**: `india_energy_hourly.csv` → preprocessed via `preprocess.py` and `preprocess_weather.py` into `solar_clean.csv`, `solar_weather_clean.csv`, and `wind_clean.csv` with a strict **chronological 80/20 train/test split** to prevent lookahead leakage.

---

## Model Benchmark Results

Evaluated on the chronological 20% holdout test set (`model_comparison_results.json`):

| Energy | Feature Set | Model | MAE (MW) | RMSE (MW) | R² | Baseline MAE (MW) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **Solar** | Direct Weather (GHI, Temp, Clouds, Elevation, Hour, Month) | **Random Forest Regressor** *(Deployed)* | 5,021.01 | 7,448.72 | 0.8982 | 20,193.23 |
| **Solar** | Direct Weather (GHI, Temp, Clouds, Elevation, Hour, Month) | Ridge Linear Regression | 4,051.03 | 5,901.49 | 0.9361 | 20,193.23 |
| **Solar** | Direct Weather (GHI, Temp, Clouds, Elevation, Hour, Month) | Gradient Boosting (HistGBDT) | 4,903.77 | 7,144.16 | 0.9064 | 20,193.23 |
| **Solar** | Single Feature (`IN_solar_profile`) | Random Forest Regressor *(Deployed)* | 3,510.65 | 5,680.98 | 0.9408 | 20,193.23 |
| **Solar** | Single Feature (`IN_solar_profile`) | Ridge Linear Regression | 3,456.94 | 5,380.60 | 0.9469 | 20,193.23 |
| **Wind** | Single Feature (`IN_wind_profile`) | **Random Forest Regressor** *(Deployed)* | 776.38 | 952.90 | 0.9776 | 5,099.67 |
| **Wind** | Single Feature (`IN_wind_profile`) | Gradient Boosting (HistGBDT) | 775.64 | 947.21 | 0.9778 | 5,099.67 |
| **Wind** | Single Feature (`IN_wind_profile`) | Ridge Linear Regression | 790.97 | 978.20 | 0.9764 | 5,099.67 |

---

## Tech Stack

- **Backend & ML**: Python, FastAPI, Uvicorn, Pydantic, Scikit-Learn, Pandas, NumPy, SciPy, Pillow, Joblib
- **Frontend**: HTML5, CSS3, Bootstrap, Vanilla JavaScript (`website/`)
- **Testing**: `unittest` + FastAPI `TestClient` (`test_system.py`)

---

## Project Structure

```text
SOLAR-AND-WIND-ENERGY-PREDICTION/
├── api.py                         # FastAPI inference, RL dispatch, CV & analytics server
├── run_backend.py                 # Backend launcher (http://localhost:8000)
├── run_frontend.py                # Frontend static server (http://localhost:5500)
├── preprocess.py                  # Cleans solar & wind time-series datasets
├── preprocess_weather.py          # Enriches solar data with Open-Meteo & solar elevation
├── train_models.py                # Trains solar, solar-weather, and wind Random Forests
├── compare_models.py              # Benchmarks Ridge, HistGBDT, and Random Forest models
├── smart_grid_rl.py               # Pillar 3: Q-Learning BESS smart grid environment & agent
├── solar_panel_cv.py              # Pillar 4: PV panel defect classifier & heatmap generator
├── test_system.py                 # Automated API & pillar verification suite
├── requirements.txt               # Python dependencies
├── model_comparison_results.json  # Saved benchmark metrics & historical trends
├── smart_grid_policy.json         # Trained Q-table policy
├── *.pkl                          # Serialized ML/CV models
├── *.csv                          # Cleaned India hourly energy & weather datasets
├── *.pdf                          # Academic project documentation reports
└── website/                       # Web dashboard UI (HTML, CSS, JS, sample panel images)
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Re-run Preprocessing, Training & Benchmarks
Pre-trained `.pkl` models and `smart_grid_policy.json` are already included. To retrain from scratch:
```bash
python preprocess.py
python preprocess_weather.py
python train_models.py
python compare_models.py
python smart_grid_rl.py
python solar_panel_cv.py
```

### 3. Start Backend & Frontend Servers
Open two terminals in the project root:

**Terminal 1 — FastAPI Backend (`http://localhost:8000`):**
```bash
python run_backend.py
```
Interactive Swagger docs are available at `http://localhost:8000/docs`.

**Terminal 2 — Frontend Dashboard (`http://localhost:5500`):**
```bash
python run_frontend.py
```
Open `http://localhost:5500` in your browser.

### 4. Run Verification Tests
```bash
python -m unittest test_system.py -v
```

---

## Key API Endpoints

- `GET /health` — Service & model readiness check
- `POST /predict/solar` & `POST /predict/solar-weather` — Weather-driven or profile-based solar generation prediction (with nighttime physics guard)
- `POST /predict/wind` — Wind generation prediction from capacity profile or hub-height wind speed (`m/s`)
- `GET /analytics/model-comparison` & `GET /analytics/historical-trends` — Benchmark metrics and hourly/monthly generation trends
- `POST /grid/simulate` — 24-hour Q-Learning BESS dispatch simulation
- `POST /grid/dispatch-step` — Single-step real-time smart grid action recommendation
- `GET /grid/benchmark` — RL vs. unmanaged vs. rule-based greedy dispatch comparison
- `GET /cv/samples`, `POST /cv/inspect-panel`, `POST /cv/upload` — Solar panel defect classification & annotated anomaly heatmap generation
