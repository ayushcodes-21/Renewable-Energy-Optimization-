"""
RenewableAI - Unified Solar & Wind Energy Prediction API
Includes:
- Pillar 1: AI for Solar Power Output Forecasting based on Weather Data (GHI, Temp, Cloud Cover, Solar Elevation)
- Pillar 2: Wind Turbine Energy Prediction using Ensemble Regression Models
- Analytics & Benchmarking Endpoints
"""

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Import Smart Grid RL components (Pillar 3)
try:
    from smart_grid_rl import (
        SmartGridEnv,
        QLearningGridAgent,
        evaluate_grid_controllers,
        simulate_smart_grid_24h,
    )
    smart_grid_available = True
    grid_agent = QLearningGridAgent()
    grid_policy_path = os.path.join(BASE_DIR, "smart_grid_policy.json")
    if os.path.exists(grid_policy_path):
        grid_agent.load(grid_policy_path)
except Exception:
    smart_grid_available = False
    grid_agent = None

# Import Solar Panel CV components (Pillar 4)
try:
    from solar_panel_cv import (
        inspect_panel_image,
        SAMPLE_DIR,
        CLASS_NAMES,
        CLASS_LABELS,
    )
    solar_cv_available = True
except Exception:
    solar_cv_available = False

# Load trained models
solar_model_path = os.path.join(BASE_DIR, "solar_model.pkl")
solar_weather_model_path = os.path.join(BASE_DIR, "solar_weather_model.pkl")
wind_model_path = os.path.join(BASE_DIR, "wind_model.pkl")

solar_model = joblib.load(solar_model_path) if os.path.exists(solar_model_path) else None
solar_weather_model = joblib.load(solar_weather_model_path) if os.path.exists(solar_weather_model_path) else None
wind_model = joblib.load(wind_model_path) if os.path.exists(wind_model_path) else None

app = FastAPI(
    title="RenewableAI Telemetry & Prediction API",
    description="API for Solar Power Weather Forecasting (Pillar 1) and Wind Energy Regression Prediction (Pillar 2)",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://0.0.0.0:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def compute_solar_elevation(
    hour: float,
    month: int,
    lat_deg: float = 22.5937,
    lon_deg: float = 78.9629,
    tz_offset_hours: float = 5.5,
) -> float:
    """Astronomical solar elevation calculation for Central India (IST hour input)."""
    lat_rad = np.radians(lat_deg)
    day_of_year = (month - 1) * 30.5 + 15.0
    gamma = 2 * np.pi * (day_of_year - 1) / 365.0
    declination = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
    )
    eq_time = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
    )
    hour_utc = (hour - tz_offset_hours) % 24.0
    time_offset = eq_time + 4 * lon_deg
    true_solar_time = hour_utc * 60.0 + time_offset
    hour_angle = np.radians((true_solar_time / 4.0) - 180.0)
    cos_zenith = np.sin(lat_rad) * np.sin(declination) + np.cos(lat_rad) * np.cos(declination) * np.cos(hour_angle)
    elevation = np.degrees(np.arcsin(np.clip(cos_zenith, -1.0, 1.0)))
    return round(float(elevation), 1)


class SolarInput(BaseModel):
    solar_profile: Optional[float] = Field(None, ge=0, le=2, description="Solar Capacity Factor Profile (0.0 to 2.0)")
    # Direct meteorological weather inputs (Pillar 1)
    solar_radiation: Optional[float] = Field(None, ge=0, le=1200, description="Solar Irradiance (GHI) in W/m²")
    temperature: Optional[float] = Field(None, ge=-30, le=55, description="Ambient Air Temperature in °C")
    cloud_cover: Optional[float] = Field(None, ge=0, le=100, description="Cloud Cover percentage (0% to 100%)")
    hour: Optional[int] = Field(None, ge=0, le=23, description="Hour of Day IST (0 to 23)")
    month: Optional[int] = Field(None, ge=1, le=12, description="Month of Year (1 to 12)")


class SolarWeatherDirectInput(BaseModel):
    solar_radiation: float = Field(..., ge=0, le=1200, description="Solar Irradiance (GHI) in W/m²")
    temperature: float = Field(25.0, ge=-30, le=55, description="Ambient Air Temperature in °C")
    cloud_cover: float = Field(0.0, ge=0, le=100, description="Cloud Cover percentage (0% to 100%)")
    hour: Optional[int] = Field(None, ge=0, le=23, description="Hour of Day IST (0 to 23)")
    month: Optional[int] = Field(None, ge=1, le=12, description="Month of Year (1 to 12)")


class WindInput(BaseModel):
    wind_profile: Optional[float] = Field(None, ge=0, le=2, description="Wind Capacity Factor Profile (0.0 to 2.0)")
    wind_speed: Optional[float] = Field(None, ge=0, le=45, description="Wind Speed at Hub Height in m/s (0 to 45)")


@app.get("/api/info")
def api_info():
    return {
        "system": "RenewableAI Prediction & Telemetry API",
        "version": "2.0.0",
        "pillars": {
            "pillar_1_solar_weather": "Active (Random Forest Weather Regressor)",
            "pillar_2_wind_regression": "Active (Random Forest Ensemble Regressor)",
            "pillar_3_smart_grid_rl": "Active (Q-Learning BESS Dispatch Agent)" if smart_grid_available else "unavailable",
            "pillar_4_predictive_maintenance_cv": "Active (Solar Panel Defect Classifier & Heatmap Engine)" if solar_cv_available else "unavailable"
        },
        "models": {
            "solar_capacity_model": "loaded" if solar_model else "unavailable",
            "solar_weather_model": "loaded" if solar_weather_model else "unavailable",
            "wind_model": "loaded" if wind_model else "unavailable",
            "smart_grid_rl": "loaded" if (smart_grid_available and grid_agent) else "unavailable",
            "solar_cv_model": "loaded" if solar_cv_available else "unavailable"
        }
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "solar_weather_model": solar_weather_model is not None,
        "wind_model": wind_model is not None
    }


@app.post("/predict/solar")
def predict_solar(data: SolarInput):
    """
    Predicts solar power generation.
    Accepts either direct weather inputs (solar_radiation, temperature, cloud_cover)
    or a normalized capacity profile factor.
    """
    now_utc = datetime.now(timezone.utc)
    now_ist = now_utc.astimezone(timezone(timedelta(hours=5, minutes=30)))
    hour = data.hour if data.hour is not None else now_ist.hour
    month = data.month if data.month is not None else now_ist.month

    # Path A: Direct Weather-Driven Forecasting (Pillar 1)
    if data.solar_radiation is not None:
        if solar_weather_model is None:
            raise HTTPException(status_code=503, detail="Solar weather model is not loaded.")

        rad = float(data.solar_radiation)
        temp = float(data.temperature) if data.temperature is not None else 25.0
        clouds = float(data.cloud_cover) if data.cloud_cover is not None else 0.0
        elevation = compute_solar_elevation(float(hour), int(month))

        # Build feature vector
        features = pd.DataFrame([{
            "solar_radiation": rad,
            "temperature": temp,
            "cloud_cover": clouds,
            "solar_elevation": elevation,
            "hour": hour,
            "month": month
        }])

        prediction = solar_weather_model.predict(features)[0]
        # Physics guard: If solar radiation is zero or sun is below horizon, generation is zero
        if rad <= 0.5 or elevation <= -2.0:
            prediction = 0.0

        # Calculate effective capacity profile (based on ~110,830 MW India installed solar capacity)
        effective_profile = float(min(round(float(prediction) / 110830.0, 4), 1.0))
        temp_efficiency = round((1.0 - 0.004 * (temp - 25.0)) * 100.0, 1)

        return {
            "energy_type": "Solar",
            "mode": "meteorological_weather",
            "predicted_generation": round(max(0.0, float(prediction)), 2),
            "unit": "MW",
            "weather_telemetry": {
                "solar_radiation_ghi": rad,
                "temperature_celsius": temp,
                "cloud_cover_pct": clouds,
                "solar_elevation_deg": elevation,
                "temperature_efficiency_pct": f"{temp_efficiency}%",
                "derived_capacity_factor": effective_profile
            },
            "timestamp": now_utc.isoformat()
        }

    # Path B: Capacity Profile Input
    elif data.solar_profile is not None:
        if solar_model is None:
            raise HTTPException(status_code=503, detail="Solar profile model is not loaded.")

        input_data = pd.DataFrame({
            "IN_solar_profile": [data.solar_profile]
        })
        prediction = solar_model.predict(input_data)[0]

        # Derive representative weather metrics for UI feedback
        est_radiation = round(data.solar_profile * 1000.0 / 0.72, 1)
        return {
            "energy_type": "Solar",
            "mode": "capacity_profile",
            "input_profile": data.solar_profile,
            "predicted_generation": round(max(0.0, float(prediction)), 2),
            "unit": "MW",
            "derived_weather": {
                "estimated_solar_radiation": min(est_radiation, 1050.0),
                "assumed_temperature": 25.0,
                "estimated_cloud_cover": max(0.0, round(100.0 - (data.solar_profile / 0.70) * 100.0, 1))
            },
            "timestamp": now_utc.isoformat()
        }

    else:
        raise HTTPException(
            status_code=400,
            detail="Missing input: Please provide either 'solar_radiation' (weather data) or 'solar_profile' (capacity factor)."
        )


@app.post("/predict/solar-weather")
def predict_solar_weather(data: SolarWeatherDirectInput):
    """Explicit endpoint dedicated to Weather-Driven Solar Generation Forecasting."""
    return predict_solar(SolarInput(
        solar_radiation=data.solar_radiation,
        temperature=data.temperature,
        cloud_cover=data.cloud_cover,
        hour=data.hour,
        month=data.month
    ))


@app.post("/predict/wind")
def predict_wind(data: WindInput):
    """
    Predicts wind turbine energy generation.
    Accepts either wind capacity profile (0.0 - 2.0) or hub-height wind speed in m/s.
    """
    if wind_model is None:
        raise HTTPException(status_code=503, detail="Wind model is not loaded.")

    try:
        profile = data.wind_profile
        # Convert wind speed to profile if speed is supplied
        if profile is None and data.wind_speed is not None:
            v = float(data.wind_speed)
            # Standard IEC turbine power curve: Cut-in at 3.0 m/s, Rated at 12.5 m/s, Cut-out at 25.0 m/s
            if v < 3.0 or v >= 25.0:
                profile = 0.0
            elif v >= 12.5:
                profile = 0.95
            else:
                profile = round(((v - 3.0) / (12.5 - 3.0)) ** 3 * 0.95, 4)

        if profile is None:
            raise HTTPException(
                status_code=400,
                detail="Please provide either 'wind_profile' or 'wind_speed'."
            )

        input_data = pd.DataFrame({
            "IN_wind_profile": [profile]
        })

        prediction = wind_model.predict(input_data)[0]

        return {
            "energy_type": "Wind",
            "input_profile": profile,
            "input_wind_speed_ms": data.wind_speed,
            "predicted_generation": round(max(0.0, float(prediction)), 2),
            "unit": "MW",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/analytics/model-comparison")
def get_model_comparison():
    json_path = os.path.join(BASE_DIR, "model_comparison_results.json")
    if not os.path.exists(json_path):
        raise HTTPException(status_code=404, detail="Model comparison results not generated yet.")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("comparison", [])


@app.get("/analytics/historical-trends")
def get_historical_trends():
    json_path = os.path.join(BASE_DIR, "model_comparison_results.json")
    if not os.path.exists(json_path):
        raise HTTPException(status_code=404, detail="Historical trends not generated yet.")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("historical_trends", {})


# ==============================================================================
# PILLAR 3: SMART GRID ENERGY MANAGEMENT WITH REINFORCEMENT LEARNING
# ==============================================================================

class GridSimulateInput(BaseModel):
    initial_soc: float = Field(0.40, ge=0.10, le=0.95, description="Initial Battery State of Charge (0.10 to 0.95)")
    weather_scenario: str = Field("balanced", description="Scenario: 'balanced', 'sunny_high_solar', 'windy_storm'")


class GridStepInput(BaseModel):
    solar_mw: float = Field(..., ge=0, description="Current solar generation MW")
    wind_mw: float = Field(..., ge=0, description="Current wind generation MW")
    load_mw: float = Field(..., ge=0, description="Current grid demand load MW")
    battery_soc: float = Field(0.40, ge=0.10, le=0.95, description="Current Battery SoC (0.10 to 0.95)")
    tariff_eur: Optional[float] = Field(None, ge=0, description="Current electricity tariff €/MWh")
    hour: Optional[int] = Field(None, ge=0, le=23, description="Current UTC hour (0-23)")


@app.post("/grid/simulate")
def simulate_grid(data: GridSimulateInput):
    """Simulates a complete 24-hour smart grid dispatch cycle using the trained Q-learning RL agent."""
    if not smart_grid_available:
        raise HTTPException(status_code=503, detail="Smart grid RL module is unavailable.")
    try:
        return simulate_smart_grid_24h(initial_soc=data.initial_soc, weather_condition=data.weather_scenario)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/grid/dispatch-step")
def dispatch_step(data: GridStepInput):
    """Evaluates single-step real-time smart grid dispatch action using trained RL agent."""
    if not smart_grid_available or grid_agent is None:
        raise HTTPException(status_code=503, detail="Smart grid RL agent is unavailable.")

    env = SmartGridEnv()
    env.reset(data.battery_soc)

    now_utc = datetime.now(timezone.utc)
    hour = data.hour if data.hour is not None else now_utc.hour
    tariff = data.tariff_eur if data.tariff_eur is not None else env.get_dynamic_tariff(hour)

    state = env.discretize_state(data.solar_mw, data.wind_mw, data.load_mw, data.battery_soc, tariff, hour)
    action = grid_agent.choose_action(state, epsilon=0.0)

    next_soc, reward, g_import, g_export, info = env.step(action, data.solar_mw, data.wind_mw, data.load_mw, tariff)

    if action == 1:
        rec = "Charging battery to absorb clean surplus renewable energy and prevent export curtailment."
    elif action == 2:
        rec = f"Discharging battery at peak rate to offset expensive grid electricity (€{tariff}/MWh)."
    elif action == 3:
        rec = "Conserving battery storage with moderate peak-shaving dispatch for evening demand spikes."
    else:
        rec = "System balanced or idle; renewable generation is feeding directly to meet demand."

    return {
        "hour": f"{hour:02d}:00",
        "action_id": action,
        "action_name": info["action_name"],
        "recommendation": rec,
        "battery_flow_mw": info["battery_flow_mw"],
        "previous_soc_pct": round(data.battery_soc * 100.0, 1),
        "next_soc_pct": round(next_soc * 100.0, 1),
        "grid_import_mw": g_import,
        "grid_export_mw": g_export,
        "tariff_eur": tariff,
        "step_cost_eur": round(info["import_cost_eur"] - info["export_revenue_eur"], 2),
        "instant_savings_eur": info["savings_eur"],
        "baseline_unmanaged_cost_eur": info["baseline_net_cost_eur"]
    }


@app.get("/grid/benchmark")
def get_grid_benchmark():
    """Returns comparative benchmark between Unmanaged, Greedy Rule-Based, and RL Agent dispatch."""
    if not smart_grid_available or grid_agent is None:
        raise HTTPException(status_code=503, detail="Smart grid RL agent is unavailable.")
    try:
        return evaluate_grid_controllers(grid_agent)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==============================================================================
# PILLAR 4: PREDICTIVE MAINTENANCE FOR SOLAR PANELS USING COMPUTER VISION (CV)
# ==============================================================================

class PanelInspectInput(BaseModel):
    image_base64: Optional[str] = Field(None, description="Base64-encoded image string")
    sample_name: Optional[str] = Field(None, description="Sample benchmark image: 'clean', 'dust', 'crack', 'hotspot', 'delamination'")


@app.post("/cv/inspect-panel")
def inspect_panel_json(data: PanelInspectInput):
    """Inspects a solar panel image from base64 string or benchmark sample name."""
    if not solar_cv_available:
        raise HTTPException(status_code=503, detail="Solar panel CV module is unavailable.")

    raw_bytes = None
    if data.sample_name:
        name = data.sample_name.lower().strip()
        if name not in CLASS_NAMES:
            raise HTTPException(status_code=400, detail=f"Unknown sample name '{name}'. Choose from: {CLASS_NAMES}")
        p = os.path.join(SAMPLE_DIR, f"sample_{name}.png")
        if not os.path.exists(p):
            raise HTTPException(status_code=404, detail="Sample image not found.")
        with open(p, "rb") as f:
            raw_bytes = f.read()

    elif data.image_base64:
        b64_str = data.image_base64
        if "," in b64_str:
            b64_str = b64_str.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(b64_str)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {e}")

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Please provide either 'image_base64' or 'sample_name'.")

    try:
        return inspect_panel_image(raw_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CV analysis processing error: {e}")


@app.post("/cv/upload")
async def inspect_panel_upload(request: Request):
    """Inspects a solar panel image uploaded directly."""
    if not solar_cv_available:
        raise HTTPException(status_code=503, detail="Solar panel CV module is unavailable.")
    try:
        contents = await request.body()
        return inspect_panel_image(contents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process image: {e}")


@app.get("/cv/samples")
def get_cv_samples():
    """Returns list of available sample benchmark images for 1-click inspection."""
    if not solar_cv_available:
        raise HTTPException(status_code=503, detail="Solar panel CV module is unavailable.")
    return [
        {
            "name": c,
            "label": CLASS_LABELS[c],
            "image_url": f"img/solar_panels/sample_{c}.png"
        }
        for c in CLASS_NAMES
    ]


WEBSITE_DIR = os.path.join(BASE_DIR, "website")
if os.path.isdir(WEBSITE_DIR):
    app.mount("/", StaticFiles(directory=WEBSITE_DIR, html=True), name="website")

