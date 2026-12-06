"""
RenewableAI - India Solar Weather Preprocessing Pipeline
Enriches historical Indian solar time-series with real meteorological weather variables:
- Global Horizontal Solar Radiation (GHI in W/m²) from Open-Meteo India RE hubs
- Ambient Temperature (°C)
- Cloud Cover Percentage (%)
- Solar Elevation Angle (degrees) for Central India (22.5937° N, 78.9629° E)
"""

import os
import numpy as np
import pandas as pd


def generate_solar_weather_dataset(
    input_file="solar_clean.csv",
    raw_india_file="india_energy_hourly.csv",
    output_file="solar_weather_clean.csv",
):
    print("Loading base India solar dataset...")
    df = pd.read_csv(input_file)
    df["utc_timestamp"] = pd.to_datetime(df["utc_timestamp"], utc=True)
    df["ist_timestamp"] = pd.to_datetime(df["ist_timestamp"])
    df = df.sort_values("utc_timestamp").reset_index(drop=True)

    lat_rad = np.radians(22.5937)  # Central India centroid latitude
    lon_deg = 78.9629              # Central India centroid longitude

    day_of_year = df["utc_timestamp"].dt.day_of_year
    hour_utc = df["utc_timestamp"].dt.hour + df["utc_timestamp"].dt.minute / 60.0

    # Solar declination angle
    gamma = 2 * np.pi * (day_of_year - 1) / 365.0
    declination = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
    )

    # Equation of time and solar hour angle
    eq_time = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
    )
    time_offset = eq_time + 4 * lon_deg
    true_solar_time = hour_utc * 60.0 + time_offset
    hour_angle = np.radians((true_solar_time / 4.0) - 180.0)

    # Solar zenith and elevation
    cos_zenith = np.sin(lat_rad) * np.sin(declination) + np.cos(lat_rad) * np.cos(declination) * np.cos(hour_angle)
    elevation = np.degrees(np.arcsin(np.clip(cos_zenith, -1.0, 1.0)))

    # Merge real Open-Meteo meteorological variables for India
    if os.path.exists(raw_india_file):
        raw_df = pd.read_csv(
            raw_india_file,
            usecols=["utc_timestamp", "solar_radiation", "temperature", "cloud_cover"],
        )
        raw_df["utc_timestamp"] = pd.to_datetime(raw_df["utc_timestamp"], utc=True)
        df = pd.merge(df, raw_df, on="utc_timestamp", how="left")
    else:
        raise FileNotFoundError(f"Expected India raw dataset at {raw_india_file}")

    df["solar_radiation"] = np.round(df["solar_radiation"].fillna(0.0), 1)
    df["temperature"] = np.round(df["temperature"].fillna(25.0), 1)
    df["cloud_cover"] = np.round(df["cloud_cover"].fillna(20.0), 1)
    df["solar_elevation"] = np.round(elevation, 1)

    # Use IST local time features for India grid operations
    df["hour"] = df["ist_timestamp"].dt.hour
    df["month"] = df["ist_timestamp"].dt.month
    df["dayofweek"] = df["ist_timestamp"].dt.dayofweek

    df.to_csv(output_file, index=False)
    print(f"Created {output_file} with {len(df)} records.")
    print("Features: solar_radiation (W/m²), temperature (°C), cloud_cover (%), solar_elevation (°), hour (IST), month")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_p = os.path.join(base_dir, "solar_clean.csv")
    raw_p = os.path.join(base_dir, "india_energy_hourly.csv")
    output_p = os.path.join(base_dir, "solar_weather_clean.csv")
    generate_solar_weather_dataset(input_p, raw_p, output_p)
