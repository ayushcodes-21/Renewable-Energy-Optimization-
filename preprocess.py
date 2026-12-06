"""
RenewableAI - India Solar & Wind Preprocessing Pipeline
Prepares clean hourly solar and wind datasets from Grid-India time-series data.
"""

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(BASE_DIR, "india_energy_hourly.csv")

print("Loading India national grid dataset...")

columns = [
    "utc_timestamp",
    "ist_timestamp",
    "IN_solar_profile",
    "IN_solar_generation_actual",
    "IN_wind_profile",
    "IN_wind_generation_actual",
]

df = pd.read_csv(FILE, usecols=columns)

# Convert timestamps
df["utc_timestamp"] = pd.to_datetime(
    df["utc_timestamp"], utc=True, errors="coerce"
)
df["ist_timestamp"] = pd.to_datetime(
    df["ist_timestamp"], errors="coerce"
)

# Sort chronologically
df = df.dropna(subset=["utc_timestamp", "ist_timestamp"])
df = df.sort_values("utc_timestamp")

# Prepare solar dataset
solar_df = df[
    ["utc_timestamp", "ist_timestamp", "IN_solar_profile",
     "IN_solar_generation_actual"]
].dropna().copy()

# Prepare wind dataset
wind_df = df[
    ["utc_timestamp", "ist_timestamp", "IN_wind_profile",
     "IN_wind_generation_actual"]
].dropna().copy()

print("\nINDIA SOLAR DATASET")
print("Rows:", len(solar_df))
print("Missing values:")
print(solar_df.isnull().sum())

print("\nINDIA WIND DATASET")
print("Rows:", len(wind_df))
print("Missing values:")
print(wind_df.isnull().sum())

print("\nINDIA SOLAR PROFILE RANGE")
print(solar_df["IN_solar_profile"].describe())

print("\nINDIA WIND PROFILE RANGE")
print(wind_df["IN_wind_profile"].describe())

# Save clean datasets
solar_df.to_csv(os.path.join(BASE_DIR, "solar_clean.csv"), index=False)
wind_df.to_csv(os.path.join(BASE_DIR, "wind_clean.csv"), index=False)

print("\nIndia preprocessing completed successfully!")
print("Created solar_clean.csv")
print("Created wind_clean.csv")
