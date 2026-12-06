import json
import os
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def evaluate_models(csv_file, profile_col, target_col, energy_name):
    print(f"--- Evaluating India {energy_name} Models ---")
    df = pd.read_csv(csv_file)
    df["utc_timestamp"] = pd.to_datetime(df["utc_timestamp"], utc=True)
    df["ist_timestamp"] = pd.to_datetime(df["ist_timestamp"])
    df = df.sort_values("utc_timestamp").reset_index(drop=True)

    # Engineered temporal features (IST local grid time)
    df["hour"] = df["ist_timestamp"].dt.hour
    df["month"] = df["ist_timestamp"].dt.month
    df["dayofweek"] = df["ist_timestamp"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12.0)

    # Chronological 80/20 split
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    y_train = train_df[target_col]
    y_test = test_df[target_col]

    # Baseline Dummy
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(train_df[[profile_col]], y_train)
    b_preds = baseline.predict(test_df[[profile_col]])
    base_mae = mean_absolute_error(y_test, b_preds)

    # Feature sets
    feature_sets = {
        "Single Feature (Profile Only)": [profile_col],
        "Profile + Engineered Temporal": [
            profile_col, "hour_sin", "hour_cos", "month_sin", "month_cos", "dayofweek"
        ],
    }

    results = []

    for feat_name, features in feature_sets.items():
        X_tr = train_df[features]
        X_te = test_df[features]

        # 1. Ridge Regression (Linear)
        linear = Ridge(alpha=1.0)
        linear.fit(X_tr, y_train)
        l_preds = linear.predict(X_te)
        results.append({
            "energy": energy_name,
            "feature_set": feat_name,
            "model": "Ridge Linear Regression",
            "features": features,
            "mae": round(float(mean_absolute_error(y_test, l_preds)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, l_preds))), 2),
            "r2": round(float(r2_score(y_test, l_preds)), 4),
            "baseline_mae": round(float(base_mae), 2),
        })

        # 2. HistGradientBoosting (Fast GBDT)
        gb = HistGradientBoostingRegressor(random_state=42, max_iter=100)
        gb.fit(X_tr, y_train)
        gb_preds = gb.predict(X_te)
        results.append({
            "energy": energy_name,
            "feature_set": feat_name,
            "model": "Gradient Boosting (HistGBDT)",
            "features": features,
            "mae": round(float(mean_absolute_error(y_test, gb_preds)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, gb_preds))), 2),
            "r2": round(float(r2_score(y_test, gb_preds)), 4),
            "baseline_mae": round(float(base_mae), 2),
        })

        # 3. Random Forest (100 estimators, leaf=2)
        rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_train)
        rf_preds = rf.predict(X_te)
        results.append({
            "energy": energy_name,
            "feature_set": feat_name,
            "model": "Random Forest Regressor",
            "features": features,
            "mae": round(float(mean_absolute_error(y_test, rf_preds)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, rf_preds))), 2),
            "r2": round(float(r2_score(y_test, rf_preds)), 4),
            "baseline_mae": round(float(base_mae), 2),
            "feature_importances": {
                feat: round(float(imp), 4)
                for feat, imp in zip(features, rf.feature_importances_)
            },
        })

    # Hourly and monthly trends (IST)
    hourly_avg = df.groupby(df["ist_timestamp"].dt.hour)[target_col].mean().round(2).to_dict()
    monthly_avg = df.groupby(df["ist_timestamp"].dt.month)[target_col].mean().round(2).to_dict()

    return results, hourly_avg, monthly_avg


def evaluate_weather_solar_models(csv_file="solar_weather_clean.csv", target_col="IN_solar_generation_actual"):
    print("--- Evaluating India Solar Weather-Driven Models ---")
    df = pd.read_csv(csv_file)
    df["utc_timestamp"] = pd.to_datetime(df["utc_timestamp"], utc=True)
    df = df.sort_values("utc_timestamp").reset_index(drop=True)

    features = ["solar_radiation", "temperature", "cloud_cover", "solar_elevation", "hour", "month"]
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    y_train = train_df[target_col]
    y_test = test_df[target_col]

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(train_df[features], y_train)
    b_preds = baseline.predict(test_df[features])
    base_mae = mean_absolute_error(y_test, b_preds)

    results = []

    # 1. Ridge
    linear = Ridge(alpha=1.0)
    linear.fit(train_df[features], y_train)
    l_preds = linear.predict(test_df[features])
    results.append({
        "energy": "Solar",
        "feature_set": "Direct Meteorological Weather Data (GHI, Temp, Clouds)",
        "model": "Ridge Linear Regression",
        "features": features,
        "mae": round(float(mean_absolute_error(y_test, l_preds)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, l_preds))), 2),
        "r2": round(float(r2_score(y_test, l_preds)), 4),
        "baseline_mae": round(float(base_mae), 2),
    })

    # 2. HistGradientBoosting
    gb = HistGradientBoostingRegressor(random_state=42, max_iter=100)
    gb.fit(train_df[features], y_train)
    gb_preds = gb.predict(test_df[features])
    results.append({
        "energy": "Solar",
        "feature_set": "Direct Meteorological Weather Data (GHI, Temp, Clouds)",
        "model": "Gradient Boosting (HistGBDT)",
        "features": features,
        "mae": round(float(mean_absolute_error(y_test, gb_preds)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, gb_preds))), 2),
        "r2": round(float(r2_score(y_test, gb_preds)), 4),
        "baseline_mae": round(float(base_mae), 2),
    })

    # 3. Random Forest (Weather-Driven)
    rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=42, n_jobs=-1)
    rf.fit(train_df[features], y_train)
    rf_preds = rf.predict(test_df[features])
    results.append({
        "energy": "Solar",
        "feature_set": "Direct Meteorological Weather Data (GHI, Temp, Clouds)",
        "model": "Random Forest Regressor (Weather-Driven)",
        "features": features,
        "mae": round(float(mean_absolute_error(y_test, rf_preds)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, rf_preds))), 2),
        "r2": round(float(r2_score(y_test, rf_preds)), 4),
        "baseline_mae": round(float(base_mae), 2),
        "feature_importances": {
            feat: round(float(imp), 4)
            for feat, imp in zip(features, rf.feature_importances_)
        },
    })

    return results


if __name__ == "__main__":
    solar_results, solar_hourly, solar_monthly = evaluate_models(
        os.path.join(BASE_DIR, "solar_clean.csv"),
        "IN_solar_profile",
        "IN_solar_generation_actual",
        "Solar",
    )
    solar_weather_results = evaluate_weather_solar_models(
        os.path.join(BASE_DIR, "solar_weather_clean.csv"),
        "IN_solar_generation_actual",
    )
    wind_results, wind_hourly, wind_monthly = evaluate_models(
        os.path.join(BASE_DIR, "wind_clean.csv"),
        "IN_wind_profile",
        "IN_wind_generation_actual",
        "Wind",
    )

    all_results = {
        "region": "India (Grid-India / NLDC)",
        "timezone": "IST (UTC+05:30)",
        "records": 12984,
        "comparison": solar_results + solar_weather_results + wind_results,
        "historical_trends": {
            "solar_hourly": solar_hourly,
            "wind_hourly": wind_hourly,
            "solar_monthly": solar_monthly,
            "wind_monthly": wind_monthly,
        },
    }

    json_path = os.path.join(BASE_DIR, "model_comparison_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\nIndia model evaluation and comparison completed successfully!")
    print(f"Saved {json_path}")
