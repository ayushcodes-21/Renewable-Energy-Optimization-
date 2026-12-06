import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def train_model(file_name, feature, target, model_name):
    print(f"\n{'='*45}")
    print(f"Training {model_name} model (India Grid Data)")
    print(f"{'='*45}")

    df = pd.read_csv(os.path.join(BASE_DIR, file_name))

    X = df[[feature]]
    y = df[target]

    # Chronological split: first 80% for training, final 20% for testing
    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=2,
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)
    baseline_mae = mean_absolute_error(y_test, baseline_predictions)

    print("\nRandom Forest Results:")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    print("\nBaseline Mean Model:")
    print("MAE:", round(baseline_mae, 2))

    out_path = os.path.join(BASE_DIR, model_name)
    joblib.dump(model, out_path, compress=3)
    print("\nModel saved:", out_path)

    return model


def train_weather_solar_model():
    print(f"\n{'='*45}")
    print("Training India Solar Weather Model (GHI, Temp, Clouds, Elevation)")
    print(f"{'='*45}")

    df = pd.read_csv(os.path.join(BASE_DIR, "solar_weather_clean.csv"))
    features = [
        "solar_radiation",
        "temperature",
        "cloud_cover",
        "solar_elevation",
        "hour",
        "month",
    ]
    target = "IN_solar_generation_actual"

    split_index = int(len(df) * 0.8)
    X_train = df[features].iloc[:split_index]
    X_test = df[features].iloc[split_index:]
    y_train = df[target].iloc[:split_index]
    y_test = df[target].iloc[split_index:]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=3,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\nIndia Solar Weather Random Forest Results:")
    print("MAE:", round(mae, 2), "MW")
    print("RMSE:", round(rmse, 2), "MW")
    print("R2 Score:", round(r2, 4))

    out_path = os.path.join(BASE_DIR, "solar_weather_model.pkl")
    joblib.dump(model, out_path, compress=3)
    print("Saved", out_path)
    return model


if __name__ == "__main__":
    solar_model = train_model(
        "solar_clean.csv",
        "IN_solar_profile",
        "IN_solar_generation_actual",
        "solar_model.pkl",
    )
    solar_weather_model = train_weather_solar_model()
    wind_model = train_model(
        "wind_clean.csv",
        "IN_wind_profile",
        "IN_wind_generation_actual",
        "wind_model.pkl",
    )
    print("\nAll India models (Solar Profile, Solar Weather, Wind) trained successfully!")
