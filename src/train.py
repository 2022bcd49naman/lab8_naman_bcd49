import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Place housing.csv in data/ and track with DVC."
        )
    return pd.read_csv(csv_path)


def train_and_evaluate(df: pd.DataFrame):
    # Columns as they appear in data/housing.csv
    # We ignore the categorical "ocean_proximity" column for this simple model.
    feature_cols = [
        "longitude",
        "latitude",
        "housing_median_age",
        "total_rooms",
        "total_bedrooms",
        "population",
        "households",
        "median_income",
    ]
    target_col = "median_house_value"

    X = df[feature_cols].values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    # Older versions of scikit-learn do not support the `squared` argument.
    # Compute RMSE manually from MSE for compatibility.
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)

    metrics = {
        "rmse": float(rmse),
        "r2": float(r2),
        "train_size": int(X_train.shape[0]),
        "test_size": int(X_test.shape[0]),
        "total_size": int(X.shape[0]),
    }

    return model, metrics


def main():
    data_path = Path("data") / "housing.csv"
    df = load_data(data_path)
    model, metrics = train_and_evaluate(df)

    # Save model
    joblib.dump(model, "model.joblib")

    # Save metrics for CI and DVC
    metrics_path = Path("metrics.json")
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete. Metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()


