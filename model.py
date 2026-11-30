import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

number_cols = [
    "ambient_temp_c",
    "relative_humidity_pct",
    "solar_irradiance_wm2",
    "industrial_activity_index",
    "voltage_kv",
    "power_factor",
    "hour_of_day",
]


def to_number(col):
    s = col.astype(str).str.strip()
    s = s.str.replace("units", "", regex=False)
    s = s.str.replace("MW", "", regex=False).str.strip()
    s = s.str.replace(",0$", "", regex=True)
    s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def clean_data(df):
    data = df.drop(columns=["record_id", "peak_load_mw"], errors="ignore").copy()

    for col in number_cols:
        if col in data.columns:
            data[col] = to_number(data[col])

    if "is_weekend" in data.columns:
        w = data["is_weekend"].astype(str).str.strip().str.lower()
        data["is_weekend"] = w.map({
            "1": 1.0, "1.0": 1.0, "yes": 1.0, "true": 1.0,
            "0": 0.0, "0.0": 0.0, "no": 0.0, "false": 0.0,
        })

    if "substation_zone" in data.columns:
        z = data["substation_zone"].astype(str).str.strip().str.lower()
        z = z.replace(["", "na", "n/a", "null", "none", "nan", "--"], "unknown")
        data["substation_zone"] = z
        data = pd.get_dummies(data, columns=["substation_zone"], dtype=float)

    return data


def train_gridvolt(X_train, y_train):
    X = X_train.reset_index(drop=True)
    y = to_number(pd.Series(y_train).reset_index(drop=True))

    X = X[y.notna()].copy()
    y = y[y.notna()].copy()

    X = clean_data(X)

    cols = [c for c in number_cols if c in X.columns]
    low = X[cols].quantile(0.02)
    high = X[cols].quantile(0.98)
    X[cols] = X[cols].clip(low, high, axis=1)

    medians = X.median().fillna(0.0)
    X = X.fillna(medians)

    model = LinearRegression()
    model.fit(X, y)

    return {
        "model": model,
        "cols": cols,
        "low": low,
        "high": high,
        "medians": medians,
        "columns": list(X.columns),
    }


def predict_gridvolt(model, X_test):
    X = clean_data(X_test)
    X = X.reindex(columns=model["columns"], fill_value=0.0)

    cols = model["cols"]
    X[cols] = X[cols].clip(model["low"], model["high"], axis=1)
    X = X.fillna(model["medians"]).fillna(0.0)

    return np.array(model["model"].predict(X), dtype=float)
