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

bad_values = [
    "",
    "na",
    "n/a",
    "null",
    "none",
    "nan",
    "tbd",
    "error",
    "corrupt_sensor",
    "missing",
    "err_read",
    "--",
    "unknown",
]


def clean_number(value):
    if pd.isna(value):
        return np.nan

    text = str(value).strip()
    if text.lower() in bad_values:
        return np.nan

    text = text.replace("units", "").replace("MW", "").strip()

    if text.endswith(",0") and "." in text:
        text = text[:-2]
    elif "," in text and "." not in text:
        text = text.replace(",", ".")

    try:
        return float(text)
    except ValueError:
        return np.nan


def clean_weekend(value):
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower()
    if text in ["1", "1.0", "yes", "true"]:
        return 1.0
    if text in ["0", "0.0", "no", "false"]:
        return 0.0
    return np.nan


def clean_zone(value):
    if pd.isna(value):
        return "unknown"

    text = str(value).strip().lower()
    if text in bad_values:
        return "unknown"
    return text


def clean_data(df):
    data = df.copy()

    if "record_id" in data.columns:
        data = data.drop(columns=["record_id"])
    if "peak_load_mw" in data.columns:
        data = data.drop(columns=["peak_load_mw"])

    for col in number_cols:
        if col in data.columns:
            data[col] = data[col].apply(clean_number)

    if "is_weekend" in data.columns:
        data["is_weekend"] = data["is_weekend"].apply(clean_weekend)

    if "substation_zone" in data.columns:
        data["substation_zone"] = data["substation_zone"].apply(clean_zone)

    return data


def train_gridvolt(X_train, y_train):
    train_x = X_train.reset_index(drop=True).copy()
    train_y = pd.Series(y_train).reset_index(drop=True).apply(clean_number)

    valid_rows = train_y.notna()
    train_x = train_x[valid_rows].copy()
    train_y = train_y[valid_rows].copy()

    train_x["peak_load_mw_clean"] = train_y
    train_x = train_x.drop_duplicates().reset_index(drop=True)
    train_y = train_x["peak_load_mw_clean"]
    train_x = train_x.drop(columns=["peak_load_mw_clean"])

    X = clean_data(train_x)

    limits = {}
    medians = {}

    for col in number_cols:
        if col in X.columns:
            low = X[col].quantile(0.02)
            high = X[col].quantile(0.98)
            limits[col] = (low, high)

            if not pd.isna(low) and not pd.isna(high):
                X[col] = X[col].clip(lower=low, upper=high)

            med = X[col].median()
            if pd.isna(med):
                med = 0.0
            medians[col] = float(med)
            X[col] = X[col].fillna(medians[col])

    if "is_weekend" in X.columns:
        med = X["is_weekend"].median()
        if pd.isna(med):
            med = 0.0
        medians["is_weekend"] = float(med)
        X["is_weekend"] = X["is_weekend"].fillna(medians["is_weekend"])

    if "substation_zone" in X.columns:
        X = pd.get_dummies(X, columns=["substation_zone"], dtype=float)

    train_columns = list(X.columns)

    reg = LinearRegression()
    reg.fit(X, train_y)

    model_gv = {
        "model": reg,
        "limits": limits,
        "medians": medians,
        "columns": train_columns,
    }
    return model_gv


def predict_gridvolt(model, X_test):
    X = clean_data(X_test)

    for col in model["limits"]:
        if col in X.columns:
            low, high = model["limits"][col]
            if not pd.isna(low) and not pd.isna(high):
                X[col] = X[col].clip(lower=low, upper=high)
            X[col] = X[col].fillna(model["medians"][col])

    if "is_weekend" in X.columns and "is_weekend" in model["medians"]:
        X["is_weekend"] = X["is_weekend"].fillna(model["medians"]["is_weekend"])

    if "substation_zone" in X.columns:
        X = pd.get_dummies(X, columns=["substation_zone"], dtype=float)

    X = X.reindex(columns=model["columns"], fill_value=0.0)
    X = X.fillna(0.0)

    preds_gv = model["model"].predict(X)
    return np.array(preds_gv, dtype=float)
