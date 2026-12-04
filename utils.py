"""
utils.py - shared constants, preprocessing and feature engineering used by
both train_model.py and app.py (so the saved pipeline can be unpickled).
"""
import numpy as np
import pandas as pd

TARGET = "Fuel_Consumption_L100km"
ID_COL = "Trip_ID"

CATEGORICAL = ["Vehicle_Type", "Road_Condition", "Weather", "AC_Usage", "Driver_Behavior"]
NUMERIC_RAW = [
    "Engine_Capacity_L", "Vehicle_Age_Years", "Kerb_Weight_kg", "Payload_kg",
    "Speed_kmph", "Engine_RPM", "Engine_Load_pct", "Acceleration_ms2",
    "Road_Gradient_pct", "Ambient_Temp_C", "Idle_Time_pct", "Tyre_Pressure_psi",
    "Trip_Distance_km",
]
ENGINEERED = ["Gross_Weight_kg", "Payload_Ratio", "Power_Demand_Index", "RPM_Deviation"]
NUMERIC = NUMERIC_RAW + ENGINEERED
FEATURES = CATEGORICAL + NUMERIC_RAW  # raw inputs expected from user / CSV

VEHICLE_TYPES = ["Light Truck", "Medium Truck", "Heavy Truck", "Trailer", "Bus", "Tanker", "Dump Truck"]
ROAD_CONDITIONS = ["Highway", "Urban", "Rural", "Hilly", "Off-road"]
WEATHERS = ["Clear", "Rainy", "Windy", "Foggy", "Snow"]
DRIVERS = ["Eco", "Normal", "Aggressive"]

# Typical maximum payload per vehicle class (used for Payload_Ratio)
MAX_PAYLOAD = {
    "Light Truck": 4000, "Medium Truck": 9000, "Heavy Truck": 16000, "Trailer": 26000,
    "Bus": 6500, "Tanker": 22000, "Dump Truck": 20000,
}

# Default "typical" inputs per vehicle class (used by the app's prediction form)
VEHICLE_DEFAULTS = {
    "Light Truck":  dict(Engine_Capacity_L=3.8,  Kerb_Weight_kg=4200,  Payload_kg=2500),
    "Medium Truck": dict(Engine_Capacity_L=6.0,  Kerb_Weight_kg=7500,  Payload_kg=5500),
    "Heavy Truck":  dict(Engine_Capacity_L=9.5,  Kerb_Weight_kg=11000, Payload_kg=10000),
    "Trailer":      dict(Engine_Capacity_L=12.0, Kerb_Weight_kg=16000, Payload_kg=16000),
    "Bus":          dict(Engine_Capacity_L=8.0,  Kerb_Weight_kg=12500, Payload_kg=4000),
    "Tanker":       dict(Engine_Capacity_L=11.5, Kerb_Weight_kg=14000, Payload_kg=14000),
    "Dump Truck":   dict(Engine_Capacity_L=10.5, Kerb_Weight_kg=14000, Payload_kg=13000),
}


def clean_data(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Data preprocessing module: duplicates, invalid values, outliers, missing values."""
    df = df.copy()
    n0 = len(df)
    df = df.drop_duplicates()
    n_dup = n0 - len(df)
    # invalid sensor values
    df = df[(df["Speed_kmph"] > 0) | df["Speed_kmph"].isna()]
    n_inv = n0 - n_dup - len(df)
    # target outliers (IQR, 3x fence - removes logging errors only)
    q1, q3 = df[TARGET].quantile([0.25, 0.75])
    iqr = q3 - q1
    df = df[(df[TARGET] >= q1 - 3 * iqr) & (df[TARGET] <= q3 + 3 * iqr)]
    n_out = n0 - n_dup - n_inv - len(df)
    # missing values: numeric -> median, categorical -> mode
    for c in NUMERIC_RAW:
        if c in df and df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    for c in CATEGORICAL:
        if c in df and df[c].isna().any():
            df[c] = df[c].fillna(df[c].mode()[0])
    if verbose:
        print(f"  removed duplicates: {n_dup}, invalid speed rows: {n_inv}, target outliers: {n_out}")
        print(f"  rows after cleaning: {len(df)}")
    return df.reset_index(drop=True)


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering - applied inside the sklearn pipeline."""
    X = X.copy()
    X["Gross_Weight_kg"] = X["Kerb_Weight_kg"] + X["Payload_kg"]
    cap = X["Vehicle_Type"].map(MAX_PAYLOAD).fillna(12000)
    X["Payload_Ratio"] = X["Payload_kg"] / cap
    X["Power_Demand_Index"] = (X["Gross_Weight_kg"] / 1000) * (1 + X["Road_Gradient_pct"].clip(lower=0) / 10) \
        * (1 + X["Acceleration_ms2"])
    X["RPM_Deviation"] = (X["Engine_RPM"] - 1400).abs()
    return X


def mape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
