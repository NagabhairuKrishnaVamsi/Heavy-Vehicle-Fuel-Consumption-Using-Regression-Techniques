
import json
import os
import time
import warnings

import joblib
import sklearn
import xgboost
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from utils import (CATEGORICAL, FEATURES, NUMERIC, TARGET, add_features,
                   clean_data, mape)

warnings.filterwarnings("ignore")

DATA_PATH = "data/heavy_vehicle_fuel_data.csv"
EDA_DIR, MET_DIR, MODEL_DIR = "plots/eda", "plots/metrics", "models"
for d in (EDA_DIR, MET_DIR, MODEL_DIR):
    os.makedirs(d, exist_ok=True)

# ---- consistent, colour-blind-validated palette ----
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COLORS = {"AdaBoost": PALETTE[0], "Gradient Boosting": PALETTE[1], "XGBoost": PALETTE[2]}
SEQ = "Blues"
sns.set_theme(style="whitegrid", rc={
    "axes.edgecolor": "#c9c8c2", "grid.color": "#ecebe7", "axes.titleweight": "bold",
    "axes.titlesize": 13, "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
    "ytick.color": "#52514e", "figure.dpi": 110, "savefig.bbox": "tight",
})


def save(fig, folder, name):
    path = os.path.join(folder, name)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  saved {path}")


# =====================================================================
# 1. LOAD
# =====================================================================
print("\n[1] Loading data ...")
raw = pd.read_csv(DATA_PATH)
print(f"  shape: {raw.shape}")

# =====================================================================
# 2. EDA (10 plots)
# =====================================================================
print("\n[2] Exploratory Data Analysis ...")

# EDA 1 - missing values (raw data)
miss = raw.isna().sum()
miss = miss[miss > 0].sort_values()
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(miss.index, miss.values, color=PALETTE[0], height=0.6)
for i, v in enumerate(miss.values):
    ax.text(v + 1, i, str(v), va="center", fontsize=9, color="#52514e")
ax.set_title("EDA 1 - Missing Values per Column (raw data)")
ax.set_xlabel("Missing count")
save(fig, EDA_DIR, "01_missing_values.png")

df = clean_data(raw)  # cleaned copy for the rest of EDA

# EDA 2 - target distribution
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.histplot(df[TARGET], bins=50, kde=True, color=PALETTE[0], ax=ax)
ax.axvline(df[TARGET].mean(), color="#0b0b0b", ls="--", lw=1.2, label=f"Mean {df[TARGET].mean():.1f}")
ax.axvline(df[TARGET].median(), color="#52514e", ls=":", lw=1.2, label=f"Median {df[TARGET].median():.1f}")
ax.set_title("EDA 2 - Distribution of Fuel Consumption (L/100 km)")
ax.set_xlabel("Fuel consumption (L/100 km)")
ax.legend()
save(fig, EDA_DIR, "02_target_distribution.png")

# EDA 3 - correlation heatmap
num_df = add_features(df)[NUMERIC + [TARGET]]
corr = num_df.corr()
fig, ax = plt.subplots(figsize=(13, 10))
sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"size": 7}, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.7})
ax.set_title("EDA 3 - Correlation Heatmap of Numeric Features")
save(fig, EDA_DIR, "03_correlation_heatmap.png")

# EDA 4 - fuel by vehicle type
order = df.groupby("Vehicle_Type")[TARGET].median().sort_values().index
fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=df, x="Vehicle_Type", y=TARGET, order=order, color=PALETTE[0],
            width=0.55, fliersize=2, ax=ax)
ax.set_title("EDA 4 - Fuel Consumption by Vehicle Type")
ax.set_xlabel("")
ax.set_ylabel("L/100 km")
save(fig, EDA_DIR, "04_fuel_by_vehicle_type.png")

# EDA 5 - fuel by road condition
order = df.groupby("Road_Condition")[TARGET].median().sort_values().index
fig, ax = plt.subplots(figsize=(9, 5))
sns.violinplot(data=df, x="Road_Condition", y=TARGET, order=order, color=PALETTE[2],
               inner="quartile", cut=0, ax=ax)
ax.set_title("EDA 5 - Fuel Consumption by Road Condition")
ax.set_xlabel("")
ax.set_ylabel("L/100 km")
save(fig, EDA_DIR, "05_fuel_by_road_condition.png")

# EDA 6 - speed vs fuel (U-shaped efficiency curve), coloured by payload
fig, ax = plt.subplots(figsize=(9, 5))
sc = ax.scatter(df["Speed_kmph"], df[TARGET], c=df["Payload_kg"], cmap=SEQ, s=10, alpha=0.7)
plt.colorbar(sc, ax=ax, label="Payload (kg)")
bins = pd.cut(df["Speed_kmph"], bins=np.arange(0, 125, 10))
trend = df.groupby(bins, observed=True)[TARGET].mean()
ax.plot([b.mid for b in trend.index], trend.values, color=PALETTE[1], lw=2.5, marker="o", label="Mean per 10 km/h")
ax.set_title("EDA 6 - Speed vs Fuel Consumption")
ax.set_xlabel("Speed (km/h)")
ax.set_ylabel("L/100 km")
ax.legend()
save(fig, EDA_DIR, "06_speed_vs_fuel.png")

# EDA 7 - payload vs fuel with regression line per broad class
fig, ax = plt.subplots(figsize=(9, 5))
sns.regplot(data=df, x="Payload_kg", y=TARGET, scatter_kws={"s": 8, "alpha": 0.35, "color": PALETTE[0]},
            line_kws={"color": PALETTE[1], "lw": 2.5}, ax=ax)
ax.set_title("EDA 7 - Payload vs Fuel Consumption (with linear trend)")
ax.set_xlabel("Payload (kg)")
ax.set_ylabel("L/100 km")
save(fig, EDA_DIR, "07_payload_vs_fuel.png")

# EDA 8 - mean fuel: driver behaviour x weather heatmap
pv = df.pivot_table(index="Driver_Behavior", columns="Weather", values=TARGET, aggfunc="mean")
pv = pv.loc[["Eco", "Normal", "Aggressive"], ["Clear", "Foggy", "Rainy", "Windy", "Snow"]]
fig, ax = plt.subplots(figsize=(8, 4))
sns.heatmap(pv, annot=True, fmt=".1f", cmap=SEQ, linewidths=1, ax=ax, cbar_kws={"label": "Mean L/100 km"})
ax.set_title("EDA 8 - Mean Fuel by Driver Behaviour and Weather")
ax.set_xlabel("")
ax.set_ylabel("")
save(fig, EDA_DIR, "08_driver_weather_heatmap.png")

# EDA 9 - engine load vs RPM hexbin coloured by mean fuel
fig, ax = plt.subplots(figsize=(9, 5))
hb = ax.hexbin(df["Engine_RPM"], df["Engine_Load_pct"], C=df[TARGET], reduce_C_function=np.mean,
               gridsize=30, cmap=SEQ, mincnt=2)
plt.colorbar(hb, ax=ax, label="Mean L/100 km")
ax.set_title("EDA 9 - Engine RPM vs Engine Load (colour = mean fuel)")
ax.set_xlabel("Engine RPM")
ax.set_ylabel("Engine load (%)")
save(fig, EDA_DIR, "09_rpm_load_hexbin.png")

# EDA 10 - categorical feature counts
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, col in zip(axes.ravel(), ["Vehicle_Type", "Road_Condition", "Weather", "Driver_Behavior"]):
    vc = df[col].value_counts()
    ax.bar(vc.index, vc.values, color=PALETTE[0], width=0.6)
    ax.set_title(col.replace("_", " "), fontsize=11)
    ax.tick_params(axis="x", rotation=25)
    for i, v in enumerate(vc.values):
        ax.text(i, v + 10, str(v), ha="center", fontsize=8, color="#52514e")
fig.suptitle("EDA 10 - Distribution of Categorical Features", fontweight="bold", fontsize=14)
fig.tight_layout()
save(fig, EDA_DIR, "10_categorical_counts.png")

# =====================================================================
# 3. PREPROCESSING + SPLIT
# =====================================================================
print("\n[3] Preprocessing ...")
X, y = df[FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"  train: {X_train.shape}, test: {X_test.shape}")

preprocess = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
])


def make_pipeline(model):
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("prep", preprocess),
        ("model", model),
    ])


MODELS = {
    "AdaBoost": AdaBoostRegressor(
        estimator=DecisionTreeRegressor(max_depth=8, min_samples_leaf=3),
        n_estimators=300, learning_rate=0.05, loss="linear", random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.85, random_state=42),
    "XGBoost": XGBRegressor(
        n_estimators=700, learning_rate=0.04, max_depth=5, subsample=0.85, colsample_bytree=0.85,
        min_child_weight=3, reg_lambda=1.0, random_state=42, n_jobs=-1),
}

# =====================================================================
# 4-5. TRAIN + EVALUATE
# =====================================================================
print("\n[4] Training models ...")
results, preds, fitted, cv_scores = [], {}, {}, {}
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for name, model in MODELS.items():
    pipe = make_pipeline(model)
    t0 = time.time()
    pipe.fit(X_train, y_train)
    t_fit = time.time() - t0
    p = pipe.predict(X_test)
    cv = cross_val_score(make_pipeline(model), X_train, y_train, cv=kf, scoring="r2", n_jobs=-1)
    r = {
        "Model": name,
        "R2": r2_score(y_test, p),
        "MAE": mean_absolute_error(y_test, p),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, p))),
        "MAPE": mape(y_test, p),
        "CV_R2_mean": float(cv.mean()),
        "CV_R2_std": float(cv.std()),
        "Train_R2": r2_score(y_train, pipe.predict(X_train)),
        "Fit_time_s": t_fit,
    }
    results.append(r)
    preds[name], fitted[name], cv_scores[name] = p, pipe, cv
    print(f"  {name:18s} R2={r['R2']:.4f}  MAE={r['MAE']:.3f}  RMSE={r['RMSE']:.3f}  "
          f"MAPE={r['MAPE']:.2f}%  CV-R2={cv.mean():.4f}±{cv.std():.4f}")

res = pd.DataFrame(results).set_index("Model")
best_name = res["R2"].idxmax()
best = fitted[best_name]
print(f"\n  >>> Best model: {best_name} (R2 = {res.loc[best_name, 'R2']:.4f})")

# =====================================================================
# 6. METRIC PLOTS
# =====================================================================
print("\n[5] Metric plots ...")
names = list(res.index)
cols = [MODEL_COLORS[n] for n in names]

# M1 - R2 comparison
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(names, res["R2"], color=cols, width=0.55)
ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=10)
ax.set_ylim(min(res["R2"]) - 0.05, 1.0)
ax.set_title("Metric 1 - R² Score Comparison (test set)")
ax.set_ylabel("R²")
save(fig, MET_DIR, "01_r2_comparison.png")

# M2 - error metrics (small multiples, one axis each)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, m, unit in zip(axes, ["MAE", "RMSE", "MAPE"], ["L/100 km", "L/100 km", "%"]):
    bars = ax.bar(names, res[m], color=cols, width=0.55)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_title(f"{m} ({unit}) - lower is better", fontsize=11)
    ax.tick_params(axis="x", rotation=15)
fig.suptitle("Metric 2 - Error Metrics Comparison", fontweight="bold", fontsize=14)
fig.tight_layout()
save(fig, MET_DIR, "02_error_metrics.png")

# M3 - actual vs predicted (all models)
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
lims = [y_test.min() - 2, y_test.max() + 2]
for ax, n in zip(axes, names):
    ax.scatter(y_test, preds[n], s=9, alpha=0.5, color=MODEL_COLORS[n])
    ax.plot(lims, lims, color="#0b0b0b", ls="--", lw=1)
    ax.set_title(f"{n}  (R²={res.loc[n, 'R2']:.3f})", fontsize=11)
    ax.set_xlabel("Actual (L/100 km)")
axes[0].set_ylabel("Predicted (L/100 km)")
fig.suptitle("Metric 3 - Actual vs Predicted", fontweight="bold", fontsize=14)
fig.tight_layout()
save(fig, MET_DIR, "03_actual_vs_predicted.png")

# M4 - residual distribution
fig, ax = plt.subplots(figsize=(9, 4.5))
for n in names:
    sns.kdeplot(y_test - preds[n], label=n, color=MODEL_COLORS[n], lw=2, ax=ax)
ax.axvline(0, color="#0b0b0b", lw=1, ls="--")
ax.set_title("Metric 4 - Residual Distribution (Actual − Predicted)")
ax.set_xlabel("Residual (L/100 km)")
ax.legend()
save(fig, MET_DIR, "04_residual_distribution.png")

# M5 - residuals vs predicted (best model)
resid = y_test - preds[best_name]
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.scatter(preds[best_name], resid, s=9, alpha=0.5, color=MODEL_COLORS[best_name])
ax.axhline(0, color="#0b0b0b", lw=1, ls="--")
ax.set_title(f"Metric 5 - Residuals vs Predicted ({best_name})")
ax.set_xlabel("Predicted (L/100 km)")
ax.set_ylabel("Residual")
save(fig, MET_DIR, "05_residuals_vs_predicted.png")

# M6 - feature importance (best model)
feat_names = best.named_steps["prep"].get_feature_names_out()
feat_names = [f.split("__", 1)[1] for f in feat_names]
imp = pd.Series(best.named_steps["model"].feature_importances_, index=feat_names).sort_values()
top = imp.tail(15)
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(top.index, top.values, color=MODEL_COLORS[best_name], height=0.6)
ax.set_title(f"Metric 6 - Top 15 Feature Importances ({best_name})")
ax.set_xlabel("Importance")
save(fig, MET_DIR, "06_feature_importance.png")

# M7 - cross-validation R2 boxplot
fig, ax = plt.subplots(figsize=(8, 4.5))
bp = ax.boxplot([cv_scores[n] for n in names], tick_labels=names, patch_artist=True, widths=0.5)
for patch, c in zip(bp["boxes"], cols):
    patch.set_facecolor(c)
    patch.set_alpha(0.75)
ax.set_title("Metric 7 - 5-Fold Cross-Validation R²")
ax.set_ylabel("R²")
save(fig, MET_DIR, "07_cv_r2_boxplot.png")

# M8 - MAE per vehicle type (best model)
err = pd.DataFrame({"Vehicle_Type": X_test["Vehicle_Type"].values,
                    "AbsErr": np.abs(resid.values)})
g = err.groupby("Vehicle_Type")["AbsErr"].mean().sort_values()
fig, ax = plt.subplots(figsize=(9, 4.5))
bars = ax.bar(g.index, g.values, color=MODEL_COLORS[best_name], width=0.55)
ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
ax.set_title(f"Metric 8 - MAE by Vehicle Type ({best_name})")
ax.set_ylabel("MAE (L/100 km)")
ax.tick_params(axis="x", rotation=15)
save(fig, MET_DIR, "08_mae_by_vehicle_type.png")

# =====================================================================
# 7. SAVE
# =====================================================================
print("\n[6] Saving artefacts ...")
joblib.dump(best, os.path.join(MODEL_DIR, "best_model.pkl"))
for n, p in fitted.items():
    joblib.dump(p, os.path.join(MODEL_DIR, f"{n.lower().replace(' ', '_')}.pkl"))
res.round(5).to_csv(os.path.join(MODEL_DIR, "model_metrics.csv"))
pd.DataFrame({"Actual": y_test.values, **{n: preds[n] for n in names},
              "Vehicle_Type": X_test["Vehicle_Type"].values,
              "Road_Condition": X_test["Road_Condition"].values}).to_csv(
    os.path.join(MODEL_DIR, "test_predictions.csv"), index=False)
imp.sort_values(ascending=False).to_csv(os.path.join(MODEL_DIR, "feature_importance.csv"),
                                        header=["Importance"])
df.to_csv("data/cleaned_data.csv", index=False)
meta = {
    "best_model": best_name,
    "metrics": res.round(5).reset_index().to_dict(orient="records"),
    "cv_scores": {n: list(map(float, cv_scores[n])) for n in names},
    "n_train": len(X_train), "n_test": len(X_test),
    "raw_rows": len(raw), "clean_rows": len(df),
    "sklearn_version": sklearn.__version__,
    "xgboost_version": xgboost.__version__,
}
with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("  done. Best model saved to models/best_model.pkl\n")
print(res.round(4).to_string())
