"""
app.py - FuelSense: Heavy Vehicle Fuel Consumption Prediction (Streamlit)

Pages (after Sign up / Login):
  Home · Data Explorer · EDA Dashboard · Model Performance · Sample Prediction
  · Custom Prediction · Batch Prediction · Prediction History · About

Run:  streamlit run app.py
"""
import inspect
import json
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split

import auth
from utils import (CATEGORICAL, DRIVERS, FEATURES, MAX_PAYLOAD, NUMERIC, ROAD_CONDITIONS, TARGET,
                   VEHICLE_DEFAULTS, VEHICLE_TYPES, WEATHERS, add_features, clean_data)

BASE = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(BASE, *a)  # noqa: E731

st.set_page_config(page_title="FuelSense - Heavy Vehicle Fuel Prediction", page_icon="🚛",
                   layout="wide", initial_sidebar_state="expanded")

# ------------------------------------------------------------------ style
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COLORS = {"AdaBoost": PALETTE[0], "Gradient Boosting": PALETTE[1], "XGBoost": PALETTE[2]}
VEHICLE_COLORS = dict(zip(VEHICLE_TYPES, PALETTE))
TEMPLATE = "plotly_white"
DIESEL_CO2_KG_PER_L = 2.68

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.hero {background: linear-gradient(120deg,#0f2c4f 0%,#1d5fa8 60%,#2a78d6 100%); color:#fff;
       border-radius:18px; padding:28px 32px; margin-bottom:18px;}
.hero h1 {color:#fff; margin:0 0 6px 0; font-size:2.0rem;}
.hero p {color:#dbe8f7; margin:0; font-size:1.02rem;}
.kpi {background:var(--secondary-background-color); border-radius:14px; padding:16px 18px;
      border:1px solid rgba(128,128,128,.18);}
.kpi .label {font-size:.82rem; opacity:.75; text-transform:uppercase; letter-spacing:.04em;}
.kpi .value {font-size:1.7rem; font-weight:700; margin-top:2px;}
.kpi .sub {font-size:.8rem; opacity:.7;}
.vcard {border:1px solid rgba(128,128,128,.2); border-radius:14px; padding:8px 10px 10px; margin-bottom:12px;}
.vcard h4 {margin:6px 0 0 0; font-size:1rem;}
.vcard span {font-size:.82rem; opacity:.75;}
.result {border-radius:16px; padding:22px; text-align:center; color:#fff;
         background:linear-gradient(135deg,#126b4f,#1baf7a);}
.result .big {font-size:2.8rem; font-weight:800; line-height:1.1;}
.auth-box {max-width:460px; margin:auto;}
div[data-testid="stSidebarNav"] {display:none;}
</style>
""", unsafe_allow_html=True)


def _full_width(fn):
    """Pick the 'fill container width' argument this Streamlit version supports."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    w = params.get("width")
    if w is not None and ("Width" in str(w.annotation) or "stretch" in str(w.annotation)):
        return {"width": "stretch"}              # new Streamlit (>= 1.46)
    if "use_container_width" in params:
        return {"use_container_width": True}     # Streamlit 1.40 - 1.45
    if "use_column_width" in params:
        return {"use_column_width": True}        # older Streamlit (st.image)
    return {}


def show_fig(fig, **kw):
    st.plotly_chart(fig, **_full_width(st.plotly_chart), **kw)


def show_img(path, caption=None):
    st.image(path, caption=caption, **_full_width(st.image))


def show_df(df, **kw):
    st.dataframe(df, **_full_width(st.dataframe), **kw)


def kpi(col, label, value, sub=""):
    col.markdown(f"<div class='kpi'><div class='label'>{label}</div><div class='value'>{value}</div>"
                 f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def vehicle_img(vtype):
    return P("assets", "vehicles", vtype.lower().replace(" ", "_") + ".png")


# ------------------------------------------------------------------ data / models
@st.cache_data(show_spinner=False)
def load_data():
    raw = pd.read_csv(P("data", "heavy_vehicle_fuel_data.csv"))
    clean = clean_data(raw, verbose=False)
    return raw, clean


def models_need_training():
    """True if models are missing or were trained with different library versions."""
    import sklearn
    import xgboost
    files = [P("models", f) for f in ("adaboost.pkl", "gradient_boosting.pkl", "xgboost.pkl", "metadata.json")]
    if not all(os.path.exists(f) for f in files):
        return "Trained models not found."
    try:
        with open(P("models", "metadata.json")) as f:
            meta = json.load(f)
    except Exception:
        return "Model metadata is unreadable."
    if meta.get("sklearn_version") != sklearn.__version__ or meta.get("xgboost_version") != xgboost.__version__:
        return (f"Models were trained with scikit-learn {meta.get('sklearn_version', 'unknown')} / "
                f"XGBoost {meta.get('xgboost_version', 'unknown')}, but this Python has scikit-learn "
                f"{sklearn.__version__} / XGBoost {xgboost.__version__}.")
    return None


def train_models_now():
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    return subprocess.run([sys.executable, "train_model.py"], cwd=BASE, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", env=env)


@st.cache_resource(show_spinner=False)
def load_models():
    models = {}
    for name in ["AdaBoost", "Gradient Boosting", "XGBoost"]:
        models[name] = joblib.load(P("models", f"{name.lower().replace(' ', '_')}.pkl"))
    with open(P("models", "metadata.json")) as f:
        meta = json.load(f)
    return models, meta


@st.cache_data(show_spinner=False)
def test_split(df):
    X, y = df[FEATURES], df[TARGET]
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    out = X_te.copy()
    out[TARGET] = y_te
    return out.reset_index(drop=True)


def predict(model, frame):
    return np.clip(model.predict(frame[FEATURES]), 5, None)


# ------------------------------------------------------------------ auth pages
def auth_page():
    st.markdown("""<div class='hero'><h1>🚛 FuelSense</h1>
    <p>Predictive Modeling of Heavy Vehicle Fuel Consumption using AdaBoost, Gradient Boosting & XGBoost</p>
    </div>""", unsafe_allow_html=True)
    left, right = st.columns([1.1, 1])
    with left:
        show_img(vehicle_img("Trailer"))
        g = st.columns(3)
        for c, v in zip(g, ["Bus", "Tanker", "Dump Truck"]):
            with c:
                show_img(vehicle_img(v))
        st.caption("Predict fuel usage in L/100 km from speed, RPM, engine load, payload, road and driving conditions.")
    with right:
        tab_login, tab_signup = st.tabs(["🔐 Login", "📝 Sign up"])
        with tab_login:
            with st.form("login"):
                u = st.text_input("Username or email")
                p = st.text_input("Password", type="password")
                ok = st.form_submit_button("Login", type="primary")
            if ok:
                user = auth.authenticate(u.strip(), p)
                if user:
                    st.session_state.user = user
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
        with tab_signup:
            with st.form("signup", clear_on_submit=False):
                fn = st.text_input("Full name")
                un = st.text_input("Username")
                em = st.text_input("Email")
                c1, c2 = st.columns(2)
                p1 = c1.text_input("Password", type="password")
                p2 = c2.text_input("Confirm password", type="password")
                ok = st.form_submit_button("Create account", type="primary")
            if ok:
                err = auth.validate_signup(fn, un, em, p1, p2)
                if err:
                    st.error(err)
                else:
                    success, msg = auth.create_user(fn, un.strip(), em, p1)
                    (st.success if success else st.error)(msg)


# ------------------------------------------------------------------ pages
def page_home(raw, df, meta):
    user = st.session_state.user
    st.markdown(f"""<div class='hero'><h1>Welcome, {user['full_name'].split()[0]} 👋</h1>
    <p>Estimate heavy-vehicle fuel consumption before a trip, compare regression models and explore
    what drives fuel usage across your fleet.</p></div>""", unsafe_allow_html=True)
    best = meta["best_model"]
    bm = next(m for m in meta["metrics"] if m["Model"] == best)
    c = st.columns(5)
    kpi(c[0], "Trips in dataset", f"{len(raw):,}", f"{len(df):,} after cleaning")
    kpi(c[1], "Features", f"{len(FEATURES)}", f"+{len(NUMERIC) - 13} engineered")
    kpi(c[2], "Best model", best, "selected by R²")
    kpi(c[3], "R² score", f"{bm['R2']:.3f}", f"MAE {bm['MAE']:.2f} L/100 km")
    kpi(c[4], "MAPE", f"{bm['MAPE']:.2f}%", f"RMSE {bm['RMSE']:.2f}")
    st.write("")
    st.subheader("Vehicle classes")
    avg = df.groupby("Vehicle_Type")[TARGET].agg(["mean", "count"])
    cols = st.columns(4)
    for i, v in enumerate(VEHICLE_TYPES):
        with cols[i % 4]:
            with st.container(border=True):
                show_img(vehicle_img(v))
                st.markdown(f"**{v}**  \n<span style='font-size:.85rem;opacity:.75'>Avg "
                            f"{avg.loc[v, 'mean']:.1f} L/100 km · {int(avg.loc[v, 'count'])} trips · "
                            f"max payload {MAX_PAYLOAD[v]:,} kg</span>", unsafe_allow_html=True)
    with cols[3]:
        st.info("**How to use**\n\n1. **Prediction** page → *Sample*, *Custom* or *Batch* "
                "prediction and your history.\n"
                "2. **Visualization** page → interactive EDA, model performance and the dataset.")
    st.subheader("Fleet snapshot")
    a, b = st.columns(2)
    g = df.groupby("Vehicle_Type")[TARGET].mean().reindex(VEHICLE_TYPES).reset_index()
    fig = px.bar(g, x="Vehicle_Type", y=TARGET, color="Vehicle_Type", color_discrete_map=VEHICLE_COLORS,
                 template=TEMPLATE, title="Average fuel consumption by vehicle class",
                 labels={TARGET: "L/100 km", "Vehicle_Type": ""}, text_auto=".1f")
    fig.update_layout(showlegend=False, height=380)
    with a:
        show_fig(fig)
    g = df.groupby("Road_Condition")[TARGET].mean().sort_values().reset_index()
    fig = px.bar(g, y="Road_Condition", x=TARGET, orientation="h", template=TEMPLATE, text_auto=".1f",
                 title="Average fuel consumption by road condition",
                 labels={TARGET: "L/100 km", "Road_Condition": ""}, color_discrete_sequence=[PALETTE[0]])
    fig.update_layout(height=380)
    with b:
        show_fig(fig)


def page_data(raw, df):
    st.subheader("📋 Data Explorer")
    t1, t2, t3 = st.tabs(["Cleaned data", "Raw data & quality", "Statistics"])
    with t1:
        c1, c2, c3 = st.columns(3)
        vt = c1.multiselect("Vehicle type", VEHICLE_TYPES, default=VEHICLE_TYPES)
        rc = c2.multiselect("Road condition", ROAD_CONDITIONS, default=ROAD_CONDITIONS)
        dr = c3.multiselect("Driver behaviour", DRIVERS, default=DRIVERS)
        f = df[df.Vehicle_Type.isin(vt) & df.Road_Condition.isin(rc) & df.Driver_Behavior.isin(dr)]
        st.caption(f"{len(f):,} rows match")
        show_df(f, height=420)
        st.download_button("⬇️ Download filtered CSV", f.to_csv(index=False), "filtered_trips.csv", "text/csv")
    with t2:
        c = st.columns(4)
        kpi(c[0], "Raw rows", f"{len(raw):,}")
        kpi(c[1], "Missing cells", f"{int(raw.isna().sum().sum()):,}")
        kpi(c[2], "Duplicate rows", f"{int(raw.duplicated().sum()):,}")
        kpi(c[3], "Rows after cleaning", f"{len(df):,}")
        st.write("")
        miss = raw.isna().sum()
        miss = miss[miss > 0].sort_values()
        fig = px.bar(x=miss.values, y=miss.index, orientation="h", template=TEMPLATE, text_auto=True,
                     title="Missing values per column (raw)", labels={"x": "Missing count", "y": ""},
                     color_discrete_sequence=[PALETTE[0]])
        show_fig(fig)
        st.markdown("**Preprocessing applied:** duplicates removed · invalid speed (≤0) rows removed · "
                    "target outliers removed with a 3×IQR fence · numeric gaps → median · "
                    "categorical gaps → mode · one-hot encoding + standard scaling inside the model pipeline.")
        show_df(raw.head(200), height=300)
    with t3:
        show_df(df.describe().T.round(2))
        show_df(df[CATEGORICAL].describe().T)


def page_eda(df):
    st.subheader("📈 EDA Dashboard")
    with st.expander("🔎 Filters", expanded=False):
        c1, c2, c3 = st.columns(3)
        vt = c1.multiselect("Vehicle type", VEHICLE_TYPES, default=VEHICLE_TYPES, key="eda_vt")
        rc = c2.multiselect("Road condition", ROAD_CONDITIONS, default=ROAD_CONDITIONS, key="eda_rc")
        sp = c3.slider("Speed range (km/h)", 0, 120, (0, 120), key="eda_sp")
    d = df[df.Vehicle_Type.isin(vt) & df.Road_Condition.isin(rc) & df.Speed_kmph.between(*sp)]
    if d.empty:
        st.warning("No data for the selected filters.")
        return
    samp = d.sample(min(2500, len(d)), random_state=1)
    c = st.columns(4)
    kpi(c[0], "Trips", f"{len(d):,}")
    kpi(c[1], "Mean fuel", f"{d[TARGET].mean():.1f}", "L/100 km")
    kpi(c[2], "Median fuel", f"{d[TARGET].median():.1f}", "L/100 km")
    kpi(c[3], "Avg payload", f"{d.Payload_kg.mean():,.0f} kg")
    st.write("")
    tabs = st.tabs(["Distribution", "Vehicle analysis", "Operating conditions", "Road & environment",
                    "Correlations", "3D view", "Static EDA plots (10)"])

    with tabs[0]:
        fig = px.histogram(d, x=TARGET, nbins=60, marginal="box", template=TEMPLATE,
                           color_discrete_sequence=[PALETTE[0]], title="Fuel consumption distribution",
                           labels={TARGET: "Fuel consumption (L/100 km)"})
        show_fig(fig)
        a, b = st.columns(2)
        num = a.selectbox("Numeric feature", [n for n in NUMERIC if n in d.columns] or NUMERIC[:13], index=4)
        fig = px.histogram(d, x=num, nbins=50, template=TEMPLATE, color_discrete_sequence=[PALETTE[2]],
                           title=f"Distribution of {num}")
        with a:
            show_fig(fig)
        cat = b.selectbox("Categorical feature", CATEGORICAL)
        vc = d[cat].value_counts().reset_index()
        vc.columns = [cat, "count"]
        fig = px.pie(vc, names=cat, values="count", hole=0.5, template=TEMPLATE,
                     color_discrete_sequence=PALETTE, title=f"Share of {cat}")
        with b:
            show_fig(fig)

    with tabs[1]:
        a, b = st.columns(2)
        fig = px.box(d, x="Vehicle_Type", y=TARGET, color="Vehicle_Type", color_discrete_map=VEHICLE_COLORS,
                     category_orders={"Vehicle_Type": VEHICLE_TYPES}, template=TEMPLATE,
                     title="Fuel by vehicle type", labels={TARGET: "L/100 km", "Vehicle_Type": ""})
        fig.update_layout(showlegend=False)
        with a:
            show_fig(fig)
        sb = d.groupby(["Vehicle_Type", "Road_Condition"])[TARGET].mean().reset_index()
        fig = px.sunburst(d, path=["Vehicle_Type", "Road_Condition"], values=None, color=TARGET,
                          color_continuous_scale="Blues", template=TEMPLATE,
                          title="Trips by vehicle → road (colour = mean fuel)")
        with b:
            show_fig(fig)
        fig = px.density_heatmap(sb, x="Road_Condition", y="Vehicle_Type", z=TARGET, histfunc="avg",
                                 text_auto=".1f", color_continuous_scale="Blues", template=TEMPLATE,
                                 category_orders={"Vehicle_Type": VEHICLE_TYPES[::-1],
                                                  "Road_Condition": ROAD_CONDITIONS},
                                 title="Mean fuel (L/100 km): vehicle type × road condition")
        show_fig(fig)

    with tabs[2]:
        a, b = st.columns(2)
        fig = px.scatter(samp, x="Speed_kmph", y=TARGET, color="Payload_kg", color_continuous_scale="Blues",
                         opacity=0.75, template=TEMPLATE, title="Speed vs fuel (colour = payload)",
                         labels={TARGET: "L/100 km"})
        bins = pd.cut(d.Speed_kmph, np.arange(0, 125, 10))
        tr = d.groupby(bins, observed=True)[TARGET].mean()
        fig.add_trace(go.Scatter(x=[i.mid for i in tr.index], y=tr.values, mode="lines+markers",
                                 line=dict(color=PALETTE[1], width=3), name="Mean per 10 km/h"))
        fig.update_layout(legend=dict(orientation="h", y=-0.2))
        with a:
            show_fig(fig)
        fig = px.scatter(samp, x="Payload_kg", y=TARGET, opacity=0.5, template=TEMPLATE,
                         color_discrete_sequence=[PALETTE[0]], title="Payload vs fuel with linear trend",
                         labels={TARGET: "L/100 km"})
        k, m = np.polyfit(d.Payload_kg, d[TARGET], 1)
        xs = np.linspace(d.Payload_kg.min(), d.Payload_kg.max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=k * xs + m, mode="lines", line=dict(color=PALETTE[1], width=3),
                                 name=f"trend: +{k * 1000:.2f} L/100 km per tonne"))
        fig.update_layout(legend=dict(orientation="h", y=-0.2))
        with b:
            show_fig(fig)
        a, b = st.columns(2)
        fig = px.density_heatmap(d, x="Engine_RPM", y="Engine_Load_pct", z=TARGET, histfunc="avg",
                                 nbinsx=30, nbinsy=20, color_continuous_scale="Blues", template=TEMPLATE,
                                 title="Engine RPM × load (colour = mean fuel)")
        with a:
            show_fig(fig)
        fig = px.scatter(samp, x="Acceleration_ms2", y=TARGET, color="Driver_Behavior",
                         color_discrete_sequence=PALETTE[:3], opacity=0.6, template=TEMPLATE,
                         category_orders={"Driver_Behavior": DRIVERS},
                         title="Acceleration vs fuel by driver behaviour", labels={TARGET: "L/100 km"})
        with b:
            show_fig(fig)

    with tabs[3]:
        a, b = st.columns(2)
        fig = px.violin(d, x="Road_Condition", y=TARGET, box=True, template=TEMPLATE,
                        category_orders={"Road_Condition": ROAD_CONDITIONS},
                        color_discrete_sequence=[PALETTE[2]], title="Fuel by road condition",
                        labels={TARGET: "L/100 km", "Road_Condition": ""})
        with a:
            show_fig(fig)
        pv = d.pivot_table(index="Driver_Behavior", columns="Weather", values=TARGET, aggfunc="mean")
        pv = pv.reindex(index=DRIVERS, columns=[w for w in WEATHERS if w in pv.columns])
        fig = px.imshow(pv, text_auto=".1f", color_continuous_scale="Blues", template=TEMPLATE, aspect="auto",
                        title="Mean fuel: driver behaviour × weather")
        with b:
            show_fig(fig)
        a, b = st.columns(2)
        fig = px.scatter(samp, x="Road_Gradient_pct", y=TARGET, color="Road_Condition", opacity=0.6,
                         color_discrete_sequence=PALETTE, template=TEMPLATE,
                         category_orders={"Road_Condition": ROAD_CONDITIONS},
                         title="Road gradient vs fuel", labels={TARGET: "L/100 km"})
        with a:
            show_fig(fig)
        g = d.groupby(["AC_Usage", pd.cut(d.Ambient_Temp_C, [-30, 0, 10, 20, 30, 40, 60])],
                      observed=True)[TARGET].mean().reset_index()
        g["Ambient_Temp_C"] = g["Ambient_Temp_C"].astype(str)
        fig = px.bar(g, x="Ambient_Temp_C", y=TARGET, color="AC_Usage", barmode="group", template=TEMPLATE,
                     color_discrete_sequence=PALETTE[:2], title="Ambient temperature & AC usage vs mean fuel",
                     labels={TARGET: "Mean L/100 km", "Ambient_Temp_C": "Temperature band (°C)"})
        with b:
            show_fig(fig)

    with tabs[4]:
        full = add_features(d)[NUMERIC + [TARGET]]
        corr = full.corr().round(2)
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        template=TEMPLATE, aspect="auto", title="Correlation matrix (incl. engineered features)")
        fig.update_layout(height=700)
        show_fig(fig)
        tc = corr[TARGET].drop(TARGET).sort_values()
        fig = px.bar(x=tc.values, y=tc.index, orientation="h", template=TEMPLATE,
                     color=tc.values, color_continuous_scale="RdBu_r", range_color=[-1, 1],
                     title="Correlation of each feature with fuel consumption",
                     labels={"x": "Pearson r", "y": ""})
        fig.update_layout(height=560, coloraxis_showscale=False)
        show_fig(fig)

    with tabs[5]:
        fig = px.scatter_3d(samp.sample(min(1500, len(samp)), random_state=2), x="Speed_kmph", y="Payload_kg",
                            z=TARGET, color=TARGET, color_continuous_scale="Blues", opacity=0.8,
                            template=TEMPLATE, title="Speed × payload × fuel")
        fig.update_traces(marker=dict(size=3))
        fig.update_layout(height=620)
        show_fig(fig)

    with tabs[6]:
        files = sorted(os.listdir(P("plots", "eda"))) if os.path.isdir(P("plots", "eda")) else []
        if not files:
            st.info("Run `python train_model.py` to generate the static EDA plots.")
        cols = st.columns(2)
        for i, f in enumerate(files):
            with cols[i % 2]:
                show_img(P("plots", "eda", f), caption=f)


def page_models(meta, models, df):
    st.subheader("🤖 Model Performance")
    m = pd.DataFrame(meta["metrics"]).set_index("Model")
    best = meta["best_model"]
    cols = st.columns(3)
    for c, name in zip(cols, m.index):
        r = m.loc[name]
        tag = " 🏆" if name == best else ""
        c.markdown(f"<div class='kpi' style='border-top:4px solid {MODEL_COLORS[name]}'>"
                   f"<div class='label'>{name}{tag}</div><div class='value'>R² {r.R2:.4f}</div>"
                   f"<div class='sub'>MAE {r.MAE:.2f} · RMSE {r.RMSE:.2f} · MAPE {r.MAPE:.2f}% · "
                   f"CV R² {r.CV_R2_mean:.3f}±{r.CV_R2_std:.3f}</div></div>", unsafe_allow_html=True)
    st.write("")
    show_df(m.style.format("{:.4f}").highlight_max(subset=["R2", "CV_R2_mean"], color="#cdeedd")
            .highlight_min(subset=["MAE", "RMSE", "MAPE"], color="#cdeedd"))
    tabs = st.tabs(["Comparison", "Actual vs predicted", "Residuals", "Feature importance",
                    "Cross-validation", "Error by segment", "Static metric plots"])
    names = list(m.index)
    preds = pd.read_csv(P("models", "test_predictions.csv"))

    with tabs[0]:
        fig = make_subplots(rows=1, cols=4, subplot_titles=["R² (higher better)", "MAE (L/100 km)",
                                                            "RMSE (L/100 km)", "MAPE (%)"])
        for i, met in enumerate(["R2", "MAE", "RMSE", "MAPE"], 1):
            fig.add_trace(go.Bar(x=names, y=m[met], marker_color=[MODEL_COLORS[n] for n in names],
                                 text=m[met].round(3), textposition="outside", showlegend=False), 1, i)
        fig.update_yaxes(range=[0.85, 1.0], row=1, col=1)
        fig.update_layout(template=TEMPLATE, height=430, title="Model comparison on the test set")
        show_fig(fig)
        # radar of normalised scores
        norm = pd.DataFrame({
            "R²": m.R2 / m.R2.max(), "1/MAE": m.MAE.min() / m.MAE, "1/RMSE": m.RMSE.min() / m.RMSE,
            "1/MAPE": m.MAPE.min() / m.MAPE, "CV R²": m.CV_R2_mean / m.CV_R2_mean.max()})
        fig = go.Figure()
        for n in names:
            v = norm.loc[n].tolist()
            fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=list(norm.columns) + [norm.columns[0]],
                                          fill="toself", name=n, line_color=MODEL_COLORS[n], opacity=0.6))
        fig.update_layout(template=TEMPLATE, polar=dict(radialaxis=dict(range=[0.5, 1.02])), height=450,
                          title="Normalised performance radar (1.0 = best)")
        show_fig(fig)

    with tabs[1]:
        sel = st.radio("Model", names, index=names.index(best), horizontal=True)
        fig = px.scatter(preds, x="Actual", y=sel, color="Vehicle_Type", color_discrete_map=VEHICLE_COLORS,
                         opacity=0.65, template=TEMPLATE, labels={sel: "Predicted"},
                         category_orders={"Vehicle_Type": VEHICLE_TYPES},
                         title=f"Actual vs predicted - {sel}")
        lo, hi = preds.Actual.min(), preds.Actual.max()
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction",
                                 line=dict(color="#333", dash="dash")))
        fig.update_layout(height=560)
        show_fig(fig)

    with tabs[2]:
        a, b = st.columns(2)
        rd = pd.concat([pd.DataFrame({"Residual": preds.Actual - preds[n], "Model": n}) for n in names])
        fig = px.histogram(rd, x="Residual", color="Model", barmode="overlay", nbins=80, opacity=0.55,
                           color_discrete_map=MODEL_COLORS, template=TEMPLATE,
                           title="Residual distribution (Actual − Predicted)")
        with a:
            show_fig(fig)
        fig = px.scatter(x=preds[best], y=preds.Actual - preds[best], opacity=0.55, template=TEMPLATE,
                         color_discrete_sequence=[MODEL_COLORS[best]],
                         labels={"x": "Predicted (L/100 km)", "y": "Residual"},
                         title=f"Residuals vs predicted - {best}")
        fig.add_hline(y=0, line_dash="dash", line_color="#333")
        with b:
            show_fig(fig)

    with tabs[3]:
        sel = st.radio("Model ", names, index=names.index(best), horizontal=True, key="fi_model")
        pipe = models[sel]
        fn = [f.split("__", 1)[1] for f in pipe.named_steps["prep"].get_feature_names_out()]
        imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=fn).sort_values().tail(20)
        fig = px.bar(x=imp.values, y=imp.index, orientation="h", template=TEMPLATE,
                     color_discrete_sequence=[MODEL_COLORS[sel]], labels={"x": "Importance", "y": ""},
                     title=f"Top 20 feature importances - {sel}")
        fig.update_layout(height=620)
        show_fig(fig)

    with tabs[4]:
        cv = meta["cv_scores"]
        fig = go.Figure()
        for n in names:
            fig.add_trace(go.Box(y=cv[n], name=n, marker_color=MODEL_COLORS[n], boxpoints="all"))
        fig.update_layout(template=TEMPLATE, title="5-fold cross-validation R²", yaxis_title="R²", height=450)
        show_fig(fig)
        show_df(pd.DataFrame(cv, index=[f"Fold {i + 1}" for i in range(5)]).round(4))

    with tabs[5]:
        seg = st.radio("Segment by", ["Vehicle_Type", "Road_Condition"], horizontal=True)
        e = pd.concat([pd.DataFrame({seg: preds[seg], "AbsErr": (preds.Actual - preds[n]).abs(), "Model": n})
                       for n in names]).groupby([seg, "Model"]).AbsErr.mean().reset_index()
        fig = px.bar(e, x=seg, y="AbsErr", color="Model", barmode="group", color_discrete_map=MODEL_COLORS,
                     template=TEMPLATE, title=f"MAE by {seg.replace('_', ' ').lower()}",
                     labels={"AbsErr": "MAE (L/100 km)", seg: ""})
        show_fig(fig)

    with tabs[6]:
        files = sorted(os.listdir(P("plots", "metrics"))) if os.path.isdir(P("plots", "metrics")) else []
        cols = st.columns(2)
        for i, f in enumerate(files):
            with cols[i % 2]:
                show_img(P("plots", "metrics", f), caption=f)


def gauge(value, vtype, df):
    q = df[df.Vehicle_Type == vtype][TARGET].quantile([0.33, 0.66, 0.99]).values
    mx = max(q[2], value) * 1.1
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=value,
        number={"suffix": " L/100km", "font": {"size": 34}},
        delta={"reference": df[df.Vehicle_Type == vtype][TARGET].mean(), "increasing": {"color": "#e34948"},
               "decreasing": {"color": "#1baf7a"}, "suffix": " vs class avg"},
        gauge={"axis": {"range": [0, mx]}, "bar": {"color": "#0f2c4f", "thickness": 0.28},
               "steps": [{"range": [0, q[0]], "color": "#cdeedd"},
                         {"range": [q[0], q[1]], "color": "#fbe7b5"},
                         {"range": [q[1], mx], "color": "#f8cfcf"}]},
        title={"text": f"{vtype} · efficient / typical / high"}))
    fig.update_layout(height=300, margin=dict(t=60, b=10, l=30, r=30))
    return fig


def page_sample(df, models, meta):
    st.subheader("🚚 Sample Prediction")
    st.caption("Pick a vehicle, draw real trips from the held-out **test set** (never seen in training) "
               "and compare the model's prediction with the recorded fuel consumption.")
    test = test_split(df)
    if "sample_vehicle" not in st.session_state:
        st.session_state.sample_vehicle = "Heavy Truck"
    cols = st.columns(7)
    for c, v in zip(cols, VEHICLE_TYPES):
        with c:
            show_img(vehicle_img(v))
            if st.button(v, key=f"pick_{v}", type="primary" if st.session_state.sample_vehicle == v else "secondary"):
                st.session_state.sample_vehicle = v
                st.session_state.pop("sample_idx", None)
                st.rerun()
    vtype = st.session_state.sample_vehicle
    pool = test[test.Vehicle_Type == vtype]
    best = meta["best_model"]
    model_name = st.selectbox("Model", list(models), index=list(models).index(best))
    if "sample_idx" not in st.session_state or st.session_state.sample_idx not in pool.index:
        st.session_state.sample_idx = int(pool.sample(1).index[0])
    if st.button("🎲 Draw another random trip"):
        st.session_state.sample_idx = int(pool.sample(1).index[0])
    row = pool.loc[[st.session_state.sample_idx]]
    actual = float(row[TARGET].iloc[0])
    pred = float(predict(models[model_name], row)[0])
    err = abs(pred - actual) / actual * 100

    left, right = st.columns([1, 1.2])
    with left:
        show_img(vehicle_img(vtype), caption=f"{vtype} · trip #{st.session_state.sample_idx}")
        info = row[FEATURES].T.rename(columns={row.index[0]: "Value"})
        info["Value"] = info["Value"].astype(str)
        show_df(info, height=420)
    with right:
        st.markdown(f"<div class='result'><div>Predicted by {model_name}</div>"
                    f"<div class='big'>{pred:.2f} L/100 km</div>"
                    f"<div>Actual: {actual:.2f} L/100 km · error {err:.2f}%</div></div>",
                    unsafe_allow_html=True)
        show_fig(gauge(pred, vtype, df))
        allp = {n: float(predict(mdl, row)[0]) for n, mdl in models.items()}
        fig = go.Figure(go.Bar(x=list(allp) + ["Actual"], y=list(allp.values()) + [actual],
                               marker_color=[MODEL_COLORS[n] for n in allp] + ["#52514e"],
                               text=[f"{v:.2f}" for v in list(allp.values()) + [actual]], textposition="outside"))
        fig.update_layout(template=TEMPLATE, title="All models vs actual (L/100 km)", height=330)
        show_fig(fig)

    st.subheader(f"Batch check: 15 random {vtype} test trips")
    batch = pool.sample(min(15, len(pool)), random_state=st.session_state.sample_idx % 1000)
    batch = batch.assign(Predicted=predict(models[model_name], batch))
    batch["Abs_Error"] = (batch.Predicted - batch[TARGET]).abs()
    batch["Error_%"] = batch.Abs_Error / batch[TARGET] * 100
    fig = go.Figure()
    x = [f"#{i}" for i in batch.index]
    fig.add_trace(go.Bar(x=x, y=batch[TARGET], name="Actual", marker_color="#9aa3ad"))
    fig.add_trace(go.Bar(x=x, y=batch.Predicted, name="Predicted", marker_color=MODEL_COLORS[model_name]))
    fig.update_layout(template=TEMPLATE, barmode="group", height=380, yaxis_title="L/100 km",
                      title=f"Actual vs predicted - mean error {batch['Error_%'].mean():.2f}%")
    show_fig(fig)
    show_df(batch[["Speed_kmph", "Payload_kg", "Engine_Load_pct", "Road_Condition", "Driver_Behavior",
                   TARGET, "Predicted", "Error_%"]].round(2))


def page_custom(df, models, meta):
    st.subheader("🎯 Custom Prediction")
    st.caption("Enter your vehicle and trip details to estimate fuel consumption, trip fuel, cost and CO₂.")
    best = meta["best_model"]
    top = st.columns([1, 1.6])
    with top[0]:
        vtype = st.selectbox("Vehicle type", VEHICLE_TYPES, index=2)
        show_img(vehicle_img(vtype))
    dflt = VEHICLE_DEFAULTS[vtype]
    with top[1]:
        with st.form("custom"):
            st.markdown("**Vehicle**")
            c = st.columns(4)
            engine = c[0].number_input("Engine capacity (L)", 2.0, 16.0, float(dflt["Engine_Capacity_L"]), 0.1)
            age = c[1].number_input("Vehicle age (years)", 0, 25, 5)
            kerb = c[2].number_input("Kerb weight (kg)", 2000, 25000, int(dflt["Kerb_Weight_kg"]), 100)
            tyre = c[3].number_input("Tyre pressure (psi)", 70.0, 130.0, 105.0, 0.5)
            st.markdown("**Load & engine**")
            c = st.columns(4)
            payload = c[0].number_input("Payload (kg)", 0, 35000, int(dflt["Payload_kg"]), 100)
            speed = c[1].slider("Speed (km/h)", 5, 115, 65)
            rpm = c[2].slider("Engine RPM", 650, 2600, 1450, 10)
            load = c[3].slider("Engine load (%)", 10, 100, 55)
            st.markdown("**Trip conditions**")
            c = st.columns(4)
            accel = c[0].slider("Acceleration (m/s²)", 0.0, 2.2, 0.5, 0.05)
            road = c[1].selectbox("Road condition", ROAD_CONDITIONS)
            grad = c[2].slider("Road gradient (%)", -4.0, 12.0, 1.0, 0.5)
            weather = c[3].selectbox("Weather", WEATHERS)
            c = st.columns(4)
            temp = c[0].number_input("Ambient temp (°C)", -25.0, 50.0, 28.0, 0.5)
            ac = c[1].radio("AC usage", ["Yes", "No"], horizontal=True)
            idle = c[2].slider("Idle time (%)", 0.0, 45.0, 6.0, 0.5)
            driver = c[3].selectbox("Driver behaviour", DRIVERS, index=1)
            c = st.columns(3)
            dist = c[0].number_input("Trip distance (km)", 1.0, 5000.0, 350.0, 10.0)
            price = c[1].number_input("Diesel price (₹/L)", 50.0, 200.0, 92.0, 0.5)
            model_name = c[2].selectbox("Model", list(models), index=list(models).index(best))
            go_btn = st.form_submit_button("🔮 Predict fuel consumption", type="primary")

    inputs = dict(Vehicle_Type=vtype, Engine_Capacity_L=engine, Vehicle_Age_Years=age, Kerb_Weight_kg=kerb,
                  Payload_kg=payload, Speed_kmph=speed, Engine_RPM=rpm, Engine_Load_pct=load,
                  Acceleration_ms2=accel, Road_Condition=road, Road_Gradient_pct=grad, Weather=weather,
                  Ambient_Temp_C=temp, AC_Usage=ac, Idle_Time_pct=idle, Driver_Behavior=driver,
                  Tyre_Pressure_psi=tyre, Trip_Distance_km=dist)
    if go_btn:
        frame = pd.DataFrame([inputs])
        pred = float(predict(models[model_name], frame)[0])
        st.session_state.custom_result = dict(inputs=inputs, pred=pred, model=model_name, price=price)
        auth.save_prediction(st.session_state.user["username"], vtype, inputs, pred)

    res = st.session_state.get("custom_result")
    if not res:
        st.info("Fill in the form and click **Predict** to see results.")
        return
    inp, pred, model_name, price = res["inputs"], res["pred"], res["model"], res["price"]
    frame = pd.DataFrame([inp])
    vtype = inp["Vehicle_Type"]
    trip_l = pred * inp["Trip_Distance_km"] / 100
    st.divider()
    c = st.columns(4)
    kpi(c[0], "Predicted consumption", f"{pred:.2f}", f"L/100 km · {model_name}")
    kpi(c[1], "Fuel for trip", f"{trip_l:,.1f} L", f"{inp['Trip_Distance_km']:.0f} km")
    kpi(c[2], "Estimated cost", f"₹{trip_l * price:,.0f}", f"@ ₹{price:.1f}/L")
    kpi(c[3], "CO₂ emitted", f"{trip_l * DIESEL_CO2_KG_PER_L:,.0f} kg", f"mileage {100 / pred:.2f} km/L")
    st.write("")
    a, b = st.columns(2)
    with a:
        show_fig(gauge(pred, vtype, df))
    with b:
        cls = df[df.Vehicle_Type == vtype][TARGET].mean()
        allp = {n: float(predict(mdl, frame)[0]) for n, mdl in models.items()}
        labels = list(allp) + [f"{vtype} avg", "Fleet avg"]
        vals = list(allp.values()) + [cls, df[TARGET].mean()]
        fig = go.Figure(go.Bar(x=labels, y=vals, text=[f"{v:.1f}" for v in vals], textposition="outside",
                               marker_color=[MODEL_COLORS[n] for n in allp] + ["#9aa3ad", "#c9c8c2"]))
        fig.update_layout(template=TEMPLATE, height=300, title="Prediction across models vs averages",
                          yaxis_title="L/100 km", margin=dict(t=50, b=10))
        show_fig(fig)

    st.subheader("What-if analysis")
    model = models[model_name]
    a, b = st.columns(2)
    sweep = pd.DataFrame([inp] * 23)
    sweep["Speed_kmph"] = np.linspace(10, 115, 23)
    sweep["Engine_RPM"] = (inp["Engine_RPM"] + (sweep.Speed_kmph - inp["Speed_kmph"]) * 10).clip(650, 2600)
    sweep["Pred"] = predict(model, sweep)
    fig = px.line(sweep, x="Speed_kmph", y="Pred", markers=True, template=TEMPLATE,
                  labels={"Pred": "L/100 km", "Speed_kmph": "Speed (km/h)"},
                  title="Effect of speed", color_discrete_sequence=[PALETTE[0]])
    fig.add_vline(x=inp["Speed_kmph"], line_dash="dot", annotation_text="your speed")
    best_sp = sweep.loc[sweep.Pred.idxmin()]
    with a:
        show_fig(fig)
        st.caption(f"Most efficient speed ≈ **{best_sp.Speed_kmph:.0f} km/h** ({best_sp.Pred:.1f} L/100 km)")
    cap = MAX_PAYLOAD[vtype]
    sweep = pd.DataFrame([inp] * 21)
    sweep["Payload_kg"] = np.linspace(0, cap * 1.1, 21)
    sweep["Pred"] = predict(model, sweep)
    fig = px.line(sweep, x="Payload_kg", y="Pred", markers=True, template=TEMPLATE,
                  labels={"Pred": "L/100 km", "Payload_kg": "Payload (kg)"},
                  title="Effect of payload", color_discrete_sequence=[PALETTE[1]])
    fig.add_vline(x=inp["Payload_kg"], line_dash="dot", annotation_text="your payload")
    with b:
        show_fig(fig)
    a, b = st.columns(2)
    sc = pd.DataFrame([{**inp, "Driver_Behavior": d} for d in DRIVERS])
    sc["Pred"] = predict(model, sc)
    fig = px.bar(sc, x="Driver_Behavior", y="Pred", text_auto=".1f", template=TEMPLATE,
                 color_discrete_sequence=[PALETTE[2]], title="Effect of driver behaviour",
                 labels={"Pred": "L/100 km", "Driver_Behavior": ""})
    with a:
        show_fig(fig)
    sc = pd.DataFrame([{**inp, "Road_Condition": r} for r in ROAD_CONDITIONS])
    sc["Pred"] = predict(model, sc)
    fig = px.bar(sc, x="Road_Condition", y="Pred", text_auto=".1f", template=TEMPLATE,
                 color_discrete_sequence=[PALETTE[6]], title="Same trip on different roads",
                 labels={"Pred": "L/100 km", "Road_Condition": ""})
    with b:
        show_fig(fig)

    st.subheader("💡 Fuel-saving suggestions")
    tips = []
    if inp["Payload_kg"] > cap:
        tips.append(f"Vehicle is **overloaded** ({inp['Payload_kg']:,} kg > {cap:,} kg rated) – split the load.")
    if abs(inp["Speed_kmph"] - best_sp.Speed_kmph) > 15:
        tips.append(f"Driving near **{best_sp.Speed_kmph:.0f} km/h** would be more efficient for this load.")
    if inp["Driver_Behavior"] == "Aggressive" or inp["Acceleration_ms2"] > 1.0:
        tips.append("Smoother acceleration and anticipation (eco-driving) can cut consumption by 8–15%.")
    if inp["Idle_Time_pct"] > 12:
        tips.append("High idle time – switch off the engine during long stops.")
    if inp["Tyre_Pressure_psi"] < 98:
        tips.append("Tyres are under-inflated – correct pressure reduces rolling resistance.")
    if inp["Engine_RPM"] > 1900:
        tips.append("Engine RPM is high – shift up earlier to stay in the 1200–1600 RPM sweet spot.")
    if inp["AC_Usage"] == "Yes" and inp["Ambient_Temp_C"] < 24:
        tips.append("AC is on in mild weather – turning it off saves ~6% fuel.")
    if inp["Vehicle_Age_Years"] > 10:
        tips.append("Older vehicle – regular engine servicing helps keep efficiency up.")
    if not tips:
        tips.append("This trip is already well optimised. 👍")
    for t in tips:
        st.markdown(f"- {t}")


def page_batch(df, models, meta):
    st.subheader("📂 Batch Prediction")
    st.caption(f"Upload a CSV with these columns: `{', '.join(FEATURES)}`")
    tmpl = df[FEATURES].sample(20, random_state=7)
    st.download_button("⬇️ Download template CSV (20 sample trips)", tmpl.to_csv(index=False),
                       "batch_template.csv", "text/csv")
    model_name = st.selectbox("Model", list(models), index=list(models).index(meta["best_model"]))
    up = st.file_uploader("Upload trips CSV", type=["csv"])
    use_demo = st.checkbox("…or use the 20-trip template as a demo")
    data = pd.read_csv(up) if up else (tmpl.reset_index(drop=True) if use_demo else None)
    if data is None:
        return
    missing = [c for c in FEATURES if c not in data.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        return
    data = data.copy()
    for c in FEATURES:
        if c in CATEGORICAL:
            data[c] = data[c].fillna(df[c].mode()[0])
        else:
            data[c] = pd.to_numeric(data[c], errors="coerce").fillna(df[c].median())
    data["Predicted_L100km"] = predict(models[model_name], data).round(2)
    data["Trip_Fuel_L"] = (data.Predicted_L100km * data.Trip_Distance_km / 100).round(1)
    c = st.columns(4)
    kpi(c[0], "Trips", f"{len(data)}")
    kpi(c[1], "Mean consumption", f"{data.Predicted_L100km.mean():.2f}", "L/100 km")
    kpi(c[2], "Total fuel", f"{data.Trip_Fuel_L.sum():,.0f} L")
    kpi(c[3], "Total CO₂", f"{data.Trip_Fuel_L.sum() * DIESEL_CO2_KG_PER_L / 1000:,.1f} t")
    st.write("")
    show_df(data, height=360)
    st.download_button("⬇️ Download predictions", data.to_csv(index=False), "predictions.csv", "text/csv")
    a, b = st.columns(2)
    fig = px.histogram(data, x="Predicted_L100km", nbins=30, template=TEMPLATE,
                       color_discrete_sequence=[PALETTE[0]], title="Predicted consumption distribution")
    with a:
        show_fig(fig)
    g = data.groupby("Vehicle_Type").Trip_Fuel_L.sum().reset_index()
    fig = px.bar(g, x="Vehicle_Type", y="Trip_Fuel_L", color="Vehicle_Type", color_discrete_map=VEHICLE_COLORS,
                 template=TEMPLATE, title="Total trip fuel by vehicle type", text_auto=".0f",
                 labels={"Trip_Fuel_L": "Litres", "Vehicle_Type": ""})
    fig.update_layout(showlegend=False)
    with b:
        show_fig(fig)
    if TARGET in data.columns:
        fig = px.scatter(data, x=TARGET, y="Predicted_L100km", template=TEMPLATE, title="Actual vs predicted",
                         color_discrete_sequence=[MODEL_COLORS[model_name]])
        lo, hi = data[TARGET].min(), data[TARGET].max()
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="#333"),
                                 name="ideal"))
        show_fig(fig)


def page_history():
    st.subheader("🕘 Prediction History")
    rows = auth.get_history(st.session_state.user["username"])
    if not rows:
        st.info("No predictions yet – try **Custom Prediction**.")
        return
    h = pd.DataFrame(rows, columns=["Time", "Vehicle_Type", "Inputs", "Prediction"])
    det = pd.json_normalize(h.Inputs.map(json.loads))
    h = pd.concat([h.drop(columns="Inputs"), det.drop(columns="Vehicle_Type")], axis=1)
    c = st.columns(3)
    kpi(c[0], "Predictions made", f"{len(h)}")
    kpi(c[1], "Average", f"{h.Prediction.mean():.2f}", "L/100 km")
    kpi(c[2], "Most used vehicle", h.Vehicle_Type.mode()[0])
    st.write("")
    fig = px.scatter(h.iloc[::-1], x="Time", y="Prediction", color="Vehicle_Type",
                     color_discrete_map=VEHICLE_COLORS, template=TEMPLATE, title="Your predictions over time",
                     labels={"Prediction": "L/100 km"})
    fig.update_traces(marker=dict(size=11))
    show_fig(fig)
    show_df(h.round(2), height=380)
    a, b = st.columns(2)
    a.download_button("⬇️ Download history", h.to_csv(index=False), "my_predictions.csv", "text/csv")
    if b.button("🗑️ Clear history"):
        auth.clear_history(st.session_state.user["username"])
        st.rerun()


def page_about():
    st.subheader("ℹ️ About the project")
    st.markdown("""
**Predictive Modeling of Heavy Vehicle Fuel Consumption using Advanced Regression Techniques**
*U20CSPR02 – Mini Project · Domain: Machine Learning*

Heavy-vehicle fuel use depends on speed, engine RPM, engine load, payload, acceleration, road and weather
conditions and driving behaviour. Fixed mileage figures cannot capture these interactions, so this project
learns them from historical trip data with three ensemble regressors and deploys the best one here.
""")
    st.subheader("System architecture")
    fig = go.Figure()
    steps = ["Data\nCollection", "Pre-\nprocessing", "Feature\nEngineering", "Model\nTraining",
             "Evaluation &\nSelection", "Streamlit\nApp"]
    for i, s in enumerate(steps):
        fig.add_shape(type="rect", x0=i * 1.2, x1=i * 1.2 + 1, y0=0, y1=1, line=dict(color=PALETTE[0], width=2),
                      fillcolor="rgba(42,120,214,0.12)")
        fig.add_annotation(x=i * 1.2 + 0.5, y=0.5, text=s.replace("\n", "<br>"), showarrow=False,
                           font=dict(size=13))
        if i < len(steps) - 1:
            fig.add_annotation(x=i * 1.2 + 1.18, y=0.5, ax=i * 1.2 + 1.02, ay=0.5, xref="x", yref="y",
                               axref="x", ayref="y", showarrow=True, arrowhead=3, arrowwidth=2,
                               arrowcolor="#52514e")
    fig.update_xaxes(visible=False, range=[-0.1, 7.1])
    fig.update_yaxes(visible=False, range=[-0.2, 1.2])
    fig.update_layout(template=TEMPLATE, height=200, margin=dict(l=0, r=0, t=0, b=0))
    show_fig(fig)
    a, b = st.columns(2)
    a.markdown("""
#### Modules
1. **Data collection** – speed, RPM, engine load, payload, acceleration, road, weather, driver, etc.
2. **Preprocessing** – duplicates, invalid values, outliers, imputation, encoding, scaling
3. **Feature engineering** – gross weight, payload ratio, power-demand index, RPM deviation
4. **Model training** – AdaBoost, Gradient Boosting, XGBoost
5. **Evaluation** – R², MAE, RMSE, MAPE + 5-fold CV
6. **Fuel prediction** – L/100 km, trip fuel, cost & CO₂
7. **Web application** – this Streamlit app with authentication
""")
    b.markdown("""
#### Tools & technology
- **Python**, **Pandas**, **NumPy**
- **Scikit-learn** – AdaBoost, Gradient Boosting, pipelines
- **XGBoost** – XGBoost regressor
- **Matplotlib / Seaborn** – static EDA & metric plots
- **Plotly** – interactive dashboards
- **Streamlit** – web application
- **SQLite** – user accounts & prediction history (salted PBKDF2 password hashes)
""")


# ------------------------------------------------------------------ main
def main():
    if "user" not in st.session_state:
        auth_page()
        return
    reason = models_need_training()
    if reason:
        st.warning(f"{reason} Retraining the models with this Python so predictions are reliable "
                   "(one-time, about 1–2 minutes) ...")
        with st.spinner("Training AdaBoost, Gradient Boosting and XGBoost ..."):
            r = train_models_now()
        if r.returncode != 0 or models_need_training():
            st.error("Training failed. Run `python train_model.py` in this folder and check the output.")
            st.code((r.stdout or "")[-3000:] + (r.stderr or "")[-3000:])
            return
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()
    try:
        raw, df = load_data()
        models, meta = load_models()
    except Exception as e:
        st.error(f"Could not load the trained models ({e}). Run `python train_model.py` and restart the app.")
        return

    def home():
        page_home(raw, df, meta)
        st.divider()
        page_about()

    def prediction():
        st.title("🔮 Prediction")
        sub = st.radio("Prediction mode", ["🚚 Sample Prediction", "🎯 Custom Prediction",
                                           "📂 Batch Prediction", "🕘 History"],
                       horizontal=True, label_visibility="collapsed", key="pred_mode")
        st.divider()
        {"🚚 Sample Prediction": lambda: page_sample(df, models, meta),
         "🎯 Custom Prediction": lambda: page_custom(df, models, meta),
         "📂 Batch Prediction": lambda: page_batch(df, models, meta),
         "🕘 History": page_history}[sub]()

    def visualization():
        st.title("📊 Plot Visualization")
        sub = st.radio("Section", ["📈 EDA Dashboard", "🤖 Model Performance", "📋 Data Explorer"],
                       horizontal=True, label_visibility="collapsed", key="viz_mode")
        st.divider()
        {"📈 EDA Dashboard": lambda: page_eda(df),
         "🤖 Model Performance": lambda: page_models(meta, models, df),
         "📋 Data Explorer": lambda: page_data(raw, df)}[sub]()

    pages = {"🏠 Home": home, "🔮 Prediction": prediction, "📊 Visualization": visualization}
    with st.sidebar:
        st.markdown("## 🚛 FuelSense")
        st.caption(f"Signed in as **{st.session_state.user['full_name']}** (@{st.session_state.user['username']})")
        choice = st.radio("Navigation", list(pages), label_visibility="collapsed")
        st.divider()
        st.caption(f"Best model: **{meta['best_model']}**")
        if st.button("🚪 Logout"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()
    pages[choice]()


main()
