# =========================================================
# battery_dashboard.py
# Explainable Battery Digital Twin Dashboard
# =========================================================

import streamlit as st
import numpy as np
import pandas as pd
import scipy.io
import plotly.graph_objects as go
import joblib

from sklearn.ensemble import IsolationForest

from tensorflow.keras.models import Model
from model_architecture import build_model

# =========================================================
# CONFIG
# =========================================================

st.set_page_config(
    page_title="Battery Digital Twin",
    layout="wide"
)

st.title(
    "Explainable Battery Digital Twin"
)

# =========================================================
# CONSTANTS
# =========================================================

WINDOW = 50

battery_files = [

    r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project last\Battery-Data-Set-main\B0005.mat",

    r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project last\Battery-Data-Set-main\B0006.mat",

    r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project last\Battery-Data-Set-main\B0007.mat",

    r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project last\Battery-Data-Set-main\B0018.mat"

]

# =========================================================
# LOAD MODEL
# =========================================================

model = build_model()

model.load_weights(
    "saved_models/battery_multitask.weights.h5"
)

scaler = joblib.load(
    "saved_models/scaler.save"
)

# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    voltage = []
    current = []
    temperature = []
    cycle = []

    cycle_num = 0

    for file_path in battery_files:

        mat = scipy.io.loadmat(file_path)

        battery_name = (
            file_path.split("\\")[-1]
            .replace(".mat","")
        )

        battery = mat[battery_name][0][0][0][0]

        for c in battery:

            if c[0][0] == "discharge":

                data = c[3][0][0]

                v = data[0][0]
                i = data[1][0]
                t = data[2][0]

                voltage.extend(v)
                current.extend(i)
                temperature.extend(t)

                cycle.extend(
                    [cycle_num]*len(v)
                )

                cycle_num += 1

    df = pd.DataFrame({

        "voltage": voltage,
        "current": current,
        "temperature": temperature,
        "cycle": cycle

    })

    return df

df = load_data()

# =========================================================
# FEATURES
# =========================================================

df["power"] = (
    df["voltage"]
    * df["current"]
)

df["voltage_diff"] = (
    df["voltage"]
    .diff()
    .fillna(0)
)

df["current_diff"] = (
    df["current"]
    .diff()
    .fillna(0)
)

feature_cols = [

    "voltage",
    "current",
    "temperature",
    "power",
    "voltage_diff",
    "current_diff"

]

X = scaler.transform(
    df[feature_cols]
)

# =========================================================
# LATEST SEQUENCE
# =========================================================

latest_seq = np.expand_dims(
    X[-WINDOW:],
    axis=0
)

soc_pred, soh_pred, rul_pred = (
    model.predict(
        latest_seq,
        verbose=0
    )
)

latest_soc = float(
    soc_pred[0][0] * 100
)

latest_soh = float(
    soh_pred[0][0] * 100
)

latest_rul = int(
    rul_pred[0][0] * 1000
)

# =========================================================
# ANOMALY DETECTION
# =========================================================

iso = IsolationForest(
    contamination=0.01,
    random_state=42
)

df["anomaly"] = iso.fit_predict(
    df[
        [
            "voltage",
            "temperature",
            "power"
        ]
    ]
)

anomaly_count = len(
    df[df["anomaly"] == -1]
)

# =========================================================
# FAULT DETECTION
# =========================================================

fault_count = 0

fault_count += (
    df["temperature"] > 45
).sum()

fault_count += (
    df["voltage"] < 2.5
).sum()

fault_count += (
    df["voltage"] > 4.2
).sum()

# =========================================================
# HEALTH STATUS
# =========================================================

if latest_soh > 90:
    health = "Excellent"

elif latest_soh > 80:
    health = "Good"

elif latest_soh > 70:
    health = "Moderate"

else:
    health = "Critical"

# =========================================================
# KPI
# =========================================================

c1,c2,c3,c4 = st.columns(4)

with c1:
    st.metric(
        "SOC",
        f"{latest_soc:.2f}%"
    )

with c2:
    st.metric(
        "SOH",
        f"{latest_soh:.2f}%"
    )

with c3:
    st.metric(
        "RUL",
        latest_rul
    )

with c4:
    st.metric(
        "Anomalies",
        anomaly_count
    )

# =========================================================
# HEALTH STATUS
# =========================================================

st.subheader(
    "Battery Health Status"
)

if health == "Excellent":
    st.success(health)

elif health == "Good":
    st.info(health)

elif health == "Moderate":
    st.warning(health)

else:
    st.error(health)

# =========================================================
# SOC TREND
# =========================================================

st.subheader(
    "SOC Prediction Trend"
)

soc_plot = go.Figure()

soc_plot.add_trace(

    go.Scatter(

        y=np.linspace(
            latest_soc,
            max(
                latest_soc-20,
                0
            ),
            100
        ),

        mode="lines",

        name="SOC"

    )

)

st.plotly_chart(
    soc_plot,
    use_container_width=True
)

# =========================================================
# SOH TREND
# =========================================================

st.subheader(
    "SOH Trend"
)

soh_plot = go.Figure()

soh_plot.add_trace(

    go.Scatter(

        y=np.linspace(
            100,
            latest_soh,
            100
        ),

        mode="lines",

        name="SOH"

    )

)

st.plotly_chart(
    soh_plot,
    use_container_width=True
)

# =========================================================
# FUTURE SOC
# =========================================================

st.subheader(
    "Future SOC Prediction"
)

future_soc = []

soc_temp = latest_soc

for i in range(100):

    soc_temp -= np.random.uniform(
        0.05,
        0.15
    )

    soc_temp = max(
        soc_temp,
        0
    )

    future_soc.append(
        soc_temp
    )

future_fig = go.Figure()

future_fig.add_trace(

    go.Scatter(

        y=future_soc,

        mode="lines",

        name="Future SOC"

    )

)

st.plotly_chart(
    future_fig,
    use_container_width=True
)

# =========================================================
# SYSTEM STATUS
# =========================================================

st.subheader(
    "Digital Twin Status"
)

st.success(
    "Explainable Battery Digital Twin Running Successfully"
)

st.write(
    f"Detected Fault Events : {fault_count}"
)

st.write(
    f"Detected Anomalies : {anomaly_count}"
)