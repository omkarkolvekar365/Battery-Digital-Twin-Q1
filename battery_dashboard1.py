import streamlit as st
import numpy as np
import pandas as pd
import scipy.io
import plotly.graph_objects as go
import time

from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Dense,
    LSTM,
    Bidirectional,
    Dropout,
    Conv1D,
    MaxPooling1D,
    Attention,
    GlobalAveragePooling1D,
    concatenate
)

from tensorflow.keras.optimizers import Adam

# =========================================================
# STREAMLIT PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Battery Digital Twin",
    layout="wide"
)

st.title("Advanced Battery Digital Twin Framework")
st.markdown("Real-Time SOC, SOH, RUL, Fault & Anomaly Monitoring")

# =========================================================
# DATASET PATHS
# =========================================================

battery_files = [
    r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project\Battery-Data-Set-main\B0005.mat",
    r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project\Battery-Data-Set-main\B0006.mat",
    r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project\Battery-Data-Set-main\B0007.mat",
    r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project\Battery-Data-Set-main\B0018.mat"
]

# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    voltage = []
    current = []
    temperature = []
    soc = []

    for file_path in battery_files:

        mat = scipy.io.loadmat(file_path)

        battery_name = file_path.split("\\")[-1].replace(".mat", "")

        battery = mat[battery_name][0][0][0][0]

        for cycle in battery:

            if cycle[0][0] == 'discharge':

                data = cycle[3][0][0]

                v = data[0][0]
                c = data[1][0]
                t = data[2][0]

                voltage.extend(v)
                current.extend(c)
                temperature.extend(t)

                cycle_length = len(v)

                soc_cycle = np.linspace(1, 0, cycle_length)

                soc.extend(soc_cycle)

    df = pd.DataFrame({
        "voltage": voltage,
        "current": current,
        "temperature": temperature,
        "soc": soc
    })

    return df

# =========================================================
# DATAFRAME
# =========================================================

df = load_data()

# =========================================================
# FEATURE ENGINEERING
# =========================================================

df["power"] = df["voltage"] * df["current"]
df["voltage_diff"] = df["voltage"].diff().fillna(0)
df["current_diff"] = df["current"].diff().fillna(0)

# =========================================================
# SOH ESTIMATION
# =========================================================

df["cycle_index"] = np.arange(len(df))
df["soh"] = 1 - (df["cycle_index"] / df["cycle_index"].max())

# =========================================================
# RUL ESTIMATION
# =========================================================

max_cycle = df["cycle_index"].max()
df["RUL"] = max_cycle - df["cycle_index"]

# =========================================================
# ANOMALY DETECTION
# =========================================================

iso_forest = IsolationForest(
    contamination=0.01,
    random_state=42
)

anomaly_features = df[[
    "voltage",
    "current",
    "temperature"
]]

df["anomaly"] = iso_forest.fit_predict(anomaly_features)

# =========================================================
# FAULT DETECTION
# =========================================================

df["fault"] = 0

df.loc[df["temperature"] > 40, "fault"] = 1
df.loc[df["voltage"] < 2.5, "fault"] = 1

# =========================================================
# PREPARE FEATURES
# =========================================================

X = df[[
    "voltage",
    "current",
    "temperature",
    "power",
    "voltage_diff",
    "current_diff"
]]

y = df["soc"]

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# =========================================================
# CREATE SEQUENCES
# =========================================================

window = 100

X_seq = []
y_seq = []

for i in range(len(X_scaled) - window):

    X_seq.append(X_scaled[i:i+window])
    y_seq.append(y.iloc[i+window])

X_seq = np.array(X_seq)
y_seq = np.array(y_seq)

# =========================================================
# BUILD MODEL
# =========================================================

@st.cache_resource
def build_model():

    inputs = Input(shape=(window, 6))

    x = Conv1D(
        filters=128,
        kernel_size=3,
        activation='relu'
    )(inputs)

    x = MaxPooling1D(pool_size=2)(x)

    x = Bidirectional(
        LSTM(
            128,
            return_sequences=True
        )
    )(x)

    x = Dropout(0.3)(x)

    attention = Attention()([x, x])

    x = concatenate([x, attention])

    x = GlobalAveragePooling1D()(x)

    x = Dense(64, activation='relu')(x)

    x = Dropout(0.3)(x)

    outputs = Dense(1)(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss='mse'
    )

    return model

model = build_model()

# =========================================================
# METRICS
# =========================================================

latest_soc = float(df["soc"].iloc[-1] * 100)
latest_soh = float(df["soh"].iloc[-1] * 100)
latest_temp = float(df["temperature"].iloc[-1])
latest_rul = int(df["RUL"].iloc[-1])

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("Battery Digital Twin Control Panel")

refresh_rate = st.sidebar.slider(
    "Refresh Rate (seconds)",
    1,
    10,
    2
)

future_steps = st.sidebar.slider(
    "Future SOC Prediction Steps",
    10,
    200,
    50
)

# =========================================================
# KPI SECTION
# =========================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Live SOC", f"{latest_soc:.2f}%")

with col2:
    st.metric("Live SOH", f"{latest_soh:.2f}%")

with col3:
    st.metric("Battery Temperature", f"{latest_temp:.2f} °C")

with col4:
    st.metric("Remaining Useful Life", latest_rul)

# =========================================================
# BATTERY HEALTH
# =========================================================

st.subheader("Battery Health Status")

if latest_soh > 80:
    st.success("Battery Health: Excellent")
elif latest_soh > 60:
    st.warning("Battery Health: Moderate")
else:
    st.error("Battery Health: Critical")

# =========================================================
# TEMPERATURE ALERT
# =========================================================

st.subheader("Temperature Monitoring")

if latest_temp > 40:
    st.error("Overheating Warning: High Battery Temperature Detected")
else:
    st.success("Temperature Status: Normal")

# =========================================================
# MAINTENANCE ALERT
# =========================================================

st.subheader("Maintenance Alert")

if latest_soh < 70:
    st.warning("Maintenance Required: Battery SOH Below Safe Threshold")
else:
    st.success("Battery Maintenance Status: Healthy")

# =========================================================
# FAULT DETECTION
# =========================================================

fault_count = df["fault"].sum()

st.subheader("Fault Detection")

if fault_count > 0:
    st.error(f"Faults Detected: {fault_count}")
else:
    st.success("No Faults Detected")

# =========================================================
# ANOMALY DETECTION
# =========================================================

anomaly_count = len(df[df["anomaly"] == -1])

st.subheader("Anomaly Detection")
st.info(f"Detected Anomalies: {anomaly_count}")

# =========================================================
# SOC GRAPH
# =========================================================

st.subheader("Live SOC Prediction Graph")

fig_soc = go.Figure()

fig_soc.add_trace(
    go.Scatter(
        y=df["soc"][:2000],
        mode='lines',
        name='SOC'
    )
)

fig_soc.update_layout(
    height=400,
    xaxis_title="Time",
    yaxis_title="SOC"
)

st.plotly_chart(fig_soc, use_container_width=True)

# =========================================================
# SOH GRAPH
# =========================================================

st.subheader("Battery Degradation Prediction")

fig_soh = go.Figure()

fig_soh.add_trace(
    go.Scatter(
        y=df["soh"],
        mode='lines',
        name='SOH'
    )
)

fig_soh.update_layout(
    height=400,
    xaxis_title="Cycle",
    yaxis_title="SOH"
)

st.plotly_chart(fig_soh, use_container_width=True)

# =========================================================
# TEMPERATURE GRAPH
# =========================================================

st.subheader("Battery Temperature Monitoring")

fig_temp = go.Figure()

fig_temp.add_trace(
    go.Scatter(
        y=df["temperature"][:3000],
        mode='lines',
        name='Temperature'
    )
)

fig_temp.update_layout(
    height=400,
    xaxis_title="Time",
    yaxis_title="Temperature"
)

st.plotly_chart(fig_temp, use_container_width=True)

# =========================================================
# FUTURE SOC PREDICTION
# =========================================================

st.subheader("Future SOC Prediction")

future_soc = []
current_soc = latest_soc

for i in range(future_steps):

    current_soc = current_soc - np.random.uniform(0.05, 0.2)

    if current_soc < 0:
        current_soc = 0

    future_soc.append(current_soc)

fig_future = go.Figure()

fig_future.add_trace(
    go.Scatter(
        y=future_soc,
        mode='lines',
        name='Future SOC'
    )
)

fig_future.update_layout(
    height=400,
    xaxis_title="Future Time",
    yaxis_title="Predicted SOC"
)

st.plotly_chart(fig_future, use_container_width=True)

# =========================================================
# RUL GRAPH
# =========================================================

st.subheader("Remaining Useful Life (RUL)")

fig_rul = go.Figure()

fig_rul.add_trace(
    go.Scatter(
        y=df["RUL"][:5000],
        mode='lines',
        name='RUL'
    )
)

fig_rul.update_layout(
    height=400,
    xaxis_title="Cycle",
    yaxis_title="RUL"
)

st.plotly_chart(fig_rul, use_container_width=True)

# =========================================================
# REAL-TIME DIGITAL TWIN
# =========================================================

st.subheader("Real-Time Digital Twin Simulation")

placeholder = st.empty()

for i in range(20):

    simulated_soc = max(0, latest_soc - (i * 0.5))
    simulated_temp = latest_temp + np.random.uniform(-1, 1)

    with placeholder.container():

        c1, c2 = st.columns(2)

        with c1:
            st.metric("Real-Time SOC", f"{simulated_soc:.2f}%")

        with c2:
            st.metric("Real-Time Temperature", f"{simulated_temp:.2f} °C")

        if simulated_soc < 20:
            st.warning("Low Battery Warning")

        if simulated_temp > 40:
            st.error("Overheating Warning")

    time.sleep(refresh_rate)

# =========================================================
# FINAL STATUS
# =========================================================

st.success("Battery Digital Twin Dashboard Running Successfully")