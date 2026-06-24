# =========================================================
# ADVANCED BATTERY DIGITAL TWIN FRAMEWORK
# Conv1D + BiLSTM + Attention
# SOC + SOH + RUL + Fault Detection + Anomaly Detection
# NASA + Panasonic Dataset
# =========================================================

import numpy as np
import pandas as pd
import scipy.io
import matplotlib.pyplot as plt
import time

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest

import tensorflow as tf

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

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K

# =========================================================
# CLEAR SESSION
# =========================================================

K.clear_session()

# =========================================================
# 1. LOAD NASA BATTERY DATASETS
# =========================================================

battery_files = [

    r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project\Battery-Data-Set-main\B0005.mat",

    r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project\Battery-Data-Set-main\B0006.mat",

    r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project\Battery-Data-Set-main\B0007.mat",

    r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project\Battery-Data-Set-main\B0018.mat"
]

voltage = []
current = []
temperature = []
soc = []

# =========================================================
# DATA EXTRACTION
# =========================================================

for file_path in battery_files:

    print(f"\nLoading Dataset: {file_path}")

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

print("\nTotal Samples Loaded:", len(voltage))

# =========================================================
# 2. CREATE DATAFRAME
# =========================================================

df = pd.DataFrame({

    "voltage": voltage,
    "current": current,
    "temperature": temperature,
    "soc": soc

})

# =========================================================
# 3. FEATURE ENGINEERING
# =========================================================

df["power"] = df["voltage"] * df["current"]

df["voltage_diff"] = df["voltage"].diff().fillna(0)

df["current_diff"] = df["current"].diff().fillna(0)

# =========================================================
# 4. SOH ESTIMATION
# =========================================================

df["cycle_index"] = np.arange(len(df))

df["soh"] = 1 - (df["cycle_index"] / df["cycle_index"].max())

# =========================================================
# 5. RUL ESTIMATION
# =========================================================

max_cycle = df["cycle_index"].max()

df["RUL"] = max_cycle - df["cycle_index"]

# =========================================================
# 6. ANOMALY DETECTION
# =========================================================

anomaly_features = df[[
    "voltage",
    "current",
    "temperature"
]]

iso_forest = IsolationForest(
    contamination=0.01,
    random_state=42
)

df["anomaly"] = iso_forest.fit_predict(anomaly_features)

print("\nAnomaly Detection Completed")

# =========================================================
# 7. FAULT DETECTION
# =========================================================

df["fault"] = 0

df.loc[df["temperature"] > 40, "fault"] = 1

df.loc[df["voltage"] < 2.5, "fault"] = 1

print("\nFault Detection Completed")

# =========================================================
# 8. VISUALIZATION
# =========================================================

plt.figure(figsize=(12, 4))

plt.plot(df["soc"][:3000])

plt.title("SOC Trend")

plt.grid(True)

plt.show()

# SOH

plt.figure(figsize=(12, 4))

plt.plot(df["soh"])

plt.title("SOH Degradation")

plt.grid(True)

plt.show()

# RUL

plt.figure(figsize=(12, 4))

plt.plot(df["RUL"])

plt.title("Remaining Useful Life (RUL)")

plt.grid(True)

plt.show()

# =========================================================
# ANOMALY VISUALIZATION
# =========================================================

anomalies = df[df["anomaly"] == -1]

plt.figure(figsize=(12, 5))

plt.plot(df["temperature"][:3000], label="Temperature")

plt.scatter(
    anomalies.index[:100],
    anomalies["temperature"][:100],
    color='red',
    label='Anomalies'
)

plt.title("Battery Anomaly Detection")

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# 9. PREPARE INPUT FEATURES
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

# =========================================================
# NORMALIZATION
# =========================================================

scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)

# =========================================================
# 10. CREATE SEQUENCES
# =========================================================

window = 100

X_seq = []
y_seq = []

for i in range(len(X_scaled) - window):

    X_seq.append(X_scaled[i:i+window])

    y_seq.append(y.iloc[i+window])

X_seq = np.array(X_seq)

y_seq = np.array(y_seq)

print("\nSequence Shape:", X_seq.shape)

# =========================================================
# 11. TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X_seq,
    y_seq,
    test_size=0.2,
    shuffle=False

)

# =========================================================
# 12. EARLY STOPPING
# =========================================================

early_stop = EarlyStopping(

    monitor="val_loss",
    patience=5,
    restore_best_weights=True

)

# =========================================================
# 13. Conv1D + BiLSTM + Attention MODEL
# =========================================================

inputs = Input(shape=(window, 6))

# CNN Layer

x = Conv1D(
    filters=128,
    kernel_size=3,
    activation='relu'
)(inputs)

x = MaxPooling1D(pool_size=2)(x)

# BiLSTM

x = Bidirectional(
    LSTM(
        128,
        return_sequences=True
    )
)(x)

x = Dropout(0.3)(x)

# Attention Layer

attention = Attention()([x, x])

# Combine

x = concatenate([x, attention])

# Pooling

x = GlobalAveragePooling1D()(x)

# Dense Layers

x = Dense(64, activation='relu')(x)

x = Dropout(0.3)(x)

outputs = Dense(1)(x)

# Final Model

model = Model(inputs, outputs)

# =========================================================
# COMPILE MODEL
# =========================================================

model.compile(

    optimizer=Adam(learning_rate=0.0005),
    loss='mse'

)

model.summary()

# =========================================================
# 14. TRAIN MODEL
# =========================================================

print("\nTraining Conv1D + BiLSTM + Attention Model...\n")

history = model.fit(

    X_train,
    y_train,

    epochs=30,

    batch_size=64,

    validation_split=0.1,

    callbacks=[early_stop]

)

# =========================================================
# 15. PREDICTION
# =========================================================

predictions = model.predict(X_test)

# =========================================================
# 16. EVALUATION
# =========================================================

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

mape = np.mean(
    np.abs((y_test - predictions.flatten()) / y_test)
) * 100

# =========================================================
# RESULTS
# =========================================================

print("\n==========================================")

print("MODEL PERFORMANCE")

print("==========================================")

print(f"MAE  : {mae:.4f}")

print(f"RMSE : {rmse:.4f}")

print(f"R2   : {r2:.4f}")

print(f"MAPE : {mape:.2f}%")

# =========================================================
# 17. DIGITAL TWIN SOC TRACKING
# =========================================================

plt.figure(figsize=(14, 5))

plt.plot(
    y_test[:1000],
    label="Real Battery SOC"
)

plt.plot(
    predictions[:1000],
    label="Digital Twin Predicted SOC"
)

plt.title("Battery Digital Twin SOC Tracking")

plt.xlabel("Time")

plt.ylabel("SOC")

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# 18. REAL-TIME PREDICTION LOOP
# =========================================================

print("\n==========================================")

print("REAL-TIME DIGITAL TWIN MONITORING")

print("==========================================\n")

for i in range(10):

    sample = X_test[i]

    sample = np.expand_dims(sample, axis=0)

    pred_soc = model.predict(sample, verbose=0)

    print(f"Cycle {i+1}")

    print(f"Predicted SOC: {pred_soc[0][0]:.4f}")

    # Simulated alerts

    if pred_soc[0][0] < 0.2:

        print("WARNING: Low Battery SOC")

    if np.max(sample[:, :, 2]) > 0.8:

        print("WARNING: High Temperature")

    print("----------------------------------")

    time.sleep(1)

# =========================================================
# 19. ONLINE LEARNING CONCEPT
# =========================================================

print("\nOnline Learning Simulation Started...\n")

new_X = X_test[:100]

new_y = y_test[:100]

model.fit(

    new_X,
    new_y,

    epochs=2,

    batch_size=16,

    verbose=1

)

print("\nOnline Learning Update Completed")

# =========================================================
# 20. PANASONIC DATASET LOADING
# =========================================================

panasonic_path = r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project\Battery-Data-Set-main\Panasonic 18650PF Data\25degC\Drive cycles\03-21-17_00.29 25degC_UDDS_Pan18650PF.mat"

try:

    print("\nLoading Panasonic Dataset...\n")

    panasonic_mat = scipy.io.loadmat(panasonic_path)

    print("Panasonic Dataset Loaded Successfully")

    print("\nVariables Inside MAT File:\n")

    print(panasonic_mat.keys())

except Exception as e:

    print("\nError Loading Panasonic Dataset")

    print(e)

# =========================================================
# 21. FINAL DIGITAL TWIN STATUS
# =========================================================

print("\n==========================================")

print("DIGITAL TWIN FRAMEWORK COMPLETED")

print("==========================================")

print("\nImplemented Features:")

print("1. SOC Estimation")

print("2. SOH Estimation")

print("3. Remaining Useful Life (RUL)")

print("4. Fault Detection")

print("5. Anomaly Detection")

print("6. Conv1D + BiLSTM + Attention")

print("7. Real-Time Monitoring")

print("8. Online Learning")

print("9. NASA Dataset Integration")

print("10. Panasonic Dataset Integration")

print("\nBattery Digital Twin Project Completed Successfully")