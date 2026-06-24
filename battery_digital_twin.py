# =========================================================
# BATTERY DIGITAL TWIN PROJECT
# NASA + PANASONIC DATASET
# SOC PREDICTION USING DEEP LEARNING
# =========================================================

import numpy as np
import pandas as pd
import scipy.io
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    GRU,
    Dense,
    Dropout,
    Conv1D,
    MaxPooling1D,
    Bidirectional
)

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K

# =========================================================
# CLEAR OLD TENSORFLOW SESSION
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
# EXTRACT NASA DATA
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

            # SOC decreases from 1 → 0

            soc_cycle = np.linspace(1, 0, cycle_length)

            soc.extend(soc_cycle)

print("\nTotal NASA Samples Loaded:", len(voltage))

# =========================================================
# 2. CREATE DATAFRAME
# =========================================================

df = pd.DataFrame({

    "voltage": voltage,
    "current": current,
    "temperature": temperature,
    "soc": soc

})

print("\nDataset Preview:\n")

print(df.head())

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
# 5. VISUALIZATION
# =========================================================

plt.figure(figsize=(10, 4))

plt.plot(df["soh"])

plt.title("Battery SOH Degradation")

plt.xlabel("Cycle")

plt.ylabel("SOH")

plt.grid(True)

plt.show()

# Voltage Plot

plt.figure(figsize=(10, 4))

plt.plot(df["voltage"][:2000])

plt.title("Voltage vs Time")

plt.xlabel("Time")

plt.ylabel("Voltage")

plt.grid(True)

plt.show()

# Current Plot

plt.figure(figsize=(10, 4))

plt.plot(df["current"][:2000])

plt.title("Current vs Time")

plt.xlabel("Time")

plt.ylabel("Current")

plt.grid(True)

plt.show()

# Temperature Plot

plt.figure(figsize=(10, 4))

plt.plot(df["temperature"][:2000])

plt.title("Temperature vs Time")

plt.xlabel("Time")

plt.ylabel("Temperature")

plt.grid(True)

plt.show()

# SOC vs Voltage

plt.figure(figsize=(8, 6))

plt.scatter(df["voltage"][:2000], df["soc"][:2000], s=5)

plt.title("SOC vs Voltage")

plt.xlabel("Voltage")

plt.ylabel("SOC")

plt.grid(True)

plt.show()

# =========================================================
# 6. PREPARE INPUT FEATURES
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
# 7. CREATE TIME SEQUENCES
# =========================================================

window = 100

X_seq = []
y_seq = []

for i in range(len(X_scaled) - window):

    X_seq.append(X_scaled[i:i + window])

    y_seq.append(y.iloc[i + window])

X_seq = np.array(X_seq)

y_seq = np.array(y_seq)

print("\nSequence Shape:", X_seq.shape)

# =========================================================
# 8. TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X_seq,
    y_seq,
    test_size=0.2,
    shuffle=False

)

# =========================================================
# 9. EARLY STOPPING
# =========================================================

early_stop = EarlyStopping(

    monitor="val_loss",
    patience=5,
    restore_best_weights=True

)

# =========================================================
# 10. LSTM MODEL
# =========================================================

lstm_model = Sequential()

lstm_model.add(

    LSTM(
        128,
        return_sequences=True,
        input_shape=(window, 6)
    )

)

lstm_model.add(Dropout(0.3))

lstm_model.add(LSTM(64))

lstm_model.add(Dropout(0.3))

lstm_model.add(Dense(32, activation="relu"))

lstm_model.add(Dense(1))

lstm_model.compile(

    optimizer=Adam(learning_rate=0.0005),
    loss="mse"

)

print("\nTraining LSTM Model...")

lstm_model.fit(

    X_train,
    y_train,
    epochs=30,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop]

)

# =========================================================
# LSTM PREDICTION
# =========================================================

lstm_pred = lstm_model.predict(X_test)

lstm_mae = mean_absolute_error(y_test, lstm_pred)

lstm_rmse = np.sqrt(mean_squared_error(y_test, lstm_pred))

# =========================================================
# 11. GRU MODEL
# =========================================================

gru_model = Sequential()

gru_model.add(

    GRU(
        128,
        return_sequences=True,
        input_shape=(window, 6)
    )

)

gru_model.add(Dropout(0.3))

gru_model.add(GRU(64))

gru_model.add(Dense(1))

gru_model.compile(

    optimizer=Adam(learning_rate=0.0005),
    loss="mse"

)

print("\nTraining GRU Model...")

gru_model.fit(

    X_train,
    y_train,
    epochs=30,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop]

)

# =========================================================
# GRU PREDICTION
# =========================================================

gru_pred = gru_model.predict(X_test)

gru_mae = mean_absolute_error(y_test, gru_pred)

gru_rmse = np.sqrt(mean_squared_error(y_test, gru_pred))

# =========================================================
# 12. BiLSTM MODEL
# =========================================================

bilstm_model = Sequential()

bilstm_model.add(

    Bidirectional(
        LSTM(64),
        input_shape=(window, 6)
    )

)

bilstm_model.add(Dense(1))

bilstm_model.compile(

    optimizer=Adam(learning_rate=0.0005),
    loss="mse"

)

print("\nTraining BiLSTM Model...")

bilstm_model.fit(

    X_train,
    y_train,
    epochs=30,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop]

)

# =========================================================
# BiLSTM PREDICTION
# =========================================================

bilstm_pred = bilstm_model.predict(X_test)

bilstm_mae = mean_absolute_error(y_test, bilstm_pred)

bilstm_rmse = np.sqrt(mean_squared_error(y_test, bilstm_pred))

# =========================================================
# 13. CNN-LSTM MODEL
# =========================================================

cnn_model = Sequential()

cnn_model.add(

    Conv1D(
        64,
        3,
        activation="relu",
        input_shape=(window, 6)
    )

)

cnn_model.add(MaxPooling1D(2))

cnn_model.add(LSTM(64))

cnn_model.add(Dense(1))

cnn_model.compile(

    optimizer=Adam(learning_rate=0.0005),
    loss="mse"

)

print("\nTraining CNN-LSTM Model...")

cnn_model.fit(

    X_train,
    y_train,
    epochs=30,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop]

)

# =========================================================
# CNN-LSTM PREDICTION
# =========================================================

cnn_pred = cnn_model.predict(X_test)

cnn_mae = mean_absolute_error(y_test, cnn_pred)

cnn_rmse = np.sqrt(mean_squared_error(y_test, cnn_pred))

# =========================================================
# 14. MODEL COMPARISON
# =========================================================

results = pd.DataFrame({

    "Model": ["LSTM", "GRU", "BiLSTM", "CNN-LSTM"],

    "MAE": [
        lstm_mae,
        gru_mae,
        bilstm_mae,
        cnn_mae
    ],

    "RMSE": [
        lstm_rmse,
        gru_rmse,
        bilstm_rmse,
        cnn_rmse
    ]
})

print("\n================================================")

print("MODEL COMPARISON RESULTS")

print("================================================\n")

print(results)

# =========================================================
# 15. RMSE COMPARISON GRAPH
# =========================================================

plt.figure(figsize=(6, 4))

plt.bar(results["Model"], results["RMSE"])

plt.title("RMSE Comparison of Models")

plt.ylabel("RMSE")

plt.grid(True)

plt.show()

# =========================================================
# 16. DIGITAL TWIN SOC TRACKING
# =========================================================

plt.figure(figsize=(12, 5))

plt.plot(y_test[:1000], label="Real Battery SOC")

plt.plot(lstm_pred[:1000], label="Digital Twin SOC")

plt.title("Battery Digital Twin SOC Tracking")

plt.xlabel("Time")

plt.ylabel("SOC")

plt.legend()

plt.grid(True)

plt.show()

# =========================================================
# 17. PANASONIC DATASET LOADING
# =========================================================

panasonic_path = r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project\Battery-Data-Set-main\Panasonic 18650PF Data\25degC\Drive cycles\03-21-17_00.29 25degC_UDDS_Pan18650PF.mat"

try:

    print("\nLoading Panasonic Dataset...\n")

    panasonic_mat = scipy.io.loadmat(panasonic_path)

    print("Panasonic Dataset Loaded Successfully\n")

    print("MAT FILE VARIABLES:\n")

    print(panasonic_mat.keys())

except Exception as e:

    print("\nError Loading Panasonic Dataset")

    print(e)

# =========================================================
# PROJECT COMPLETE
# =========================================================

print("\nBattery Digital Twin Project Execution Completed Successfully")