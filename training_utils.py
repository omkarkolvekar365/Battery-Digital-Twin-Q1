# ============================================================
# training_utils.py
# Physics-Informed Battery Digital Twin
# Training Utilities
# ============================================================

import os
import json
import random

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import tensorflow as tf

# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    tf.random.set_seed(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

# ============================================================
# SAFE SEQUENCE GENERATION
# ============================================================

def create_sequences_per_cycle(
    dataframe,
    feature_columns,
    target_columns,
    window_size=20
):

    X = []

    y = {
        target: []
        for target in target_columns
    }

    grouped = dataframe.groupby(
        ["battery", "cycle"],
        sort=False
    )

    for (_, _), cycle_df in grouped:

        cycle_df = cycle_df.reset_index(
            drop=True
        )

        if len(cycle_df) <= window_size:
            continue

        feature_matrix = (
            cycle_df[
                feature_columns
            ].values
        )

        for i in range(
            len(cycle_df)
            - window_size
        ):

            end_idx = (
                i
                + window_size
            )

            X.append(
                feature_matrix[
                    i:end_idx
                ]
            )

            target_row = (
                cycle_df.iloc[
                    end_idx - 1
                ]
            )

            for target in target_columns:

                y[target].append(
                    target_row[target]
                )

    X = np.asarray(
        X,
        dtype=np.float32
    )

    for target in y:

        y[target] = np.asarray(
            y[target],
            dtype=np.float32
        )

    return X, y

# ============================================================
# LOBO SPLITS
# ============================================================

def build_lobo_folds(
    dataframe
):

    batteries = sorted(
        dataframe["battery"]
        .unique()
        .tolist()
    )

    folds = []

    for test_battery in batteries:

        train_batteries = [

            b

            for b in batteries

            if b != test_battery
        ]

        folds.append(

            {
                "train":
                    train_batteries,

                "test":
                    test_battery
            }
        )

    return folds

# ============================================================
# DEPLOYMENT SPLIT
# ============================================================

def deployment_split():

    return {

        "train": [

            "B0005",
            "B0006",
            "B0007"
        ],

        "test":
            "B0018"
    }

# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred
):

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    epsilon = 1e-6

    mape = np.mean(

        np.abs(

            (
                y_true
                -
                y_pred
            )

            /

            (
                y_true
                + epsilon
            )

        )

    ) * 100

    return {

        "MAE":
            float(mae),

        "RMSE":
            float(rmse),

        "MAPE":
            float(mape),

        "R2":
            float(r2)
    }

# ============================================================
# MULTI OUTPUT METRICS
# ============================================================

def evaluate_multitask_predictions(

    y_true_dict,

    y_pred_dict
):

    results = {}

    for target in y_true_dict:

        results[target] = (

            calculate_metrics(

                y_true_dict[target],

                y_pred_dict[target]
            )
        )

    return results

# ============================================================
# SAVE METRICS
# ============================================================

def save_metrics(

    metrics,

    filepath
):

    with open(

        filepath,

        "w"

    ) as f:

        json.dump(

            metrics,

            f,

            indent=4
        )

# ============================================================
# SAVE HISTORY
# ============================================================

def save_history(

    history,

    filepath
):

    history_df = pd.DataFrame(

        history.history
    )

    history_df.to_csv(

        filepath,

        index=False
    )

# ============================================================
# CALLBACKS
# ============================================================

def get_callbacks(

    model_path
):

    early_stop = (

        tf.keras.callbacks.EarlyStopping(

            monitor="val_loss",

            patience=15,

            restore_best_weights=True,

            verbose=1
        )
    )

    reduce_lr = (

        tf.keras.callbacks.ReduceLROnPlateau(

            monitor="val_loss",

            factor=0.5,

            patience=5,

            min_lr=1e-6,

            verbose=1
        )
    )

    checkpoint = (

        tf.keras.callbacks.ModelCheckpoint(

            filepath=model_path,

            monitor="val_loss",

            save_best_only=True,

            verbose=1
        )
    )

    return [

        early_stop,

        reduce_lr,

        checkpoint
    ]

# ============================================================
# PREDICTION PARSER
# ============================================================

def parse_predictions(
    predictions
):

    return {

        "SOC":
            predictions[0]
            .flatten(),

        "SOH":
            predictions[1]
            .flatten(),

        "RUL":
            predictions[2]
            .flatten(),

        "capacity_fade":
            predictions[3]
            .flatten(),

        "health_index":
            predictions[4]
            .flatten()
    }

# ============================================================
# TARGET DICTIONARY
# ============================================================

def build_target_dictionary(
    y
):

    return {

        "soc_output":
            y["SOC"],

        "soh_output":
            y["SOH"],

        "rul_output":
            y["RUL"],

        "capacity_output":
            y["capacity_fade"],

        "health_output":
            y["health_index"]
    }

# ============================================================
# MODEL INPUT INFO
# ============================================================

def print_dataset_summary(

    X_train,

    X_test
):

    print("\n")

    print("=" * 60)

    print("DATASET SUMMARY")

    print("=" * 60)

    print(

        "X_train:",

        X_train.shape
    )

    print(

        "X_test:",

        X_test.shape
    )

    print(

        "Sequence Length:",

        X_train.shape[1]
    )

    print(

        "Features:",

        X_train.shape[2]
    )

    print("=" * 60)

# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print(

        "training_utils.py loaded successfully."
    )