# ============================================================
# optuna_tuner.py
# Hyperparameter Optimization
# ============================================================

import os
import optuna
import numpy as np

from config import DATASET_PATHS

from data_loader import load_multiple_batteries

from feature_engineering import (
    BatteryFeatureEngineer,
    MODEL_FEATURES
)

from label_generation import (
    BatteryLabelGenerator
)

from training_utils import (
    create_sequences_per_cycle,
    build_target_dictionary,
    deployment_split,
    set_seed
)

from model_architecture import (
    build_battery_model
)

# ============================================================
# CONFIG
# ============================================================

WINDOW_SIZE = 20

TARGET_COLUMNS = [
    "SOC",
    "SOH",
    "RUL",
    "capacity_fade",
    "health_index"
]

# ============================================================
# DATASET PREPARATION
# ============================================================

def prepare_data():

    timestep_df, cycle_df = (
        load_multiple_batteries(
            DATASET_PATHS
        )
    )

    engineer = (
        BatteryFeatureEngineer()
    )

    feature_df = (
        engineer.transform(
            timestep_df
        )
    )

    labeler = (
        BatteryLabelGenerator()
    )

    final_df = (
        labeler.generate_all_labels(
            feature_df
        )
    )

    split = deployment_split()

    train_df = final_df[
        final_df["battery"].isin(
            split["train"]
        )
    ]

    X_train, y_train = (

        create_sequences_per_cycle(

            train_df,

            MODEL_FEATURES,

            TARGET_COLUMNS,

            WINDOW_SIZE
        )
    )

    y_train_dict = (
        build_target_dictionary(
            y_train
        )
    )

    return (
        X_train,
        y_train_dict
    )

# ============================================================
# OBJECTIVE
# ============================================================

def objective(
    trial
):

    X_train, y_train = (
        prepare_data()
    )

    conv1 = trial.suggest_categorical(
        "conv1",
        [32, 64, 128]
    )

    conv2 = trial.suggest_categorical(
        "conv2",
        [64, 128, 256]
    )

    lstm1 = trial.suggest_categorical(
        "lstm1",
        [64, 128, 256]
    )

    lstm2 = trial.suggest_categorical(
        "lstm2",
        [32, 64, 128]
    )

    dropout = trial.suggest_float(
        "dropout",
        0.1,
        0.5
    )

    lr = trial.suggest_float(
        "lr",
        1e-5,
        1e-3,
        log=True
    )

    attention_heads = (
        trial.suggest_categorical(
            "attention_heads",
            [2,4,8]
        )
    )

    batch_size = (
        trial.suggest_categorical(
            "batch_size",
            [32,64,128]
        )
    )

    model = (

        build_battery_model(

            sequence_length=
            X_train.shape[1],

            num_features=
            X_train.shape[2],

            learning_rate=lr,

            conv_filters_1=conv1,

            conv_filters_2=conv2,

            lstm_units_1=lstm1,

            lstm_units_2=lstm2,

            dropout_rate=dropout,

            attention_heads=
            attention_heads
        )
    )

    history = model.fit(

        X_train,

        y_train,

        validation_split=0.2,

        epochs=20,

        batch_size=batch_size,

        verbose=0
    )

    val_loss = min(
        history.history[
            "val_loss"
        ]
    )

    return val_loss

# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(42)

    study = optuna.create_study(
        direction="minimize"
    )

    study.optimize(

        objective,

        n_trials=30,

        show_progress_bar=True
    )

    print("\nBest Trial")

    print(
        study.best_trial.number
    )

    print(
        study.best_trial.value
    )

    print(
        study.best_trial.params
    )

    os.makedirs(
        "optuna_results",
        exist_ok=True
    )

    with open(

        "optuna_results/best_params.txt",

        "w"

    ) as f:

        for k, v in (
            study.best_trial.params
            .items()
        ):

            f.write(
                f"{k}: {v}\n"
            )

# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()