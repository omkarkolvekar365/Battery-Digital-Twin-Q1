# ============================================================
# train_model.py
# Physics-Informed Battery Digital Twin
# Training Pipeline
# ============================================================

import os
import numpy as np
import pandas as pd

from config import DATASET_PATHS

from data_loader import (
    load_multiple_batteries
)

from feature_engineering import (
    BatteryFeatureEngineer,
    MODEL_FEATURES
)

from label_generation import (
    BatteryLabelGenerator
)

from training_utils import (

    set_seed,

    create_sequences_per_cycle,

    build_target_dictionary,

    deployment_split,

    get_callbacks,

    print_dataset_summary
)

from model_architecture import (
    build_battery_model
)

# ============================================================
# CONFIG
# ============================================================

SEED = 42

WINDOW_SIZE = 20

BATCH_SIZE = 64

EPOCHS = 150

MODEL_DIR = "saved_models"

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

# ============================================================
# TARGETS
# ============================================================

TARGET_COLUMNS = [

    "SOC",

    "SOH",

    "RUL",

    "capacity_fade",

    "health_index"
]

# ============================================================
# MAIN
# ============================================================

def main():

    print("\nLoading dataset...\n")

    set_seed(SEED)

    timestep_df, cycle_df = (

        load_multiple_batteries(
            DATASET_PATHS
        )
    )

    print("\nFeature engineering...\n")

    engineer = (
        BatteryFeatureEngineer()
    )

    feature_df = (
        engineer.transform(
            timestep_df
        )
    )

    print("\nGenerating labels...\n")

    labeler = (
        BatteryLabelGenerator()
    )

    final_df = (

        labeler.generate_all_labels(
            feature_df
        )
    )

    # ========================================================
    # SPLIT
    # ========================================================

    split = deployment_split()

    train_df = final_df[
        final_df["battery"].isin(
            split["train"]
        )
    ]

    test_df = final_df[
        final_df["battery"]
        ==
        split["test"]
    ]

    # ========================================================
    # TRAIN SEQUENCES
    # ========================================================

    print(
        "\nCreating training sequences..."
    )

    X_train, y_train = (

        create_sequences_per_cycle(

            train_df,

            MODEL_FEATURES,

            TARGET_COLUMNS,

            WINDOW_SIZE
        )
    )

    print(
        "\nCreating test sequences..."
    )

    X_test, y_test = (

        create_sequences_per_cycle(

            test_df,

            MODEL_FEATURES,

            TARGET_COLUMNS,

            WINDOW_SIZE
        )
    )

    print_dataset_summary(
        X_train,
        X_test
    )

    y_train_dict = (
        build_target_dictionary(
            y_train
        )
    )

    y_test_dict = (
        build_target_dictionary(
            y_test
        )
    )

    # ========================================================
    # MODEL
    # ========================================================

    print(
        "\nBuilding model..."
    )

    model = (

        build_battery_model(

            sequence_length=
            X_train.shape[1],

            num_features=
            X_train.shape[2]
        )
    )

    model.summary()

    # ========================================================
    # CALLBACKS
    # ========================================================

    callbacks = get_callbacks(

        os.path.join(

            MODEL_DIR,

            "best_model.keras"
        )
    )

    # ========================================================
    # TRAIN
    # ========================================================

    print(
        "\nStarting training..."
    )

    history = model.fit(

        X_train,

        y_train_dict,

        validation_split=0.2,

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        callbacks=callbacks,

        verbose=1
    )

    # ========================================================
    # SAVE FINAL
    # ========================================================

    model.save(

        os.path.join(

            MODEL_DIR,

            "final_model.keras"
        )
    )

    print(
        "\nTraining complete."
    )

    # ========================================================
    # TEST PREDICTIONS
    # ========================================================

    print(
        "\nRunning evaluation..."
    )

    predictions = model.predict(
        X_test
    )

    np.save(

        os.path.join(

            MODEL_DIR,

            "test_predictions.npy"
        ),

        predictions,

        allow_pickle=True
    )

    print(
        "\nPredictions saved."
    )

    return model

# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()