# ============================================================
# lobo_validation.py
# Full 4-Fold LOBO Validation
# ============================================================

import os
import json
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

    build_lobo_folds,

    calculate_metrics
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

EPOCHS = 100

RESULTS_DIR = "lobo_results"

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

TARGET_COLUMNS = [

    "SOC",

    "SOH",

    "RUL",

    "capacity_fade",

    "health_index"
]

# ============================================================
# EVALUATE SINGLE FOLD
# ============================================================

def evaluate_fold(

    model,

    X_test,

    y_test
):

    predictions = model.predict(
        X_test,
        verbose=0
    )

    results = {}

    target_names = [

        "SOC",

        "SOH",

        "RUL",

        "capacity_fade",

        "health_index"
    ]

    for idx, target in enumerate(
        target_names
    ):

        pred = predictions[idx].flatten()

        true = y_test[target]

        results[target] = (
            calculate_metrics(
                true,
                pred
            )
        )

    return results

# ============================================================
# SAVE FOLD
# ============================================================

def save_fold_metrics(

    fold_name,

    metrics
):

    filepath = os.path.join(

        RESULTS_DIR,

        f"{fold_name}.json"
    )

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
# MEAN STD TABLE
# ============================================================

def build_summary_table(
    all_results
):

    rows = []

    for target in [

        "SOC",

        "SOH",

        "RUL"
    ]:

        maes = []
        rmses = []
        r2s = []

        for fold_result in all_results:

            maes.append(
                fold_result[target]["MAE"]
            )

            rmses.append(
                fold_result[target]["RMSE"]
            )

            r2s.append(
                fold_result[target]["R2"]
            )

        rows.append({

            "Target":
                target,

            "MAE_mean":
                np.mean(maes),

            "MAE_std":
                np.std(maes),

            "RMSE_mean":
                np.mean(rmses),

            "RMSE_std":
                np.std(rmses),

            "R2_mean":
                np.mean(r2s),

            "R2_std":
                np.std(r2s)
        })

    return pd.DataFrame(rows)

# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\nLoading batteries..."
    )

    set_seed(SEED)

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

    folds = (
        build_lobo_folds(
            final_df
        )
    )

    all_fold_results = []

    # ========================================================
    # LOOP FOLDS
    # ========================================================

    for fold_idx, fold in enumerate(
        folds
    ):

        print(
            f"\n{'='*60}"
        )

        print(
            f"LOBO Fold {fold_idx+1}"
        )

        print(
            "Train:",
            fold["train"]
        )

        print(
            "Test:",
            fold["test"]
        )

        print(
            f"{'='*60}"
        )

        train_df = final_df[
            final_df["battery"]
            .isin(
                fold["train"]
            )
        ]

        test_df = final_df[
            final_df["battery"]
            ==
            fold["test"]
        ]

        X_train, y_train = (

            create_sequences_per_cycle(

                train_df,

                MODEL_FEATURES,

                TARGET_COLUMNS,

                WINDOW_SIZE
            )
        )

        X_test, y_test = (

            create_sequences_per_cycle(

                test_df,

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

        model = (

            build_battery_model(

                sequence_length=
                X_train.shape[1],

                num_features=
                X_train.shape[2]
            )
        )

        history = model.fit(

            X_train,

            y_train_dict,

            validation_split=0.2,

            epochs=EPOCHS,

            batch_size=BATCH_SIZE,

            verbose=1
        )

        fold_metrics = (

            evaluate_fold(

                model,

                X_test,

                y_test
            )
        )

        all_fold_results.append(
            fold_metrics
        )

        save_fold_metrics(

            f"fold_{fold_idx+1}",

            fold_metrics
        )

        print(
            "\nFold Results:"
        )

        print(
            json.dumps(

                fold_metrics,

                indent=4
            )
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary_df = (
        build_summary_table(
            all_fold_results
        )
    )

    summary_path = os.path.join(

        RESULTS_DIR,

        "lobo_summary.csv"
    )

    summary_df.to_csv(

        summary_path,

        index=False
    )

    print(
        "\nLOBO SUMMARY"
    )

    print(
        summary_df
    )

    print(
        f"\nSaved to {summary_path}"
    )

# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()