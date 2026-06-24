# ============================================================
# xgboost_baseline.py
# Traditional ML Baseline
# ============================================================

import os
import json
import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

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

# ============================================================
# CONFIG
# ============================================================

RESULT_DIR = "xgboost_results"

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)

# ============================================================
# METRICS
# ============================================================

def compute_metrics(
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

    return {

        "MAE":
            float(mae),

        "RMSE":
            float(rmse),

        "R2":
            float(r2)
    }

# ============================================================
# BUILD DATA
# ============================================================

def prepare_dataset():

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

    train_df = final_df[
        final_df["battery"].isin(
            [
                "B0005",
                "B0006",
                "B0007"
            ]
        )
    ]

    test_df = final_df[
        final_df["battery"]
        ==
        "B0018"
    ]

    X_train = train_df[
        MODEL_FEATURES
    ]

    X_test = test_df[
        MODEL_FEATURES
    ]

    return (
        X_train,
        X_test,
        train_df,
        test_df
    )

# ============================================================
# TRAIN TARGET
# ============================================================

def train_single_target(

    target_name,

    X_train,

    X_test,

    train_df,

    test_df
):

    print(
        f"\nTraining XGBoost for {target_name}"
    )

    y_train = (
        train_df[target_name]
    )

    y_test = (
        test_df[target_name]
    )

    model = XGBRegressor(

        n_estimators=500,

        max_depth=6,

        learning_rate=0.03,

        subsample=0.8,

        colsample_bytree=0.8,

        objective="reg:squarederror",

        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    metrics = compute_metrics(

        y_test,

        predictions
    )

    return (

        model,

        metrics,

        predictions
    )

# ============================================================
# MAIN
# ============================================================

def main():

    (
        X_train,
        X_test,
        train_df,
        test_df
    ) = prepare_dataset()

    results = {}

    # ========================================================
    # SOH
    # ========================================================

    soh_model, soh_metrics, soh_pred = (

        train_single_target(

            "SOH",

            X_train,

            X_test,

            train_df,

            test_df
        )
    )

    results["SOH"] = soh_metrics

    # ========================================================
    # RUL
    # ========================================================

    rul_model, rul_metrics, rul_pred = (

        train_single_target(

            "RUL",

            X_train,

            X_test,

            train_df,

            test_df
        )
    )

    results["RUL"] = rul_metrics

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    with open(

        os.path.join(

            RESULT_DIR,

            "xgboost_metrics.json"
        ),

        "w"

    ) as f:

        json.dump(

            results,

            f,

            indent=4
        )

    comparison_df = pd.DataFrame(
        results
    ).T

    comparison_df.to_csv(

        os.path.join(

            RESULT_DIR,

            "xgboost_metrics.csv"
        )
    )

    print("\nResults")

    print(
        comparison_df
    )

# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()