# ============================================================
# dataset_builder.py
# Physics-Informed Battery Digital Twin
# Sequence Builder + LOBO Dataset Pipeline
# ============================================================

import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler

# ============================================================
# DEFAULT FEATURES
# ============================================================

MODEL_FEATURES = [

    "voltage",
    "current",
    "temperature",

    "power",

    "dv_dt",
    "di_dt",
    "dtemp_dt",

    "rolling_voltage_mean",
    "rolling_current_mean",

    "rolling_voltage_std",
    "rolling_current_std",

    "internal_resistance",

    "capacity_throughput",
    "energy_throughput",

    "voltage_min_cycle",
    "voltage_max_cycle",
    "voltage_range_cycle",

    "current_mean_cycle",
    "current_std_cycle",

    "temp_mean_cycle",
    "temp_max_cycle",

    "health_index",

    "cycle_ratio"
]

TARGETS = [
    "SOC",
    "SOH",
    "RUL",
    "capacity_fade",
    "health_index"
]

# ============================================================
# Dataset Builder
# ============================================================

class BatteryDatasetBuilder:

    def __init__(
        self,
        window_size=20
    ):

        self.window_size = window_size

        self.feature_scaler = MinMaxScaler()

        self.target_scalers = {}

    # ========================================================
    # Normalize Features
    # ========================================================

    def fit_feature_scaler(
        self,
        train_df
    ):

        self.feature_scaler.fit(
            train_df[MODEL_FEATURES]
        )

    def transform_features(
        self,
        df
    ):

        scaled = self.feature_scaler.transform(
            df[MODEL_FEATURES]
        )

        return pd.DataFrame(
            scaled,
            columns=MODEL_FEATURES,
            index=df.index
        )

    # ========================================================
    # Normalize Targets
    # ========================================================

    def fit_target_scalers(
        self,
        train_df
    ):

        for target in TARGETS:

            scaler = MinMaxScaler()

            scaler.fit(
                train_df[[target]]
            )

            self.target_scalers[target] = scaler

    def transform_target(
        self,
        values,
        target_name
    ):

        scaler = self.target_scalers[
            target_name
        ]

        return scaler.transform(
            values.reshape(-1, 1)
        )

    # ========================================================
    # Create Sequences
    # ========================================================

    def create_sequences(
        self,
        df
    ):

        X = []

        y_soc = []
        y_soh = []
        y_rul = []
        y_capacity = []
        y_health = []

        feature_matrix = (
            df[MODEL_FEATURES]
            .values
        )

        soc_values = (
            df["SOC"].values
        )

        soh_values = (
            df["SOH"].values
        )

        rul_values = (
            df["RUL"].values
        )

        capacity_values = (
            df["capacity_fade"].values
        )

        health_values = (
            df["health_index"].values
        )

        for i in range(
            len(df)
            - self.window_size
        ):

            X.append(
                feature_matrix[
                    i:i+self.window_size
                ]
            )

            idx = (
                i
                +
                self.window_size
                -
                1
            )

            y_soc.append(
                soc_values[idx]
            )

            y_soh.append(
                soh_values[idx]
            )

            y_rul.append(
                rul_values[idx]
            )

            y_capacity.append(
                capacity_values[idx]
            )

            y_health.append(
                health_values[idx]
            )

        return (

            np.array(X),

            np.array(y_soc),

            np.array(y_soh),

            np.array(y_rul),

            np.array(y_capacity),

            np.array(y_health)
        )

    # ========================================================
    # Battery Split
    # ========================================================

    @staticmethod
    def split_by_batteries(
        df,
        train_batteries,
        test_battery
    ):

        train_df = df[
            df["battery"]
            .isin(train_batteries)
        ].copy()

        test_df = df[
            df["battery"]
            ==
            test_battery
        ].copy()

        return train_df, test_df

    # ========================================================
    # Build Deep Learning Dataset
    # ========================================================

    def build_dataset(
        self,
        train_df,
        test_df
    ):

        print(
            "[INFO] Scaling data..."
        )

        self.fit_feature_scaler(
            train_df
        )

        self.fit_target_scalers(
            train_df
        )

        train_scaled = train_df.copy()

        train_scaled[
            MODEL_FEATURES
        ] = self.transform_features(
            train_df
        )

        test_scaled = test_df.copy()

        test_scaled[
            MODEL_FEATURES
        ] = self.transform_features(
            test_df
        )

        print(
            "[INFO] Creating sequences..."
        )

        (
            X_train,
            y_soc_train,
            y_soh_train,
            y_rul_train,
            y_capacity_train,
            y_health_train
        ) = self.create_sequences(
            train_scaled
        )

        (
            X_test,
            y_soc_test,
            y_soh_test,
            y_rul_test,
            y_capacity_test,
            y_health_test
        ) = self.create_sequences(
            test_scaled
        )

        dataset = {

            "X_train": X_train,
            "X_test": X_test,

            "y_train": {

                "soc_output":
                    y_soc_train,

                "soh_output":
                    y_soh_train,

                "rul_output":
                    y_rul_train,

                "capacity_output":
                    y_capacity_train,

                "health_output":
                    y_health_train
            },

            "y_test": {

                "soc_output":
                    y_soc_test,

                "soh_output":
                    y_soh_test,

                "rul_output":
                    y_rul_test,

                "capacity_output":
                    y_capacity_test,

                "health_output":
                    y_health_test
            }
        }

        return dataset

# ============================================================
# LOBO Generator
# ============================================================

def generate_lobo_folds(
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
# Deployment Split
# ============================================================

def deployment_fold():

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
# Debug Test
# ============================================================

if __name__ == "__main__":

    from config import DATASET_PATHS

    from data_loader import (
        load_multiple_batteries
    )

    from feature_engineering import (
        BatteryFeatureEngineer
    )

    from label_generation import (
        BatteryLabelGenerator
    )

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

    fold = deployment_fold()

    builder = (
        BatteryDatasetBuilder(
            window_size=20
        )
    )

    train_df, test_df = (
        builder.split_by_batteries(
            final_df,
            fold["train"],
            fold["test"]
        )
    )

    dataset = (
        builder.build_dataset(
            train_df,
            test_df
        )
    )

    print(
        "\nX_train:",
        dataset["X_train"].shape
    )

    print(
        "X_test:",
        dataset["X_test"].shape
    )