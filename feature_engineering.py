# ============================================================
# feature_engineering.py
# Physics-Informed Battery Digital Twin
# Feature Engineering Pipeline
# ============================================================

import numpy as np
import pandas as pd

# ============================================================
# Feature Engineer
# ============================================================

class BatteryFeatureEngineer:

    def __init__(self, rolling_window=10):

        self.rolling_window = rolling_window

    # ========================================================
    # Derivatives
    # ========================================================

    @staticmethod
    def compute_derivatives(df):

        df = df.copy()

        df["dv_dt"] = (
            df.groupby(["battery", "cycle"])["voltage"]
            .diff()
            .fillna(0)
        )

        df["di_dt"] = (
            df.groupby(["battery", "cycle"])["current"]
            .diff()
            .fillna(0)
        )

        df["dtemp_dt"] = (
            df.groupby(["battery", "cycle"])["temperature"]
            .diff()
            .fillna(0)
        )

        return df

    # ========================================================
    # Power Features
    # ========================================================

    @staticmethod
    def compute_power(df):

        df = df.copy()

        df["power"] = (
            df["voltage"] *
            np.abs(df["current"])
        )

        return df

    # ========================================================
    # Rolling Statistics
    # ========================================================

    def compute_rolling_statistics(self, df):

        df = df.copy()

        group_cols = ["battery", "cycle"]

        df["rolling_voltage_mean"] = (
            df.groupby(group_cols)["voltage"]
            .transform(
                lambda x: x.rolling(
                    self.rolling_window,
                    min_periods=1
                ).mean()
            )
        )

        df["rolling_current_mean"] = (
            df.groupby(group_cols)["current"]
            .transform(
                lambda x: x.rolling(
                    self.rolling_window,
                    min_periods=1
                ).mean()
            )
        )

        df["rolling_voltage_std"] = (
            df.groupby(group_cols)["voltage"]
            .transform(
                lambda x: x.rolling(
                    self.rolling_window,
                    min_periods=1
                ).std()
            )
        ).fillna(0)

        df["rolling_current_std"] = (
            df.groupby(group_cols)["current"]
            .transform(
                lambda x: x.rolling(
                    self.rolling_window,
                    min_periods=1
                ).std()
            )
        ).fillna(0)

        return df

    # ========================================================
    # Internal Resistance Approximation
    # ========================================================

    @staticmethod
    def compute_internal_resistance(df):

        df = df.copy()

        current_safe = np.where(
            np.abs(df["current"]) < 1e-6,
            1e-6,
            np.abs(df["current"])
        )

        df["internal_resistance"] = (
            df["voltage"] / current_safe
        )

        return df

    # ========================================================
    # Capacity Throughput
    # ========================================================

    @staticmethod
    def compute_capacity_throughput(df):

        df = df.copy()

        throughput = []

        for (_, _), group in df.groupby(
            ["battery", "cycle"]
        ):

            current = np.abs(
                group["current"].values
            )

            time_sec = (
                group["time"].values
            )

            delta_t = np.diff(
                time_sec,
                prepend=time_sec[0]
            )

            ah = np.cumsum(
                current *
                delta_t /
                3600.0
            )

            throughput.extend(ah)

        df["capacity_throughput"] = throughput

        return df

    # ========================================================
    # Energy Throughput
    # ========================================================

    @staticmethod
    def compute_energy_throughput(df):

        df = df.copy()

        energy_values = []

        for (_, _), group in df.groupby(
            ["battery", "cycle"]
        ):

            power = (
                group["voltage"].values *
                np.abs(group["current"].values)
            )

            time_sec = (
                group["time"].values
            )

            delta_t = np.diff(
                time_sec,
                prepend=time_sec[0]
            )

            energy = np.cumsum(
                power *
                delta_t /
                3600.0
            )

            energy_values.extend(
                energy
            )

        df["energy_throughput"] = (
            energy_values
        )

        return df

    # ========================================================
    # Voltage Statistics
    # ========================================================

    @staticmethod
    def compute_voltage_features(df):

        df = df.copy()

        group_cols = [
            "battery",
            "cycle"
        ]

        df["voltage_min_cycle"] = (
            df.groupby(group_cols)["voltage"]
            .transform("min")
        )

        df["voltage_max_cycle"] = (
            df.groupby(group_cols)["voltage"]
            .transform("max")
        )

        df["voltage_range_cycle"] = (
            df["voltage_max_cycle"] -
            df["voltage_min_cycle"]
        )

        return df

    # ========================================================
    # Current Statistics
    # ========================================================

    @staticmethod
    def compute_current_features(df):

        df = df.copy()

        group_cols = [
            "battery",
            "cycle"
        ]

        df["current_mean_cycle"] = (
            df.groupby(group_cols)["current"]
            .transform("mean")
        )

        df["current_std_cycle"] = (
            df.groupby(group_cols)["current"]
            .transform("std")
        ).fillna(0)

        return df

    # ========================================================
    # Temperature Statistics
    # ========================================================

    @staticmethod
    def compute_temperature_features(df):

        df = df.copy()

        group_cols = [
            "battery",
            "cycle"
        ]

        df["temp_mean_cycle"] = (
            df.groupby(group_cols)["temperature"]
            .transform("mean")
        )

        df["temp_max_cycle"] = (
            df.groupby(group_cols)["temperature"]
            .transform("max")
        )

        return df

    # ========================================================
    # Health Index
    # ========================================================

    @staticmethod
    def compute_health_index(df):

        df = df.copy()

        capacity_norm = (
            df["capacity"] /
            df.groupby("battery")["capacity"]
            .transform("max")
        )

        resistance_norm = (
            df["internal_resistance"] /
            df["internal_resistance"].max()
        )

        df["health_index"] = (
            0.7 * capacity_norm +
            0.3 * (1 - resistance_norm)
        )

        return df

    # ========================================================
    # Cycle Number Feature
    # ========================================================

    @staticmethod
    def add_cycle_features(df):

        df = df.copy()

        max_cycle = (
            df.groupby("battery")["cycle"]
            .transform("max")
        )

        df["cycle_ratio"] = (
            df["cycle"] /
            max_cycle
        )

        return df

    # ========================================================
    # Full Pipeline
    # ========================================================

    def transform(self, timestep_df):

        print(
            "[INFO] Engineering features..."
        )

        df = timestep_df.copy()

        df = self.compute_derivatives(df)

        df = self.compute_power(df)

        df = self.compute_rolling_statistics(df)

        df = self.compute_internal_resistance(df)

        df = self.compute_capacity_throughput(df)

        df = self.compute_energy_throughput(df)

        df = self.compute_voltage_features(df)

        df = self.compute_current_features(df)

        df = self.compute_temperature_features(df)

        df = self.compute_health_index(df)

        df = self.add_cycle_features(df)

        df.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        df.fillna(
            method="ffill",
            inplace=True
        )

        df.fillna(
            method="bfill",
            inplace=True
        )

        df.fillna(
            0,
            inplace=True
        )

        print(
            f"[INFO] Feature shape: {df.shape}"
        )

        return df


# ============================================================
# Feature Columns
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


# ============================================================
# Test
# ============================================================

if __name__ == "__main__":

    from config import DATASET_PATHS
    from data_loader import load_multiple_batteries

    timestep_df, cycle_df = (
        load_multiple_batteries(
            DATASET_PATHS
        )
    )

    engineer = BatteryFeatureEngineer()

    features_df = engineer.transform(
        timestep_df
    )

    print(features_df.head())

    print("\nColumns:\n")

    for col in MODEL_FEATURES:
        print(col)