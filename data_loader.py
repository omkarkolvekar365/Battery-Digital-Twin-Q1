# ============================================================
# data_loader.py
# Physics-Informed Battery Digital Twin
# NASA Battery Dataset Loader
# Compatible with:
# B0005, B0006, B0007, B0018
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import scipy.io

warnings.filterwarnings("ignore")


# ============================================================
# NASA Battery Loader
# ============================================================

class NASABatteryLoader:
    """
    NASA Battery Dataset Loader

    Extracts:
        - Discharge cycles
        - Voltage
        - Current
        - Temperature
        - Capacity
        - Time

    Produces:
        - timestep dataframe
        - cycle dataframe
    """

    def __init__(self, mat_file_path: str):

        if not os.path.exists(mat_file_path):
            raise FileNotFoundError(
                f"Battery file not found:\n{mat_file_path}"
            )

        self.file_path = mat_file_path
        self.battery_name = os.path.basename(mat_file_path).split(".")[0]

        self.raw_data = None

        self.timestep_df = None
        self.cycle_df = None

    # ========================================================
    # Load MAT File
    # ========================================================

    def load_mat(self):

        print(f"[INFO] Loading {self.battery_name}")

        self.raw_data = scipy.io.loadmat(
            self.file_path,
            squeeze_me=True,
            struct_as_record=False
        )

        return self.raw_data

    # ========================================================
    # Find Root Battery Object
    # ========================================================

    def get_battery_object(self):

        if self.raw_data is None:
            self.load_mat()

        battery_key = None

        for key in self.raw_data.keys():

            if key.startswith("__"):
                continue

            battery_key = key
            break

        if battery_key is None:
            raise ValueError(
                f"No battery object found in {self.file_path}"
            )

        return self.raw_data[battery_key]

    # ========================================================
    # Extract Discharge Cycles
    # ========================================================

    def extract_discharge_cycles(self):

        battery = self.get_battery_object()

        cycles = battery.cycle

        timestep_records = []
        cycle_records = []

        discharge_counter = 0

        for idx, cycle in enumerate(cycles):

            try:

                cycle_type = str(cycle.type)

                if cycle_type.lower() != "discharge":
                    continue

                discharge_counter += 1

                data = cycle.data

                voltage = np.asarray(
                    data.Voltage_measured,
                    dtype=np.float64
                )

                current = np.asarray(
                    data.Current_measured,
                    dtype=np.float64
                )

                temperature = np.asarray(
                    data.Temperature_measured,
                    dtype=np.float64
                )

                time_array = np.asarray(
                    data.Time,
                    dtype=np.float64
                )

                capacity = float(data.Capacity)

                min_len = min(
                    len(voltage),
                    len(current),
                    len(temperature),
                    len(time_array)
                )

                voltage = voltage[:min_len]
                current = current[:min_len]
                temperature = temperature[:min_len]
                time_array = time_array[:min_len]

                cycle_records.append(
                    {
                        "battery": self.battery_name,
                        "cycle": discharge_counter,
                        "capacity": capacity,
                        "max_voltage": np.max(voltage),
                        "min_voltage": np.min(voltage),
                        "mean_voltage": np.mean(voltage),
                        "mean_current": np.mean(current),
                        "mean_temperature": np.mean(temperature),
                        "duration_sec": np.max(time_array)
                    }
                )

                for t in range(min_len):

                    timestep_records.append(
                        {
                            "battery": self.battery_name,
                            "cycle": discharge_counter,
                            "time": float(time_array[t]),
                            "voltage": float(voltage[t]),
                            "current": float(current[t]),
                            "temperature": float(temperature[t]),
                            "capacity": capacity
                        }
                    )

            except Exception as e:

                print(
                    f"[WARNING] Failed cycle {idx}: {e}"
                )

        self.timestep_df = pd.DataFrame(
            timestep_records
        )

        self.cycle_df = pd.DataFrame(
            cycle_records
        )

        print(
            f"[INFO] {self.battery_name}: "
            f"{len(self.cycle_df)} discharge cycles"
        )

        return self.timestep_df, self.cycle_df

    # ========================================================
    # Get DataFrames
    # ========================================================

    def get_dataframes(self):

        if self.timestep_df is None:
            self.extract_discharge_cycles()

        return self.timestep_df.copy(), self.cycle_df.copy()


# ============================================================
# Single Battery Loader
# ============================================================

def load_single_battery(mat_file_path):

    loader = NASABatteryLoader(mat_file_path)

    timestep_df, cycle_df = loader.get_dataframes()

    return timestep_df, cycle_df


# ============================================================
# Load Multiple Batteries
# ============================================================

def load_multiple_batteries(dataset_paths):

    all_timesteps = []
    all_cycles = []

    for battery_name, file_path in dataset_paths.items():

        print(
            f"\n{'='*60}\n"
            f"Loading {battery_name}\n"
            f"{'='*60}"
        )

        timestep_df, cycle_df = load_single_battery(
            file_path
        )

        all_timesteps.append(timestep_df)
        all_cycles.append(cycle_df)

    timestep_df = pd.concat(
        all_timesteps,
        ignore_index=True
    )

    cycle_df = pd.concat(
        all_cycles,
        ignore_index=True
    )

    return timestep_df, cycle_df


# ============================================================
# LOBO Split Generator
# ============================================================

def generate_lobo_splits(cycle_df):

    batteries = sorted(
        cycle_df["battery"].unique().tolist()
    )

    folds = []

    for test_battery in batteries:

        train_batteries = [
            b for b in batteries
            if b != test_battery
        ]

        folds.append(
            {
                "train": train_batteries,
                "test": test_battery
            }
        )

    return folds


# ============================================================
# Fixed Deployment Split
# ============================================================

def deployment_split():

    return {
        "train": [
            "B0005",
            "B0006",
            "B0007"
        ],
        "test": "B0018"
    }


# ============================================================
# Summary Statistics
# ============================================================

def dataset_summary(
    timestep_df,
    cycle_df
):

    summary = []

    batteries = sorted(
        cycle_df["battery"].unique()
    )

    for battery in batteries:

        cdf = cycle_df[
            cycle_df["battery"] == battery
        ]

        summary.append(
            {
                "battery": battery,
                "cycles": len(cdf),
                "initial_capacity":
                    cdf["capacity"].iloc[0],
                "final_capacity":
                    cdf["capacity"].iloc[-1],
                "mean_capacity":
                    cdf["capacity"].mean()
            }
        )

    return pd.DataFrame(summary)


# ============================================================
# Main Test
# ============================================================

if __name__ == "__main__":

    from config import DATASET_PATHS

    timestep_df, cycle_df = load_multiple_batteries(
        DATASET_PATHS
    )

    print("\n")
    print(timestep_df.head())

    print("\n")
    print(cycle_df.head())

    print("\nDATASET SUMMARY\n")

    print(
        dataset_summary(
            timestep_df,
            cycle_df
        )
    )

    print("\nLOBO SPLITS\n")

    folds = generate_lobo_splits(cycle_df)

    for idx, fold in enumerate(folds):

        print(
            f"Fold {idx+1}"
        )

        print(
            "Train:",
            fold["train"]
        )

        print(
            "Test:",
            fold["test"]
        )

        print()