# ============================================================
# label_generation.py
# Physics-Informed Battery Digital Twin
# Real SOC / SOH / RUL Label Generation
# ============================================================

import numpy as np
import pandas as pd

# ============================================================
# Label Generator
# ============================================================

class BatteryLabelGenerator:

    def __init__(
        self,
        nominal_capacity_ah=2.0
    ):

        self.nominal_capacity_ah = (
            nominal_capacity_ah
        )

    # ========================================================
    # SOC USING COULOMB COUNTING
    # ========================================================

    def generate_soc_labels(
        self,
        df
    ):

        print(
            "[INFO] Generating SOC labels..."
        )

        df = df.copy()

        soc_values = []

        grouped = df.groupby(
            ["battery", "cycle"],
            sort=False
        )

        for (_, _), group in grouped:

            current = np.abs(
                group["current"].values
            )

            time_sec = (
                group["time"].values
            )

            soc = np.zeros(
                len(group)
            )

            soc[0] = 100.0

            for i in range(
                1,
                len(group)
            ):

                delta_t = (
                    time_sec[i]
                    - time_sec[i - 1]
                )

                delta_soc = (
                    current[i]
                    * delta_t
                    / (
                        self.nominal_capacity_ah
                        * 3600
                    )
                    * 100
                )

                soc[i] = (
                    soc[i - 1]
                    - delta_soc
                )

            soc = np.clip(
                soc,
                0,
                100
            )

            soc_values.extend(
                soc.tolist()
            )

        df["SOC"] = soc_values

        return df

    # ========================================================
    # SOH FROM CAPACITY DEGRADATION
    # ========================================================

    def generate_soh_labels(
        self,
        df
    ):

        print(
            "[INFO] Generating SOH labels..."
        )

        df = df.copy()

        soh_values = np.zeros(
            len(df)
        )

        start_idx = 0

        for battery in sorted(
            df["battery"].unique()
        ):

            battery_df = df[
                df["battery"] == battery
            ]

            initial_capacity = (
                battery_df["capacity"]
                .max()
            )

            for cycle in sorted(
                battery_df["cycle"]
                .unique()
            ):

                mask = (
                    (df["battery"] == battery)
                    &
                    (df["cycle"] == cycle)
                )

                cycle_capacity = (
                    df.loc[
                        mask,
                        "capacity"
                    ].iloc[0]
                )

                soh = (
                    cycle_capacity
                    / initial_capacity
                ) * 100

                soh_values[
                    mask
                ] = soh

        df["SOH"] = soh_values

        return df

    # ========================================================
    # RUL LABELS
    # END OF RECORDED LIFE
    # ========================================================

    def generate_rul_labels(
        self,
        df
    ):

        print(
            "[INFO] Generating RUL labels..."
        )

        df = df.copy()

        rul_values = np.zeros(
            len(df)
        )

        for battery in sorted(
            df["battery"].unique()
        ):

            battery_df = df[
                df["battery"] == battery
            ]

            last_cycle = (
                battery_df["cycle"]
                .max()
            )

            for cycle in sorted(
                battery_df["cycle"]
                .unique()
            ):

                rul = (
                    last_cycle
                    - cycle
                )

                mask = (
                    (df["battery"] == battery)
                    &
                    (df["cycle"] == cycle)
                )

                rul_values[
                    mask
                ] = rul

        df["RUL"] = rul_values

        return df

    # ========================================================
    # CAPACITY FADE
    # ========================================================

    def generate_capacity_fade(
        self,
        df
    ):

        print(
            "[INFO] Generating Capacity Fade..."
        )

        df = df.copy()

        fade_values = np.zeros(
            len(df)
        )

        for battery in sorted(
            df["battery"].unique()
        ):

            battery_df = df[
                df["battery"] == battery
            ]

            initial_capacity = (
                battery_df["capacity"]
                .max()
            )

            for cycle in sorted(
                battery_df["cycle"]
                .unique()
            ):

                mask = (
                    (df["battery"] == battery)
                    &
                    (df["cycle"] == cycle)
                )

                capacity = (
                    df.loc[
                        mask,
                        "capacity"
                    ].iloc[0]
                )

                fade = (
                    initial_capacity
                    - capacity
                )

                fade_values[
                    mask
                ] = fade

        df["capacity_fade"] = (
            fade_values
        )

        return df

    # ========================================================
    # HEALTH INDEX
    # ========================================================

    def generate_health_index(
        self,
        df
    ):

        print(
            "[INFO] Generating Health Index..."
        )

        df = df.copy()

        soh_norm = (
            df["SOH"] / 100
        )

        fade_norm = (
            df["capacity_fade"]
            /
            (
                df["capacity_fade"]
                .max()
                + 1e-6
            )
        )

        df["health_index"] = (
            0.8 * soh_norm
            +
            0.2 * (
                1
                - fade_norm
            )
        )

        return df

    # ========================================================
    # TARGET SUMMARY
    # ========================================================

    def print_target_summary(
        self,
        df
    ):

        print(
            "\n========== TARGET SUMMARY =========="
        )

        for col in [
            "SOC",
            "SOH",
            "RUL",
            "capacity_fade",
            "health_index"
        ]:

            print(
                f"\n{col}"
            )

            print(
                f"Min: {df[col].min():.4f}"
            )

            print(
                f"Max: {df[col].max():.4f}"
            )

            print(
                f"Mean: {df[col].mean():.4f}"
            )

    # ========================================================
    # FULL LABEL PIPELINE
    # ========================================================

    def generate_all_labels(
        self,
        df
    ):

        df = self.generate_soc_labels(
            df
        )

        df = self.generate_soh_labels(
            df
        )

        df = self.generate_rul_labels(
            df
        )

        df = self.generate_capacity_fade(
            df
        )

        df = self.generate_health_index(
            df
        )

        self.print_target_summary(
            df
        )

        return df


# ============================================================
# MULTI-TASK TARGETS
# ============================================================

TARGET_COLUMNS = [

    "SOC",

    "SOH",

    "RUL",

    "capacity_fade",

    "health_index"
]

# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    from config import (
        DATASET_PATHS
    )

    from data_loader import (
        load_multiple_batteries
    )

    from feature_engineering import (
        BatteryFeatureEngineer
    )

    timestep_df, cycle_df = (
        load_multiple_batteries(
            DATASET_PATHS
        )
    )

    engineer = (
        BatteryFeatureEngineer()
    )

    features_df = (
        engineer.transform(
            timestep_df
        )
    )

    generator = (
        BatteryLabelGenerator()
    )

    final_df = (
        generator.generate_all_labels(
            features_df
        )
    )

    print(
        final_df[
            [
                "battery",
                "cycle",
                "SOC",
                "SOH",
                "RUL",
                "capacity_fade",
                "health_index"
            ]
        ].head()
    )