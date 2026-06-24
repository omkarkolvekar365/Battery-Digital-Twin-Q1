# ============================================================
# evaluate_model.py
# Physics-Informed Battery Digital Twin
# Evaluation Pipeline
# ============================================================

import os
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

from physics_losses import (
    SOCLoss,
    SOHLoss,
    RULLoss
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

    mape = np.mean(
        np.abs(
            (y_true - y_pred)
            /
            (y_true + 1e-6)
        )
    ) * 100

    return {

        "MAE": float(mae),

        "RMSE": float(rmse),

        "R2": float(r2),

        "MAPE": float(mape)
    }

# ============================================================
# PLOT
# ============================================================

def plot_predictions(
    y_true,
    y_pred,
    title,
    save_path
):

    plt.figure(figsize=(10,5))

    plt.plot(
        y_true,
        label="Actual"
    )

    plt.plot(
        y_pred,
        label="Predicted"
    )

    plt.title(title)

    plt.xlabel("Samples")

    plt.ylabel(title)

    plt.legend()

    plt.tight_layout()

    plt.savefig(save_path)

    plt.close()

# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    results,
    filepath
):

    with open(
        filepath,
        "w"
    ) as f:

        json.dump(
            results,
            f,
            indent=4
        )

# ============================================================
# MAIN EVALUATION
# ============================================================

def evaluate_model(

    model,

    X_test,

    y_test_dict,

    output_dir="results"

):

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    predictions = model.predict(
        X_test,
        verbose=1
    )

    results = {}

    target_mapping = {

        "SOC": (
            y_test_dict["soc_output"],
            predictions[0]
        ),

        "SOH": (
            y_test_dict["soh_output"],
            predictions[1]
        ),

        "RUL": (
            y_test_dict["rul_output"],
            predictions[2]
        ),

        "CapacityFade": (
            y_test_dict["capacity_output"],
            predictions[3]
        ),

        "HealthIndex": (
            y_test_dict["health_output"],
            predictions[4]
        )
    }

    for target_name, (
        y_true,
        y_pred
    ) in target_mapping.items():

        y_pred = y_pred.flatten()

        metrics = compute_metrics(
            y_true,
            y_pred
        )

        results[target_name] = metrics

        print(
            f"\n{target_name}"
        )

        print(metrics)

        plot_predictions(

            y_true,

            y_pred,

            target_name,

            os.path.join(

                output_dir,

                f"{target_name}.png"
            )
        )

    save_results(

        results,

        os.path.join(

            output_dir,

            "metrics.json"
        )
    )

    metrics_df = pd.DataFrame(
        results
    ).T

    metrics_df.to_csv(

        os.path.join(

            output_dir,

            "metrics.csv"
        )
    )

    print(
        "\nEvaluation Complete."
    )

    return results

# ============================================================
# LOAD MODEL
# ============================================================

def load_trained_model(
    model_path
):

    custom_objects = {

        "SOCLoss": SOCLoss,

        "SOHLoss": SOHLoss,

        "RULLoss": RULLoss
    }

    model = load_model(

        model_path,

        custom_objects=
        custom_objects
    )

    return model

# ============================================================
# DEBUG
# ============================================================

if __name__ == "__main__":

    print(
        "Use from train_model.py after training."
    )