# ============================================================
# xai_explainability.py
# Explainable AI Module
# SHAP + Integrated Gradients
# ============================================================

import os
import numpy as np
import pandas as pd
import shap

import matplotlib.pyplot as plt

import tensorflow as tf

from tensorflow.keras.models import load_model

from tf_keras_vis.saliency import Saliency

from feature_engineering import MODEL_FEATURES

# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = "xai_results"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# ============================================================
# LOAD MODEL
# ============================================================

def load_trained_model(
    model_path
):

    model = load_model(
        model_path,
        compile=False
    )

    return model

# ============================================================
# SHAP
# ============================================================

def run_shap_analysis(

    model,

    X_background,

    X_explain,

    output_name="SOC"
):

    print(
        f"\nRunning SHAP for {output_name}"
    )

    # ====================================
    # Use SOC output head
    # ====================================

    prediction_model = tf.keras.Model(

        inputs=model.input,

        outputs=model.outputs[0]
    )

    explainer = shap.GradientExplainer(

        prediction_model,

        X_background
    )

    shap_values = explainer.shap_values(
        X_explain
    )

    shap_values = np.array(
        shap_values
    )

    # ====================================
    # Flatten
    # ====================================

    X_flat = X_explain.reshape(
        X_explain.shape[0],
        -1
    )

    feature_names = []

    for t in range(
        X_explain.shape[1]
    ):

        for f in MODEL_FEATURES:

            feature_names.append(
                f"{f}_t{t}"
            )

    # ====================================
    # Summary Plot
    # ====================================

    plt.figure()

    shap.summary_plot(

        shap_values.reshape(
            X_flat.shape
        ),

        X_flat,

        show=False
    )

    plt.savefig(

        os.path.join(

            OUTPUT_DIR,

            f"{output_name}_shap_summary.png"
        ),

        bbox_inches="tight"
    )

    plt.close()

    # ====================================
    # Bar Plot
    # ====================================

    plt.figure()

    shap.summary_plot(

        shap_values.reshape(
            X_flat.shape
        ),

        X_flat,

        plot_type="bar",

        show=False
    )

    plt.savefig(

        os.path.join(

            OUTPUT_DIR,

            f"{output_name}_shap_bar.png"
        ),

        bbox_inches="tight"
    )

    plt.close()

    return shap_values

# ============================================================
# INTEGRATED GRADIENTS
# ============================================================

def integrated_gradients_score(

    output_index=0
):

    def score_function(
        outputs
    ):

        return outputs[
            output_index
        ]

    return score_function

# ============================================================
# RUN IG
# ============================================================

def run_integrated_gradients(

    model,

    sample,

    output_index=0,

    output_name="SOC"
):

    print(
        f"\nIntegrated Gradients: {output_name}"
    )

    saliency = Saliency(
        model,
        clone=False
    )

    saliency_map = saliency(

        integrated_gradients_score(
            output_index
        ),

        sample,

        smooth_samples=20,

        smooth_noise=0.10
    )

    plt.figure(
        figsize=(10,5)
    )

    plt.imshow(

        saliency_map[0],

        aspect="auto"
    )

    plt.colorbar()

    plt.title(
        f"Integrated Gradients - {output_name}"
    )

    plt.tight_layout()

    plt.savefig(

        os.path.join(

            OUTPUT_DIR,

            f"{output_name}_integrated_gradients.png"
        )
    )

    plt.close()

# ============================================================
# MAIN
# ============================================================

def explain_model(

    model,

    X_test
):

    background = X_test[:100]

    explain_samples = X_test[:50]

    # ========================================================
    # SHAP
    # ========================================================

    run_shap_analysis(

        model,

        background,

        explain_samples,

        "SOC"
    )

    # ========================================================
    # IG SOC
    # ========================================================

    run_integrated_gradients(

        model,

        X_test[:1],

        output_index=0,

        output_name="SOC"
    )

    # ========================================================
    # IG SOH
    # ========================================================

    run_integrated_gradients(

        model,

        X_test[:1],

        output_index=1,

        output_name="SOH"
    )

    # ========================================================
    # IG RUL
    # ========================================================

    run_integrated_gradients(

        model,

        X_test[:1],

        output_index=2,

        output_name="RUL"
    )

    print(
        "\nExplainability completed."
    )

# ============================================================
# DEBUG
# ============================================================

if __name__ == "__main__":

    print(
        "Run after model training."
    )