# PT-BTN Q1 Rewrite (Status)

This repository was partially rewritten into a PT-BTN (Physio-Transformer Battery Network) pipeline.

### Implemented
- `model_architecture.py`: PT-BTN Transformer+LSTM fusion + MC Dropout uncertainty (`predict_with_uncertainty`).
- `data_loader.py`: MATLAB `.mat` loading + feature engineering + per-battery normalization + windowing.
- `evaluate.py`: LOBO-compatible evaluation with uncertainty calibration metrics.
- `dashboard.py`: Streamlit dashboard rendering SOC/SOH with uncertainty.
- `shap_explainability.py`: SHAP GradientExplainer for SOC/SOH heads.
- `battery_train.py`: LOBO training loop + self-supervised masked reconstruction scaffold.

### Next required work (not completed)
- Add an extra physics-informed dynamics head (capacity fade rate or dSOH/dt) to the PT-BTN model.
- Update training/evaluation/dashboard/SHAP pipelines to handle the extra head.
- Replace surrogate physics losses with differentiable electrochemical-inspired constraints based on available signals.

