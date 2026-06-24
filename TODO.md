# TODO — PT-BTN + Dynamics Head (Q1)

## Phase 1 — Consistency fix (already done)
- [x] data_loader.py: make `create_sequences` backward compatible (battery_ids optional) and robust target shapes.
- [x] model_architecture.py: add `capacity_fade_rate_output` head in PT-BTN.
- [x] model_architecture.py: update `predict_with_uncertainty` to return uncertainty for capacity fade rate.

## Phase 2 — Propagate extra dynamics head end-to-end (pending)
- [ ] data_loader.py: extend dataset arrays to output `y_capacity_fade_rate` aligned with windows.
- [ ] battery_train.py: add training targets + loss term for `capacity_fade_rate_output`.
- [ ] evaluate.py: include new output metrics and plotting/UQ for capacity fade rate.
- [ ] dashboard.py: add KPI + uncertainty band for dynamics head.
- [ ] shap_explainability.py: add SHAP analysis for `capacity_fade_rate_output`.

## Phase 3 — Test
- [ ] Run a smoke test: load dataset arrays, build model, ensure output tuple sizes match training loop.
- [ ] Run import checks for all modules.

