# University Microgrid Peak Demand — MLOps Report

## Objective
Predict the maximum net electrical demand (kW) for the next hour from eight operational inputs.

## Architecture
Synthetic generator → versioned raw CSVs → deterministic 60/20/20 split → shared feature transformation → training/validation model comparison → frozen sklearn pipeline → FastAPI and batch CLI. Prefect orchestrates generation/training; GitHub Actions validates build and API behavior; MLflow records the selected validation run and model registration.

## Data
V1 contains 800 normal-operation records (seed 42). V2 contains 400 changed-condition records (seed 43), with occupancy, temperature and AC normalized draws from U(0.25,1), and solar from U(0,0.75). Remaining draws retain their specified distributions. Target noise is independently sampled from N(0,18²). A documented 20% summer-examination regime increases occupancy/AC and reduces solar. Each version is split with seed 21.

## Feature engineering
Three derived features: occupancy × AC, temperature × AC, and onsite supply (solar + battery plan). The same `engineer_features` function is used in training and inference. Identifier and target are excluded.

## Experiments and metrics
See `data/processed/validation_model_comparison.csv` for validation RMSE/MAE/R² and `data/processed/locked_test_metrics.csv` for V1, V2 and pooled locked-test results. Model selection uses validation RMSE only. Ridge (raw inputs) is the baseline. Extra Trees is tuned over estimator count, leaf size and feature fraction. Values in the CSVs are the run's actual measured results.

## Deployment and tests
FastAPI exposes `/health` and `/predict`; input schema rejects utilization above 100 and negative planned battery discharge (also enforces all stated physical input ranges). `tests/test_api.py` tests health, a valid prediction, and both invalid cases. Use curl or the Python TestClient; Swagger UI is not required. `src/predict.py` supports `--input` and `--output` CSV paths.

## Limitations and integrity
The data are synthetic, so reported performance measures agreement with the specified simulator rather than real campus operations. The examination-regime assumption is explicit and configurable in the generator. For independent evaluation, keep the model frozen and use the same input feature schema.
