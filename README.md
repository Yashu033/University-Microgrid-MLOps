# University Microgrid Peak Demand — End-to-End MLOps

Regression task: estimate the next-hour maximum net electrical demand in kW.

## Quick start (Python 3.10/3.11 recommended)
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
pytest -q
uvicorn api.main:app --reload
```

API examples (PowerShell or terminal; no Swagger UI required):
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\\"record_id\\":\\"demo1\\",\\"building_occupancy\\":75,\\"laboratory_utilization\\":60,\\"ambient_temperature\\":34,\\"ac_utilization\\":80,\\"server_load\\":70,\\"expected_solar_output\\":40,\\"battery_discharge_plan\\":25,\\"working_day\\":1}"
```
Send a second valid JSON request changing occupancy/solar/AC values. Invalid test: set `ac_utilization` to 101 or `battery_discharge_plan` to -1; FastAPI returns HTTP 422.

Batch inference:
```bash
python src/predict.py --input data/raw/microgrid_v1.csv --output data/processed/predictions.csv
```

## Data and reproducibility
- V1: 800 rows, NumPy seed 42.
- V2: 400 rows, NumPy seed 43; changed-condition draws for a, c, d and f.
- Train/validation/locked-test: 60/20/20 per version, split seed 21.
- `record_id` is excluded from model inputs.
- Summer-examination regime: 20% of records have occupancy and AC pushed upward and solar pushed downward, bounded by the physical ranges. The exact choice is documented in `src/generate_data.py`.
- Target noise is independently sampled from N(0,18²).
- `feature_store.csv` includes reusable engineered features and split/version labels. Training and inference call the same pure feature function in `src/features.py`.

## Features
- occupancy_ac_interaction: occupancy × AC / 100.
- cooling_load_proxy: temperature × AC / 100.
- onsite_supply: expected solar + planned battery discharge.
No target, noise, record identifier, or full simulation equation is used as a feature.

## Modeling and selection
Ridge baseline, Random Forest, Extra Trees, and HistGradientBoosting are compared. Extra Trees receives a small parameter grid search. Selection is based on pooled validation RMSE only. The locked test sets are evaluated only after model selection. Metrics are saved in `data/processed/validation_model_comparison.csv` and `locked_test_metrics.csv`.

## MLflow and Prefect
`python src/train.py` logs the selected run and attempts model registration as `UniversityMicrogridDemand` when MLflow is installed and a tracking server is available. For a local UI, run `mlflow ui` in another terminal. `python prefect_flow.py` runs generation and training tasks through Prefect.

## CI/CD
GitHub Actions installs requirements, generates the datasets, trains the model, and runs valid and invalid API tests. Push this repository to GitHub to execute the workflow.

## Important reproducibility note
The final pipeline is serialized as `models/final_pipeline.joblib`. Regenerate data and rerun training before publishing if you change code or dependencies. Do not retrain after freezing the submitted artifact. Record the final Git commit SHA in your report.
