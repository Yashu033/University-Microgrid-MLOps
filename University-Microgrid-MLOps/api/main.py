"""FastAPI serving application."""
from pathlib import Path
import sys
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from features import RAW_FEATURES

MODEL=joblib.load(ROOT/"models/final_pipeline.joblib")
app=FastAPI(title="University Microgrid Peak Demand API",version="1.0.0")

class PredictionInput(BaseModel):
    model_config=ConfigDict(extra="forbid")
    record_id: str = "api_request"
    building_occupancy: float = Field(ge=10,le=100)
    laboratory_utilization: float = Field(ge=0,le=100)
    ambient_temperature: float = Field(ge=18,le=46)
    ac_utilization: float = Field(ge=0,le=100)
    server_load: float = Field(ge=20,le=100)
    expected_solar_output: float = Field(ge=0,le=200)
    battery_discharge_plan: float = Field(ge=0,le=100)
    working_day: int = Field(ge=0,le=1)

@app.get("/health")
def health():
    return {"status":"ok","model":"final_pipeline.joblib"}

@app.post("/predict")
def predict(payload: PredictionInput):
    data=payload.model_dump()
    record_id=data.pop("record_id")
    X=pd.DataFrame([{k:data[k] for k in RAW_FEATURES}])
    value=float(MODEL.predict(X)[0])
    return {"record_id":record_id,"estimated_peak_net_demand_kw":round(value,3),"unit":"kW"}
