from fastapi.testclient import TestClient
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from api.main import app
client=TestClient(app)

VALID={"record_id":"test_1","building_occupancy":75,"laboratory_utilization":60,
       "ambient_temperature":34,"ac_utilization":80,"server_load":70,
       "expected_solar_output":40,"battery_discharge_plan":25,"working_day":1}

def test_health():
    assert client.get("/health").status_code == 200

def test_valid_prediction():
    r=client.post("/predict",json=VALID)
    assert r.status_code == 200
    assert r.json()["unit"] == "kW"
    assert isinstance(r.json()["estimated_peak_net_demand_kw"],float)

def test_reject_utilization_above_100():
    bad={**VALID,"ac_utilization":101}
    assert client.post("/predict",json=bad).status_code == 422

def test_reject_negative_battery():
    bad={**VALID,"battery_discharge_plan":-1}
    assert client.post("/predict",json=bad).status_code == 422
