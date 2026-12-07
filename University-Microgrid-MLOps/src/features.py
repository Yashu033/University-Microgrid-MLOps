"""Shared feature transformations for training and inference."""
import pandas as pd

RAW_FEATURES = [
    "building_occupancy", "laboratory_utilization", "ambient_temperature",
    "ac_utilization", "server_load", "expected_solar_output",
    "battery_discharge_plan", "working_day"
]
ENGINEERED_FEATURES = RAW_FEATURES + [
    "occupancy_ac_interaction", "cooling_load_proxy", "onsite_supply"
]

def engineer_features(frame: pd.DataFrame, feature_set: str = "engineered") -> pd.DataFrame:
    """Pure transformation: no target, noise, or simulation equation is used."""
    X = frame[RAW_FEATURES].copy()
    if feature_set == "raw":
        return X
    X["occupancy_ac_interaction"] = (
        X["building_occupancy"] * X["ac_utilization"] / 100.0
    )
    X["cooling_load_proxy"] = (
        X["ambient_temperature"] * X["ac_utilization"] / 100.0
    )
    X["onsite_supply"] = (
        X["expected_solar_output"] + X["battery_discharge_plan"]
    )
    return X


def engineer_array(values):
    """Pickle-safe adapter used inside sklearn pipelines."""
    return engineer_features(pd.DataFrame(values, columns=RAW_FEATURES), "engineered").to_numpy()
