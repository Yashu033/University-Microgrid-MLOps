"""Deterministic synthetic microgrid data generator for Set 04."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

COLUMNS = [
    "record_id", "building_occupancy", "laboratory_utilization",
    "ambient_temperature", "ac_utilization", "server_load",
    "expected_solar_output", "battery_discharge_plan", "working_day",
    "peak_net_demand_kw"
]

def generate(n: int, seed: int, version: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Independent normalized draws. Binary working_day is Bernoulli(0.5).
    x = rng.uniform(0, 1, size=(n, 8))
    if version.upper() == "V2":
        x[:, 0] = rng.uniform(0.25, 1.0, n)  # occupancy
        x[:, 2] = rng.uniform(0.25, 1.0, n)  # temperature
        x[:, 3] = rng.uniform(0.25, 1.0, n)  # AC
        x[:, 5] = rng.uniform(0.0, 0.75, n)  # solar
    # Summer examination operating periods: a subset of records has
    # elevated occupancy/AC and weaker solar, without exceeding physical bounds.
    # Applied after the version-specific base sampling.
    exam = rng.random(n) < 0.20
    x[exam, 0] = np.maximum(x[exam, 0], rng.uniform(0.70, 1.0, exam.sum()))
    x[exam, 3] = np.maximum(x[exam, 3], rng.uniform(0.70, 1.0, exam.sum()))
    x[exam, 5] = np.minimum(x[exam, 5], rng.uniform(0.0, 0.30, exam.sum()))
    x[:, 7] = rng.binomial(1, 0.5, n)

    # Map to physical ranges, round integer-valued percentage/kW fields,
    # then recompute normalized inputs from the stored physical values.
    ranges = [(10,100), (0,100), (18,46), (0,100), (20,100), (0,200), (0,100)]
    physical = np.empty((n, 7), dtype=float)
    for j, (lo, hi) in enumerate(ranges):
        physical[:, j] = np.rint(lo + x[:, j] * (hi-lo))
    physical[:, 2] = np.rint(physical[:, 2])  # temperature to whole degree
    norm = np.column_stack([
        (physical[:,j]-lo)/(hi-lo) for j,(lo,hi) in enumerate(ranges)
    ])
    a,b,c,d,e,f,g = norm.T
    h = x[:,7]
    mean = (80 + 105*a + 95*b + 45*c + 110*d + 75*e
            - 100*f - 55*g + 35*h + 90*c*d + 35*a*b)
    noise = rng.normal(0, 18, n)
    target = np.maximum(10, mean + noise)
    df = pd.DataFrame(physical, columns=[
        "building_occupancy","laboratory_utilization","ambient_temperature",
        "ac_utilization","server_load","expected_solar_output",
        "battery_discharge_plan"
    ])
    df["working_day"] = h.astype(int)
    df.insert(0, "record_id", [f"{version.lower()}_{i:04d}" for i in range(n)])
    df["peak_net_demand_kw"] = target.round(3)
    return df[COLUMNS]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="data/raw")
    args = p.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    generate(800, 42, "V1").to_csv(out/"microgrid_v1.csv", index=False)
    generate(400, 43, "V2").to_csv(out/"microgrid_v2.csv", index=False)
    print(f"Generated V1 (800) and V2 (400) in {out}")

if __name__ == "__main__":
    main()
