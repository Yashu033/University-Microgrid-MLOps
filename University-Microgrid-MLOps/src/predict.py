"""Batch inference CLI: python src/predict.py --input input.csv --output predictions.csv"""
import argparse
from pathlib import Path
import pandas as pd
import joblib
from features import RAW_FEATURES

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True); p.add_argument("--output",required=True)
    args=p.parse_args()
    df=pd.read_csv(args.input)
    missing=[c for c in RAW_FEATURES if c not in df.columns]
    if missing: raise ValueError(f"Missing required input columns: {missing}")
    model=joblib.load(ROOT/"models/final_pipeline.joblib")
    out=pd.DataFrame({"record_id":df["record_id"] if "record_id" in df else [f"row_{i}" for i in range(len(df))],
                      "prediction":model.predict(df[RAW_FEATURES])})
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.output,index=False)
    print(out.to_string(index=False))
if __name__=="__main__": main()
