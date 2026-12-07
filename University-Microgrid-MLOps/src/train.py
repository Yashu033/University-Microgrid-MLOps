"""Train, compare, tune and evaluate regression pipelines."""
from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from features import engineer_features, engineer_array, RAW_FEATURES

ROOT = Path(__file__).resolve().parents[1]
TARGET = "peak_net_demand_kw"
SEED = 21

def load_and_split():
    splits = {}
    for version, filename in [("V1","microgrid_v1.csv"),("V2","microgrid_v2.csv")]:
        df = pd.read_csv(ROOT/"data/raw"/filename)
        train, temp = train_test_split(df, test_size=0.4, random_state=SEED)
        val, test = train_test_split(temp, test_size=0.5, random_state=SEED)
        splits[version] = (train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True))
    return splits

def make_pipeline(model, feature_set):
    from sklearn.preprocessing import FunctionTransformer
    transform = engineer_array if feature_set == "engineered" else None
    return Pipeline([
        ("features", FunctionTransformer(transform, validate=False)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])

def metrics(y, pred):
    return {"rmse": float(np.sqrt(mean_squared_error(y,pred))),
            "mae": float(mean_absolute_error(y,pred)),
            "r2": float(r2_score(y,pred))}

def main():
    out = ROOT/"data/processed"; out.mkdir(exist_ok=True)
    splits = load_and_split()
    # Save reusable, engineered feature-store records, preserving split labels.
    feature_rows=[]
    for ver,(tr,va,te) in splits.items():
        for split,df in zip(("train","validation","test"),(tr,va,te)):
            feat=engineer_features(df, "engineered")
            feat.insert(0,"record_id",df.record_id)
            feat["data_version"]=ver; feat["split"]=split
            feat[TARGET]=df[TARGET].values
            feature_rows.append(feat)
    pd.concat(feature_rows,ignore_index=True).to_csv(out/"feature_store.csv",index=False)

    train_df=pd.concat([splits[v][0] for v in splits],ignore_index=True)
    val_df=pd.concat([splits[v][1] for v in splits],ignore_index=True)
    Xtr=train_df[RAW_FEATURES]; ytr=train_df[TARGET]
    Xv=val_df[RAW_FEATURES]; yv=val_df[TARGET]

    candidates = [
        ("Ridge_raw", "raw", Ridge(alpha=1.0)),
        ("Ridge_engineered", "engineered", Ridge(alpha=1.0)),
        ("RandomForest", "engineered", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=1.0, random_state=21, n_jobs=-1)),
        ("ExtraTrees", "engineered", ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features=1.0, random_state=21, n_jobs=-1)),
        ("HistGradientBoosting", "engineered", HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, l2_regularization=1.0, random_state=21))
    ]
    results=[]; fitted={}
    for name,fs,model in candidates:
        pipe=make_pipeline(model,fs)
        pipe.fit(Xtr,ytr)
        pred=pipe.predict(Xv)
        m=metrics(yv,pred); results.append({"model":name,"feature_set":fs,**m})
        fitted[name]=pipe

    # Small, explicit validation-only hyperparameter search for ExtraTrees.
    tuned=[]
    for params in ParameterGrid({"n_estimators":[250,450],"min_samples_leaf":[1,2,4],"max_features":[0.8,1.0]}):
        model=ExtraTreesRegressor(random_state=21,n_jobs=-1,**params)
        pipe=make_pipeline(model,"engineered"); pipe.fit(Xtr,ytr)
        m=metrics(yv,pipe.predict(Xv))
        tuned.append((m["rmse"],params,pipe,m))
    best_tuned=min(tuned,key=lambda z:z[0])
    results.append({"model":"ExtraTrees_tuned","feature_set":"engineered",**best_tuned[3]})
    fitted["ExtraTrees_tuned"]=best_tuned[2]

    comparison=pd.DataFrame(results).sort_values("rmse")
    comparison.to_csv(out/"validation_model_comparison.csv",index=False)
    best_name=str(comparison.iloc[0]["model"])
    best=fitted[best_name]
    # Persist fitted final pipeline and baseline; split test is evaluated only now.
    joblib.dump(best,ROOT/"models/final_pipeline.joblib")
    baseline=fitted["Ridge_raw"]
    joblib.dump(baseline,ROOT/"models/ridge_baseline.joblib")

    test_rows=[]
    for ver,(_,_,te) in splits.items():
        for name,pipe in [("selected",best),("Ridge_raw",baseline)]:
            m=metrics(te[TARGET],pipe.predict(te[RAW_FEATURES]))
            test_rows.append({"data_version":ver,"model":name,**m})
    pooled=pd.concat([splits[v][2] for v in splits],ignore_index=True)
    for name,pipe in [("selected",best),("Ridge_raw",baseline)]:
        test_rows.append({"data_version":"POOLED","model":name,**metrics(pooled[TARGET],pipe.predict(pooled[RAW_FEATURES]))})
    pd.DataFrame(test_rows).to_csv(out/"locked_test_metrics.csv",index=False)

    metadata={"selected_model":best_name,"selection_metric":"validation RMSE (pooled V1+V2)",
              "selected_parameters":best_tuned[1] if best_name=="ExtraTrees_tuned" else {},
              "validation_results":results,"data_versions":["V1","V2"],"split_seed":SEED}
    (ROOT/"models/model_metadata.json").write_text(json.dumps(metadata,indent=2))
    # MLflow tracking is optional at runtime; experiments are always persisted as CSV/JSON.
    try:
        import mlflow
        mlflow.set_experiment("university-microgrid-demand")
        with mlflow.start_run(run_name=best_name):
            mlflow.log_params({"selected_model":best_name,"data_versions":"V1,V2","split_seed":SEED})
            for k,v in metrics(yv,best.predict(Xv)).items(): mlflow.log_metric("validation_"+k,v)
            mlflow.log_artifact(str(out/"validation_model_comparison.csv"))
            mlflow.sklearn.log_model(best, "model", registered_model_name="UniversityMicrogridDemand")
    except Exception as exc:
        warnings.warn(f"MLflow tracking skipped; install/start MLflow to enable registry: {exc}")
    print(comparison.to_string(index=False))
    print("\\nLocked test metrics:\\n",pd.DataFrame(test_rows).to_string(index=False))
    print("\\nSelected:",best_name)

if __name__=="__main__":
    main()
