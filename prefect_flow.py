"""Prefect orchestration. Run: python prefect_flow.py"""
from prefect import flow, task
import subprocess, sys

@task
def generate():
    subprocess.run([sys.executable,"src/generate_data.py"],check=True)
@task
def train_and_evaluate():
    subprocess.run([sys.executable,"src/train.py"],check=True)

@flow(name="microgrid-mlops-pipeline")
def microgrid_pipeline():
    generate()
    train_and_evaluate()

if __name__=="__main__":
    microgrid_pipeline()
