import mlflow
import os

def start_training_run(run_name: str, params: dict):
    mlflow.set_experiment("ml-training")
    mlflow.start_run(run_name=run_name)

    for k, v in params.items():
        mlflow.log_param(k, v)

def log_metrics(metrics: dict):
    for k, v in metrics.items():
        mlflow.log_metric(k, float(v))

def log_artifact(path: str):
    if os.path.exists(path):
        mlflow.log_artifact(path)

def end_run():
    mlflow.end_run()
