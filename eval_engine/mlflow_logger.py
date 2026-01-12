import mlflow
import dagshub


dagshub.init(repo_owner='mdmahmudun', repo_name='evaluation-driven-ai-control-panel', mlflow=True)

def start_run(run_name: str):
    mlflow.start_run(run_name=run_name)

def log_metrics(metrics: dict):
    for k, v in metrics.items():
        mlflow.log_metric(k, float(v))

def log_params(params: dict):
    for k, v in params.items():
        mlflow.log_param(k, v)

def log_artifact(path: str):
    mlflow.log_artifact(path)

def end_run():
    mlflow.end_run()



# start_run("mlflow-smoke-test")
# log_params({"phase": "foundation"})
# log_metrics({"accuracy": 0.99})
# end_run()