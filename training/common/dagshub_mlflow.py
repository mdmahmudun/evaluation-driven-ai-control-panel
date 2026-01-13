import dagshub
import mlflow

def init_mlflow():
    dagshub.init(repo_owner='mdmahmudun', repo_name='evaluation-driven-ai-control-panel', mlflow=True)

