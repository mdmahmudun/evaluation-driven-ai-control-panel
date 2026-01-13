import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from training.common.dagshub_mlflow import init_mlflow
from training.common.data import load_csv_dataset
from training.common.features import build_preprocessor
from training.common.plots import save_confusion_matrix, save_roc_curve
from training.common.metrics import save_metrics_json
from training.common.mlflow_utils import (
    start_training_run,
    log_metrics,
    log_artifact,
    end_run
)

MODEL_NAME = "classification_logreg_v1"

def main():
    # 🔴 REQUIRED: connect to DagsHub MLflow
    init_mlflow()

    X, y = load_csv_dataset(
        "datasets/golden/ml_classification_v1/data.csv",
        target_col="label"
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline(steps=[
        ("preprocess", build_preprocessor(X)),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    start_training_run(
        run_name=MODEL_NAME,
        params={
            "model": "logistic_regression",
            "dataset": "ml_classification_v1",
            "split": "80_20"
        }
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    y_probs = model.predict_proba(X_val)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_val, y_pred),
        "precision": precision_score(y_val, y_pred),
        "recall": recall_score(y_val, y_pred),
        "f1": f1_score(y_val, y_pred),
        "roc_auc": roc_auc_score(y_val, y_probs),
    }

    # ----- Save metrics JSON (LOCAL) -----
    metrics_path = f"artifacts/models/{MODEL_NAME}_metrics.json"
    save_metrics_json(metrics, metrics_path)

    # ----- Save model (LOCAL) -----
    model_path = f"artifacts/models/{MODEL_NAME}.pkl"
    Path("artifacts/models").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    # ----- Save plots (LOCAL) -----
    Path("artifacts/plots").mkdir(parents=True, exist_ok=True)
    cm_path = f"artifacts/plots/{MODEL_NAME}_confusion_matrix.png"
    roc_path = f"artifacts/plots/{MODEL_NAME}_roc_curve.png"

    save_confusion_matrix(y_val, y_pred, cm_path)
    save_roc_curve(y_val, y_probs, roc_path)

    # ----- Log to MLflow (DagsHub) -----
    log_metrics(metrics)
    log_artifact(metrics_path)
    log_artifact(model_path)
    log_artifact(cm_path)
    log_artifact(roc_path)

    end_run()

    print("✅ Classification training completed and logged to DagsHub")

if __name__ == "__main__":
    main()
