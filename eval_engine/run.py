from eval_engine.datasets import load_dataset
from eval_engine.inference import run_inference
from eval_engine.gates.base import run_gates
from eval_engine.reporting import build_report
from eval_engine.mlflow_logger import start_run, log_metrics, log_artifact, end_run
import json
from pathlib import Path

def main():
    dataset_path = "datasets/ci/llm_v1/data.csv"
    task_type = "llm"

    dataset = load_dataset(dataset_path)
    assert len(dataset["data"]) <= 20, "CI dataset too large for LLM eval"

    outputs = run_inference(dataset["data"], task_type)
    gate_results, gates_passed = run_gates(outputs)

    metrics = {
        "num_samples": dataset["meta"]["rows"]
    }

    status = "PASS" if gates_passed else "FAIL"
    


    report = build_report(
        dataset_meta=dataset["meta"],
        model_meta={"name": "stub-model", "version": "v0"},
        gate_results=gate_results,
        metrics=metrics,
        status=status
    )

    Path("artifacts").mkdir(exist_ok=True)
    report_path = "artifacts/eval_report.json"

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    start_run("eval-engine-smoke-test")
    log_metrics(metrics)
    log_artifact(report_path)
    end_run()

    print("Evaluation completed successfully")
    if status == "FAIL":
        print("Evaluation failed due to gate violations")
        exit(1)
    


if __name__ == "__main__":
    main()
