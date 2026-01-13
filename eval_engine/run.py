from eval_engine.datasets import load_dataset
from eval_engine.inference import run_inference
from eval_engine.gates.base import run_gates
from eval_engine.reporting import build_report
from eval_engine.mlflow_logger import start_run, log_metrics, log_artifact, end_run
import json
import yaml
from pathlib import Path
from eval_engine.evaluators.llm.runner import run_llm_judges


with open("configs/thresholds_llm.yaml") as f:
    thresholds = yaml.safe_load(f)


def main():
    dataset_path = "datasets/ci/llm_v1/data.csv"
    task_type = "llm"

    dataset = load_dataset(dataset_path)
    assert len(dataset["data"]) <= 20, "CI dataset too large for LLM eval"

    outputs = run_inference(dataset["data"], task_type)
    judge_results = run_llm_judges(dataset["data"], outputs)
    faithfulness_scores = [r["score"] for r in judge_results]
    faithfulness_avg = sum(faithfulness_scores) / len(faithfulness_scores)
    gate_results, gates_passed = run_gates(outputs)

    metrics = {
        "num_samples": dataset["meta"]["rows"]
    }
    metrics["faithfulness_avg"] = faithfulness_avg

    status = "PASS" if gates_passed else "FAIL"
    if faithfulness_avg < thresholds["faithfulness_avg"]:
        status = "FAIL"


    failed_cases = [
    {"index": i, "score": r["score"]}
    for i, r in enumerate(judge_results)
    if r["score"] < 0.9][:5]

    


    report = build_report(
        dataset_meta=dataset["meta"],
        model_meta={"name": "gpt4-o", "version": "v0"},
        gate_results=gate_results,
        metrics=metrics,
        status=status
    )
    report["llm_failures"] = failed_cases

    Path("artifacts").mkdir(exist_ok=True)
    report_path = "artifacts/eval_report.json"

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    start_run("eval-engine-smoke-test")
    log_metrics(metrics)
    log_artifact(report_path)
    end_run()

    
    


if __name__ == "__main__":
    main()
