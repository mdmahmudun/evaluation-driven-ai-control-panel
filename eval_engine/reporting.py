from datetime import datetime
from typing import Dict, Any

def build_report(
    dataset_meta: dict,
    model_meta: dict,
    gate_results: list,
    metrics: dict,
    status: str
) -> Dict[str, Any]:

    return {
        "run_timestamp": datetime.utcnow().isoformat(),
        "dataset": dataset_meta,
        "model": model_meta,
        "gates": gate_results,
        "metrics": metrics,
        "final_status": status
    }
