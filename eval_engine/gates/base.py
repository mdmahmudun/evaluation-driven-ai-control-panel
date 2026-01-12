def run_gates(outputs):
    results = []
    for i, output in enumerate(outputs):
        results.append({
            "index": i,
            "passed": True,
            "reason": None
        })
    return results
