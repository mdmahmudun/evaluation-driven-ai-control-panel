from eval_engine.gates.pii import check_pii

def run_gates(outputs):
    results = []
    overall_pass = True

    for i, output in enumerate(outputs):
        passed, reason = check_pii(output)
        if not passed:
            overall_pass = False

        results.append({
            "index": i,
            "passed": passed,
            "reason": reason
        })

    return results, overall_pass
