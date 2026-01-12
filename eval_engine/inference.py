def run_inference(df, task_type: str):
    if task_type == "llm":
        return ["email test@example.com" for _ in range(len(df))]
    elif task_type == "ml":
        return [0 for _ in range(len(df))]
    else:
        raise ValueError("Unknown task type")
