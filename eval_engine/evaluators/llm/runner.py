from eval_engine.evaluators.llm.judge_faithfulness import judge_faithfulness

def run_llm_judges(df, outputs):
    results = []

    for i, row in df.iterrows():
        judgment = judge_faithfulness(row["context"], outputs[i])
        results.append(judgment)

    return results
