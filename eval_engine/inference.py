from openai import OpenAI
from eval_engine.evaluators.llm.prompts import GENERATION_PROMPT
from dotenv import load_dotenv
load_dotenv()
client = OpenAI()

def run_llm_inference(df):
    outputs = []

    for _, row in df.iterrows():
        prompt = GENERATION_PROMPT.format(
            context=row["context"],
            question=row["question"]
        )

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )

        outputs.append(response.choices[0].message.content.strip())

    return outputs


def run_inference(df, task_type: str):
    if task_type == "llm":
        return run_llm_inference(df)
    else:
        raise NotImplementedError("ML inference not implemented yet")
