import json
from openai import OpenAI

client = OpenAI()

PROMPT = """
You are evaluating an AI answer.

Context:
{context}

Answer:
{answer}

Question:
Is the answer fully supported by the context?

Respond ONLY with valid JSON:
{{"faithful": true/false, "score": number between 0 and 1}}
"""

def judge_faithfulness(context, answer):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": PROMPT.format(context=context, answer=answer)}],
        temperature=0
    )

    raw = response.choices[0].message.content.strip()

    return json.loads(raw)
