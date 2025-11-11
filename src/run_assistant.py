import argparse
import json
import os
import pandas as pd
from tqdm import tqdm

from src.llm_client import LLMClient
from src.eval_json import try_parse_json
from src.data import load_yelp

ASSISTANT_SYSTEM = """You are extracting the main point, assigning a rating, and generating a short business reply. You are returning strictly valid JSON with keys stars, key_point, reply."""

ASSISTANT_USER = """Review:
{review}
JSON only."""

JUDGE_SYSTEM = """You are evaluating the correctness of the assistant output. You are returning strictly valid JSON with keys faithfulness, actionability, and notes."""

JUDGE_USER = """Review:
{review}

Assistant JSON:
{assistant_json}

Return JSON only."""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--subset", type=int, default=100)
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)

    client = LLMClient(provider=args.provider, model=args.model)
    data = load_yelp(subset=args.subset, split="test")

    rows = []

    for item in tqdm(data):
        text = item["text"]

        a_resp = client.chat(ASSISTANT_SYSTEM, ASSISTANT_USER.format(review=text))
        ok_a, js_a = try_parse_json(a_resp)
        if not ok_a:
            continue

        j_resp = client.chat(JUDGE_SYSTEM, JUDGE_USER.format(review=text, assistant_json=json.dumps(js_a)))
        ok_j, js_j = try_parse_json(j_resp)
        if not ok_j:
            continue

        rows.append({
            "stars": js_a.get("stars"),
            "key_point": js_a.get("key_point"),
            "reply": js_a.get("reply"),
            "faithfulness": js_j.get("faithfulness"),
            "actionability": js_j.get("actionability")
        })

    df = pd.DataFrame(rows)
    df.to_csv("outputs/assistant_runs.csv", index=False)

    if len(df) > 0:
        summary = {
            "faithfulness_mean": float(df["faithfulness"].mean()),
            "actionability_mean": float(df["actionability"].mean())
        }
        with open("outputs/assistant_metrics.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
