import argparse
import json
import os
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

from src.llm_client import LLMClient
from src.prompts import (
    ZERO_SHOT_SYSTEM,
    ZERO_SHOT_USER,
    FEW_SHOT_SYSTEM,
    few_shot_user,
    DIRECT_PROMPT,
    COT_PROMPT,
)
from src.eval_json import try_parse_json, validate_schema
from src.data import load_yelp

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--subset", type=int, default=200)
    parser.add_argument("--compare_cot", action="store_true")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)

    client = LLMClient(provider=args.provider, model=args.model)
    data = load_yelp(subset=args.subset, split="test")

    rows = []

    for item in tqdm(data):
        text = item["text"]
        gold = item["label"]

        zs_resp = client.chat(ZERO_SHOT_SYSTEM, ZERO_SHOT_USER.format(review=text))
        ok_zs, js_zs = try_parse_json(zs_resp)
        zs_valid = ok_zs and validate_schema(js_zs)
        zs_pred = js_zs["stars"] if zs_valid else None

        fs_resp = client.chat(FEW_SHOT_SYSTEM, few_shot_user(text))
        ok_fs, js_fs = try_parse_json(fs_resp)
        fs_valid = ok_fs and validate_schema(js_fs)
        fs_pred = js_fs["stars"] if fs_valid else None

        row = {
            "gold": gold,
            "zs_valid": zs_valid,
            "fs_valid": fs_valid,
            "zs_pred": zs_pred,
            "fs_pred": fs_pred,
        }

        if args.compare_cot:
            direct_resp = client.chat("You are returning ratings.", DIRECT_PROMPT.format(review=text))
            try:
                direct_pred = int("".join([c for c in direct_resp if c.isdigit()])[:1])
                if direct_pred < 1 or direct_pred > 5:
                    direct_pred = None
            except:
                direct_pred = None

            cot_resp = client.chat("You are returning ratings.", COT_PROMPT.format(review=text))
            ok_cot, js_cot = try_parse_json(cot_resp)
            cot_valid = ok_cot and isinstance(js_cot.get("stars"), int)
            cot_pred = js_cot["stars"] if cot_valid else None

            row.update({
                "direct_pred": direct_pred,
                "cot_valid": cot_valid,
                "cot_pred": cot_pred
            })

        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv("outputs/prompt_runs.csv", index=False)

    out = {}

    for col in ["zs_pred", "fs_pred", "direct_pred", "cot_pred"]:
        if col in df.columns:
            mask = df[col].notna()
            if mask.sum() > 0:
                acc = accuracy_score(df.loc[mask, "gold"], df.loc[mask, col])
                f1 = f1_score(df.loc[mask, "gold"], df.loc[mask, col], average="macro")
                out[col] = {"accuracy": acc, "macro_f1": f1, "coverage": float(mask.mean())}

    out["json_compliance"] = {
        "zero_shot_valid_rate": float(df["zs_valid"].mean()),
        "few_shot_valid_rate": float(df["fs_valid"].mean()),
        "cot_valid_rate": float(df["cot_valid"].mean()) if "cot_valid" in df.columns else None,
    }

    with open("outputs/prompt_metrics.json", "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
