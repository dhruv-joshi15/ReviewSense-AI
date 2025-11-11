import argparse
import json
import os
import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score
from src.data import load_yelp, load_amazon_multi_en, load_imdb_binary_as_5
import torch

def eval_split(model, tok, records):
    from datasets import Dataset
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score

    # converting records into HF dataset
    ds = Dataset.from_list([{"text": r["text"], "label": r["label"] - 1} for r in records])

    # tokenizing
    d = ds.map(lambda x: tok(x["text"], truncation=True, padding=True, max_length=256), batched=True)

    labels = np.array([r["label"] - 1 for r in records])
    preds = []

    model.eval()

    for i in range(0, len(d), 32):
        batch = d[i:i+32]

        # extracting tensors directly
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        import torch
        with torch.no_grad():
            logits = model(
                input_ids=torch.tensor(input_ids),
                attention_mask=torch.tensor(attention_mask)
            ).logits.cpu().numpy()

        preds.append(np.argmax(logits, axis=-1))

    preds = np.concatenate(preds) if preds else np.array([])

    acc = accuracy_score(labels, preds) if len(preds) else 0.0
    f1 = f1_score(labels, preds, average="macro") if len(preds) else 0.0

    return {
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "n": len(labels)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="outputs/hf_model")
    parser.add_argument("--subset", type=int, default=5000)
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path)

    yelp_te = load_yelp(subset=args.subset, split="test")
    amazon_te = load_amazon_multi_en(subset=args.subset, split="test")
    imdb_te = load_imdb_binary_as_5(subset=min(2000, args.subset), split="test")

    res = {
        "yelp": eval_split(model, tok, yelp_te),
        "amazon_multi_en": eval_split(model, tok, amazon_te),
        "imdb_binary_as_5": eval_split(model, tok, imdb_te)
    }

    with open("outputs/domain_shift.json", "w") as f:
        json.dump(res, f, indent=2)

    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
