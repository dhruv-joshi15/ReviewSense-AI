import argparse
import random
import json
import os
from src.data import load_yelp
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
import torch

def add_typos(s, rate=0.03):
    import string
    chars = list(s)
    for i in range(len(chars)):
        if chars[i].isalpha() and random.random() < rate:
            chars[i] = random.choice(string.ascii_letters)
    return "".join(chars)

def add_emojis(s):
    return s + " 🙂😕🔥"

def negate_flips(s):
    s = s.replace("good", "not good").replace("great", "not great").replace("bad", "not bad")
    return s

def eval_texts(model, tok, texts, labels):
    enc = tok(texts, truncation=True, padding=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits.cpu().numpy()
    preds = np.argmax(logits, axis=-1)
    return accuracy_score(labels, preds)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="outputs/hf_model")
    parser.add_argument("--subset", type=int, default=200)
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)

    data = load_yelp(subset=args.subset, split="test")
    texts = [d["text"] for d in data]
    labels = [d["label"] - 1 for d in data]

    tok = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path)

    base_acc = eval_texts(model, tok, texts, labels)
    typos_acc = eval_texts(model, tok, [add_typos(t) for t in texts], labels)
    emoji_acc = eval_texts(model, tok, [add_emojis(t) for t in texts], labels)
    neg_acc = eval_texts(model, tok, [negate_flips(t) for t in texts], labels)

    out = {
        "base_acc": float(base_acc),
        "typos_acc": float(typos_acc),
        "emoji_acc": float(emoji_acc),
        "negation_acc": float(neg_acc)
    }

    with open("outputs/robustness.json", "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
