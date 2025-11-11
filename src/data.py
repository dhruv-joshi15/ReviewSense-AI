from datasets import load_dataset
import random

def load_yelp(subset=None, split="test"):
    ds = load_dataset("yelp_review_full", split=split)
    data = [{"text": r["text"], "label": int(r["label"]) + 1} for r in ds]

    if subset:
        random.seed(42)
        data = random.sample(data, min(subset, len(data)))

    return data

def load_amazon_multi_en(subset=None, split="test"):
    ds = load_dataset("amazon_polarity", split=split)

    def map_fn(r):
        # mapping binary sentiment to 5-star scale for consistency:
        # positive → 5, negative → 1
        label = 5 if r["label"] == 1 else 1
        return {"text": r["content"], "label": label}

    data = [map_fn(r) for r in ds]

    if subset:
        import random
        random.seed(42)
        data = random.sample(data, min(subset, len(data)))

    return data


def load_imdb_binary_as_5(subset=None, split="test"):
    ds = load_dataset("imdb", split=split)

    def map_label(x):
        return 5 if x["label"] == 1 else 1

    data = [{"text": r["text"], "label": map_label(r)} for r in ds]

    if subset:
        random.seed(42)
        data = random.sample(data, min(subset, len(data)))

    return data
