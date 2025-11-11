import argparse
import os
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, f1_score

from src.data import load_yelp

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro")
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--subset", type=int, default=10000)
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)

    train = load_yelp(subset=args.subset, split="train")
    test = load_yelp(subset=min(5000, args.subset), split="test")

    tok = AutoTokenizer.from_pretrained(args.model)

    def tok_fn(x):
        return tok(x["text"], truncation=True, padding="max_length", max_length=256)

    def to_ds(lst):
        return Dataset.from_list(
            [{"text": i["text"], "label": i["label"] - 1} for i in lst]
        )

    ds_train = to_ds(train).map(tok_fn, batched=True).rename_column("label", "labels")
    ds_test = to_ds(test).map(tok_fn, batched=True).rename_column("label", "labels")

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=5)

    train_args = TrainingArguments(
    output_dir="outputs/hf_model",
    overwrite_output_dir=True,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    logging_steps=50,
    learning_rate=5e-5,
    report_to=[]
)


    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ds_train,
        eval_dataset=ds_test,
        tokenizer=tok,
        compute_metrics=compute_metrics
    )

    trainer.train()
    metrics = trainer.evaluate()

    with open("outputs/finetune_metrics.json", "w") as f:
        import json
        json.dump(metrics, f, indent=2)

    model.save_pretrained("outputs/hf_model")
    tok.save_pretrained("outputs/hf_model")

    print(metrics)

if __name__ == "__main__":
    main()
