"""Fine-tune a multilingual / Sinhala transformer for 3-class sentiment.
Meant for a GPU (Colab / Kaggle). Run from the project root, e.g.:

    python -m src.train_transformer --model FacebookAI/xlm-roberta-base --name xlmr --seed 42
"""
import argparse
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments,
                          set_seed)

from src.data import load_config, load_split
from src.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[1]


def tokenizer_stats(tok, texts, max_length):
    """How well does this tokenizer cover Sinhala? More pieces per word and
    more unknown ([UNK]) tokens = the model 'sees' Sinhala less clearly."""
    enc = tok(list(texts), add_special_tokens=False)["input_ids"]
    n_tokens = sum(len(e) for e in enc)
    n_words = sum(len(t.split()) for t in texts)
    n_unk = sum(i == tok.unk_token_id for e in enc for i in e) if tok.unk_token_id is not None else 0
    return {
        "tokens_per_word": n_tokens / n_words,
        "unk_rate": n_unk / n_tokens,
        "pct_truncated": float(np.mean([len(e) > max_length - 2 for e in enc])) * 100,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    p.add_argument("--name", default="xlmr", help="short name used in result files")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--limit", type=int, default=None, help="use only N rows (quick test)")
    args = p.parse_args()

    cfg = load_config()
    labels = cfg["label_names"]
    set_seed(args.seed)

    # ---------- 1. The SAME data split as the classical models ----------
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    if args.limit:
        train, val, test = train.head(args.limit), val.head(args.limit), test.head(args.limit)

    # ---------- 2. Tokenizer: text -> subword pieces -> numbers ----------
    tok = AutoTokenizer.from_pretrained(args.model)
    stats = tokenizer_stats(tok, test["text_clean"], args.max_length)
    print("Tokenizer stats:", stats)

    def to_dataset(df):
        ds = Dataset.from_pandas(df[["text_clean", "label"]].reset_index(drop=True))
        return ds.map(lambda b: tok(b["text_clean"], truncation=True, max_length=args.max_length),
                      batched=True, remove_columns=["text_clean"])

    train_ds, val_ds, test_ds = to_dataset(train), to_dataset(val), to_dataset(test)

    # ---------- 3. Pre-trained model + a new 3-class "head" ----------
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)})

    def compute_metrics(eval_pred):
        logits, y = eval_pred
        pred = np.argmax(logits, axis=-1)
        return {"macro_f1": f1_score(y, pred, average="macro"), "accuracy": accuracy_score(y, pred)}

    # ---------- 4. Training settings ----------
    run_name = f"{args.name}_seed{args.seed}"
    out_dir = ROOT / "models" / run_name
    steps_per_epoch = math.ceil(len(train_ds) / args.batch_size)
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        eval_strategy="epoch",                # check validation score after every epoch
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_steps=int(0.1 * steps_per_epoch * args.epochs),   # start gently (10% warm-up)
        load_best_model_at_end=True,          # keep the epoch with the best VALIDATION macro-F1
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        fp16=torch.cuda.is_available(),       # faster maths on GPU
        logging_steps=50,
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )

    # ---------- 5. Train ----------
    t0 = time.perf_counter()
    trainer.train()
    train_time = time.perf_counter() - t0

    # ---------- 6. Test ONCE, with the same evaluate() as the classical models ----------
    t0 = time.perf_counter()
    logits = trainer.predict(test_ds).predictions
    infer_ms = (time.perf_counter() - t0) / len(test_ds) * 1000
    y_pred = np.argmax(logits, axis=-1)

    evaluate(test["label"], y_pred, labels, run_name, texts=test["text"], extra={
        "transformer": args.model, "seed": args.seed, "epochs": args.epochs, "lr": args.lr,
        "batch_size": args.batch_size, "max_length": args.max_length,
        "train_time_s": train_time, "inference_ms_per_text": infer_ms,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "best_val_macro_f1": trainer.state.best_metric,
        **stats,
    })
    shutil.rmtree(out_dir, ignore_errors=True)   # model checkpoints are ~1 GB; results are saved


if __name__ == "__main__":
    main()