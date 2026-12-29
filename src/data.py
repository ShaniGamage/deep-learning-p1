"""Download the dataset, clean it, remove duplicates and make a fixed
stratified train/val/test split.

Run from the project root:  python -m src.data
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml
from datasets import load_dataset
from sklearn.model_selection import train_test_split

from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parents[1]      # the project folder
PROCESSED = ROOT / "data" / "processed"         # where the 3 CSV files go
RESULTS = ROOT / "results"


def load_config(path="configs/default.yaml"):
    """Read our settings (seed, dataset name, split sizes) from the YAML file."""
    with open(ROOT / path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_split(name):
    """Load 'train', 'val' or 'test'. Every model will use this function."""
    return pd.read_csv(PROCESSED / f"{name}.csv", encoding="utf-8", keep_default_na=False)


def main():
    cfg = load_config()
    seed, s = cfg["seed"], cfg["split"]

    # 1. Download
    raw = load_dataset(cfg["dataset"], split="train").to_pandas()
    df = raw[[cfg["text_column"], cfg["label_column"]]].copy()
    df.columns = ["text", "label"]
    n_raw = len(df)

    # 2. Clean every comment (your Step 2 function), drop any that became empty
    df["text_clean"] = df["text"].map(clean_text)
    df = df[df["text_clean"].str.len() > 0]
    n_empty = n_raw - len(df)

    # 3. Duplicates (checked on the CLEANED text)
    #    same text + different labels -> remove ALL copies
    #    same text + same label       -> keep ONE copy
    n_labels = df.groupby("text_clean")["label"].transform("nunique")
    n_conflicting = int((n_labels > 1).sum())
    df = df[n_labels == 1]
    n_before = len(df)
    df = df.drop_duplicates("text_clean").reset_index(drop=True)
    n_dupes = n_before - len(df)

    # 4. Split: 70% train, then the other 30% in half -> 15% val, 15% test
    train, temp = train_test_split(
        df, train_size=s["train"], stratify=df["label"], random_state=seed)
    val, test = train_test_split(
        temp, test_size=s["test"] / (s["val"] + s["test"]),
        stratify=temp["label"], random_state=seed)

    # 5. Save the three sets
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[["text", "text_clean", "label"]].to_csv(
            PROCESSED / f"{name}.csv", index=False, encoding="utf-8")

    # 6. Save a summary (goes into your README later)
    stats = {
        "raw_rows": n_raw,
        "removed_empty": n_empty,
        "removed_conflicting_label_rows": n_conflicting,
        "removed_exact_duplicates": n_dupes,
        "final_rows": len(df),
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "label_counts": {name: part["label"].value_counts().sort_index().tolist()
                         for name, part in [("train", train), ("val", val), ("test", test)]},
        # A "fingerprint" of the test set: must be identical on your PC and on Colab
        "test_md5": hashlib.md5("\n".join(test["text_clean"]).encode("utf-8")).hexdigest(),
    }
    with open(RESULTS / "data_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()