"""TF-IDF + Logistic Regression / Linear SVM / Naive Bayes.

Examples (run from the project root):
    python -m src.train_classical --model svm --features char
    python -m src.train_classical --all
"""
import argparse
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.data import load_config, load_split
from src.evaluate import evaluate
from src.preprocess import tokenize

ROOT = Path(__file__).resolve().parents[1]

# Setting values to try for each model (the best one is picked on VALIDATION).
GRID = {
    "lr":  [0.3, 1, 3, 10],             # C
    "svm": [0.03, 0.1, 0.3, 1, 3],      # C
    "nb":  [0.03, 0.1, 0.3, 1.0],       # alpha (smoothing)
}


def make_model(name, value, seed):
    if name == "lr":
        return LogisticRegression(C=value, max_iter=3000, class_weight="balanced", random_state=seed)
    if name == "svm":
        return LinearSVC(C=value, class_weight="balanced", random_state=seed)
    if name == "nb":
        return ComplementNB(alpha=value)
    raise ValueError(name)


def make_features(kind):
    # Word features: exactly the same as Step 4
    word = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                           ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    # Character features: pieces of 2-5 characters, taken inside each word
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                           sublinear_tf=True, max_features=300_000)
    if kind == "word":
        return word
    if kind == "char":
        return char
    if kind == "word+char":
        return FeatureUnion([("word", word), ("char", char)])   # glue both side by side
    raise ValueError(kind)


def run(model_name, features, vec, vec_time, X, cfg, train, val, test):
    """Tune one model on validation, test it once, save everything."""
    seed, labels = cfg["seed"], cfg["label_names"]
    run_name = f"{model_name}_{features.replace('+', '_')}"
    print(f"\n=== {run_name} ===")

    # 1) Choose the setting on the VALIDATION set (never on test)
    best = (None, -1.0)
    for value in GRID[model_name]:
        clf = make_model(model_name, value, seed).fit(X["train"], train["label"])
        f1 = f1_score(val["label"], clf.predict(X["val"]), average="macro")
        print(f"  param={value:<6} val macro-F1={f1:.4f}")
        if f1 > best[1]:
            best = (value, f1)

    # 2) Retrain with the best setting, time it, then evaluate ONCE on test
    t0 = time.perf_counter()
    clf = make_model(model_name, best[0], seed).fit(X["train"], train["label"])
    train_time = time.perf_counter() - t0 + vec_time
    t0 = time.perf_counter()
    y_pred = clf.predict(vec.transform(test["text_clean"]))
    infer_ms = (time.perf_counter() - t0) / len(test) * 1000

    # 3) Save the vectoriser + model together
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(Pipeline([("tfidf", vec), ("clf", clf)]), ROOT / "models" / f"{run_name}.joblib")

    return evaluate(test["label"], y_pred, labels, run_name, texts=test["text"], extra={
        "model": model_name, "features": features, "best_param": best[0],
        "val_macro_f1": best[1], "train_time_s": train_time,
        "inference_ms_per_text": infer_ms, "n_features": X["train"].shape[1], "seed": seed,
    })


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(GRID), default="lr")
    p.add_argument("--features", choices=["word", "char", "word+char"], default="word")
    p.add_argument("--all", action="store_true", help="run every model x feature combination")
    args = p.parse_args()

    cfg = load_config()
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    feature_kinds = ["word", "char", "word+char"] if args.all else [args.features]
    model_names = list(GRID) if args.all else [args.model]

    for features in feature_kinds:
        # Build the TF-IDF numbers ONCE per feature type (learned from TRAIN only),
        # then reuse them for all 3 models -> much faster.
        print(f"\nBuilding '{features}' TF-IDF features...")
        vec = make_features(features)
        t0 = time.perf_counter()
        X = {"train": vec.fit_transform(train["text_clean"])}
        vec_time = time.perf_counter() - t0
        X["val"] = vec.transform(val["text_clean"])
        print(f"  {X['train'].shape[1]:,} features in {vec_time:.1f}s")
        for model_name in model_names:
            run(model_name, features, vec, vec_time, X, cfg, train, val, test)


if __name__ == "__main__":
    main()