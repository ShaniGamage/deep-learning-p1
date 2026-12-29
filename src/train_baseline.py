"""Step 4: TF-IDF + Logistic Regression baseline.

Run from the project root:  python -m src.train_baseline
"""
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.data import load_config, load_split
from src.evaluate import evaluate
from src.preprocess import tokenize

ROOT = Path(__file__).resolve().parents[1]


def main():
    cfg = load_config()
    seed, labels = cfg["seed"], cfg["label_names"]
    train, val, test = load_split("train"), load_split("val"), load_split("test")

    # ---------- 1. Text -> numbers (TF-IDF) ----------
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize,      # OUR Sinhala-safe tokeniser (split on spaces)
        token_pattern=None,      # switch off scikit-learn's default \w pattern
        lowercase=False,         # already done in clean_text
        ngram_range=(1, 2),      # single words AND pairs of words ("හොඳ නැහැ")
        min_df=2,                # ignore words that appear in only 1 comment
        sublinear_tf=True,       # a word 10 times isn't 10x more important
    )
    X_train = vectorizer.fit_transform(train["text_clean"])   # LEARN vocabulary from train only
    X_val = vectorizer.transform(val["text_clean"])           # just APPLY it
    X_test = vectorizer.transform(test["text_clean"])
    print(f"Vocabulary size: {X_train.shape[1]:,} words/word-pairs")
    print(f"Train matrix: {X_train.shape[0]:,} comments x {X_train.shape[1]:,} numbers each\n")

    # ---------- 2. Find the best C on the VALIDATION set ----------
    best_C, best_f1 = None, -1.0
    for C in [0.3, 1, 3, 10]:
        model = LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=seed)
        model.fit(X_train, train["label"])
        f1 = f1_score(val["label"], model.predict(X_val), average="macro")
        print(f"C={C:<4}  validation macro-F1 = {f1:.4f}")
        if f1 > best_f1:
            best_C, best_f1 = C, f1
    print(f"\nBest C = {best_C}\n")

    # ---------- 3. Train the final model, test it ONCE ----------
    t0 = time.perf_counter()
    model = LogisticRegression(C=best_C, max_iter=3000, class_weight="balanced", random_state=seed)
    model.fit(X_train, train["label"])
    train_time = time.perf_counter() - t0

    y_pred = model.predict(X_test)
    evaluate(test["label"], y_pred, labels, "lr_word", texts=test["text"], extra={
        "model": "lr", "features": "word", "best_param": best_C,
        "val_macro_f1": best_f1, "train_time_s": train_time,
        "n_features": X_train.shape[1], "seed": seed,
    })

    # ---------- 4. Save the model ----------
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": model}, ROOT / "models" / "lr_word.joblib")

    # ---------- 5. Peek inside: which words push towards each class? ----------
    words = vectorizer.get_feature_names_out()
    for i, label in enumerate(labels):
        top = model.coef_[i].argsort()[-12:][::-1]
        print(f"Top words for {label.upper():9}:", " | ".join(words[j] for j in top))


if __name__ == "__main__":
    main()