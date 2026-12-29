"""Shared evaluation: metrics JSON, confusion-matrix figure, test predictions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
FIG_DIR = ROOT / "results" / "figures"
PRED_DIR = ROOT / "results" / "predictions"


def evaluate(y_true, y_pred, label_names, run_name, texts=None, extra=None):
    for d in (METRICS_DIR, FIG_DIR, PRED_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Scores
    report = classification_report(y_true, y_pred, target_names=label_names,
                                   output_dict=True, zero_division=0)
    metrics = {
        "run": run_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "per_class": {n: {k: report[n][k] for k in ("precision", "recall", "f1-score", "support")}
                      for n in label_names},
        **(extra or {}),
    }
    with open(METRICS_DIR / f"{run_name}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # 2. Confusion matrix picture
    #    colour = % of each true class (row); number = how many comments
    cm = confusion_matrix(y_true, y_pred, labels=range(len(label_names)))
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="Blues", vmin=0, vmax=1,
                xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{run_name}\nmacro-F1 = {metrics['macro_f1']:.3f}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"cm_{run_name}.png", dpi=150)
    plt.close(fig)

    # 3. Save every test prediction (for studying mistakes later)
    if texts is not None:
        pd.DataFrame({"text": list(texts), "true": list(y_true), "pred": list(y_pred)}).to_csv(
            PRED_DIR / f"{run_name}.csv", index=False, encoding="utf-8")

    print(classification_report(y_true, y_pred, target_names=label_names,
                                digits=3, zero_division=0))
    return metrics