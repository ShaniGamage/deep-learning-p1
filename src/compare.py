"""Collect every results/metrics/*.json into one comparison table + charts.

Run from the project root:  python -m src.compare
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
FIG_DIR = ROOT / "results" / "figures"

FAMILY_COLOURS = {"Classical ML": "#257de0", "Transformer": "#f47230"}
TEXT, GRID = "#191919", "#e5e5e5"


def load_runs():
    """Read every result JSON into one table (one row per run)."""
    rows = []
    for path in sorted(METRICS_DIR.glob("*.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        row = {
            "system": re.sub(r"_seed\d+$", "", m["run"]),   # xlmr_seed1 -> xlmr
            "family": "Transformer" if "transformer" in m else "Classical ML",
            "macro_f1": m["macro_f1"],
            "accuracy": m["accuracy"],
            "train_time_s": m.get("train_time_s"),
            "inference_ms_per_text": m.get("inference_ms_per_text"),
        }
        for cls, v in m["per_class"].items():
            row[f"f1_{cls}"] = v["f1-score"]
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(runs):
    """If a model was run with several seeds: average them, and measure the spread (std)."""
    num = runs.drop(columns=["family"]).groupby("system")
    mean, std, n = num.mean(), num.std().fillna(0), num.size()
    table = mean.copy()
    table["macro_f1_std"] = std["macro_f1"]
    table["n_seeds"] = n
    table["family"] = runs.groupby("system")["family"].first()
    return table.sort_values("macro_f1", ascending=False)


def write_markdown(table, path):
    """Write the table in Markdown format, ready to paste into README.md."""
    f1_cols = [c for c in table.columns if c.startswith("f1_")]
    header = (["System", "Family", "Macro-F1", "Accuracy"]
              + [c[3:].capitalize() + " F1" for c in f1_cols]
              + ["Train time (s)", "Inference (ms/text)", "Seeds"])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, r in table.iterrows():
        f1 = f"{r.macro_f1:.3f}" + (f" ± {r.macro_f1_std:.3f}" if r.n_seeds > 1 else "")
        cells = ([f"`{name}`", r.family, f1, f"{r.accuracy:.3f}"]
                 + [f"{r[c]:.3f}" for c in f1_cols]
                 + [f"{r.train_time_s:.0f}" if pd.notna(r.train_time_s) else "-",
                    f"{r.inference_ms_per_text:.2f}" if pd.notna(r.inference_ms_per_text) else "-",
                    str(int(r.n_seeds))])
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_macro_f1(table, path):
    """Horizontal bar chart: one bar per model, best at the top."""
    t = table.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(t) + 1.2))
    colours = [FAMILY_COLOURS[f] for f in t["family"]]
    has_err = (t["macro_f1_std"] > 0).any()              # error bars only with >1 seed
    ax.barh(t.index, t["macro_f1"], xerr=t["macro_f1_std"] if has_err else None, color=colours,
            height=0.7, edgecolor="white", linewidth=2,
            error_kw={"ecolor": TEXT, "elinewidth": 1, "capsize": 3})
    for y, (v, s) in enumerate(zip(t["macro_f1"], t["macro_f1_std"])):
        ax.text(v + s + 0.008, y, f"{v:.3f}", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, min(1.0, t["macro_f1"].max() + 0.12))
    ax.set_xlabel("Macro-F1 on test set (higher is better)", color=TEXT)
    ax.set_title("Model comparison: Sinhala 3-class sentiment", color=TEXT, loc="left", pad=28)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOURS.values()]
    present = [f for f in FAMILY_COLOURS if f in set(t["family"])]
    ax.legend([handles[list(FAMILY_COLOURS).index(f)] for f in present], present,
              frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              borderaxespad=0.2, handlelength=1, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class(table, path):
    """Heatmap: rows = models, columns = classes, colour = F1."""
    f1_cols = [c for c in table.columns if c.startswith("f1_")]
    data = table[f1_cols].rename(columns=lambda c: c[3:])
    fig, ax = plt.subplots(figsize=(5.5, 0.42 * len(data) + 1.2))
    sns.heatmap(data, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                cbar_kws={"label": "F1"}, linewidths=2, linecolor="white", ax=ax)
    ax.set_title("Per-class F1 on test set", color=TEXT, loc="left")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    runs = load_runs()
    if runs.empty:
        raise SystemExit("No results/metrics/*.json found - train some models first.")
    table = summarise(runs)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT / "results" / "comparison.csv")
    write_markdown(table, ROOT / "results" / "comparison.md")
    plot_macro_f1(table, FIG_DIR / "model_comparison.png")
    plot_per_class(table, FIG_DIR / "per_class_f1.png")
    print((ROOT / "results" / "comparison.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()