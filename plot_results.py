"""
plot_results.py — Visualise training history and evaluation metrics

Usage:
  python plot_results.py                        # plots from logs/
  python plot_results.py --eval                 # also plots eval metrics
"""

import json
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import numpy as np

sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})


def load_history():
    path = Path("logs/training_history.json")
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_eval():
    path = Path("logs/eval_results.json")
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def plot_training(history: dict, save_path: str = "logs/training_curves.png"):
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Training Progress", fontsize=14, fontweight="bold")

    # Loss
    axes[0].plot(epochs, history["train_loss"], "o-", label="Train", color="#2196F3")
    axes[0].plot(epochs, history["val_loss"],   "s--", label="Val",   color="#F44336")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    # Perplexity
    axes[1].plot(epochs, history["val_ppl"], "D-", color="#4CAF50")
    axes[1].set_title("Validation Perplexity")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Perplexity")

    # Improvement
    improvements = [0] + [
        history["val_loss"][i-1] - history["val_loss"][i]
        for i in range(1, len(history["val_loss"]))
    ]
    colors = ["#4CAF50" if v >= 0 else "#F44336" for v in improvements]
    axes[2].bar(epochs, improvements, color=colors)
    axes[2].axhline(0, color="gray", linewidth=0.8)
    axes[2].set_title("Val Loss Improvement per Epoch")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Δ Loss")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Training curves → {save_path}")
    plt.show()


def plot_eval_metrics(metrics: dict, save_path: str = "logs/eval_metrics.png"):
    # Separate scalar metrics and BLEU
    bleu_keys   = ["bleu-1", "bleu-2", "bleu-4"]
    other_keys  = [k for k in metrics if k not in bleu_keys + ["avg_response_len", "perplexity"]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Evaluation Metrics (Test Set)", fontsize=14, fontweight="bold")

    # BLEU
    bleu_vals = [metrics.get(k, 0) for k in bleu_keys]
    axes[0].bar(bleu_keys, bleu_vals, color=["#64B5F6", "#42A5F5", "#1565C0"])
    axes[0].set_title("BLEU Scores")
    axes[0].set_ylabel("Score")
    for i, v in enumerate(bleu_vals):
        axes[0].text(i, v + 0.001, f"{v:.3f}", ha="center", fontsize=9)

    # Distinct & ROUGE
    extra = {k: metrics[k] for k in ["rouge-L", "distinct-1", "distinct-2"] if k in metrics}
    if extra:
        axes[1].bar(list(extra.keys()), list(extra.values()),
                    color=["#A5D6A7", "#66BB6A", "#2E7D32"])
        axes[1].set_title("Rouge & Diversity")
        for i, (k, v) in enumerate(extra.items()):
            axes[1].text(i, v + 0.001, f"{v:.3f}", ha="center", fontsize=9)

    # Perplexity + Avg Length
    summary = {}
    if "perplexity" in metrics:
        summary["Perplexity"] = metrics["perplexity"]
    if "avg_response_len" in metrics:
        summary["Avg Resp Len"] = metrics["avg_response_len"]

    axes[2].bar(list(summary.keys()), list(summary.values()),
                color=["#CE93D8", "#AB47BC"])
    axes[2].set_title("Perplexity & Length")
    for i, (k, v) in enumerate(summary.items()):
        axes[2].text(i, v * 0.97, f"{v:.1f}", ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Eval metrics → {save_path}")
    plt.show()


def plot_sample_responses(n: int = 10, save_path: str = "logs/sample_responses_table.png"):
    path = Path("logs/sample_responses.json")
    if not path.exists():
        return
    with open(path) as f:
        samples = json.load(f)[:n]

    fig, ax = plt.subplots(figsize=(16, n * 0.9 + 1.5))
    ax.axis("off")
    table_data = [["Input", "Reference", "Generated"]]
    for s in samples:
        table_data.append([
            s["input"][:60] + "..." if len(s["input"]) > 60 else s["input"],
            s["reference"][:50] + "..." if len(s["reference"]) > 50 else s["reference"],
            s["generated"][:50] + "..." if len(s["generated"]) > 50 else s["generated"],
        ])

    tbl = ax.table(
        cellText=table_data[1:],
        colLabels=table_data[0],
        cellLoc="left",
        loc="center",
        colWidths=[0.4, 0.3, 0.3],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.8)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1565C0")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#E3F2FD")

    ax.set_title("Sample Model Responses", fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Sample responses table → {save_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval",    action="store_true", help="Also plot eval metrics")
    parser.add_argument("--samples", action="store_true", help="Plot sample response table")
    args = parser.parse_args()

    os.makedirs("logs", exist_ok=True)

    history = load_history()
    if history:
        plot_training(history)
    else:
        print("No training history found at logs/training_history.json")

    if args.eval:
        metrics = load_eval()
        if metrics:
            plot_eval_metrics(metrics)
            if args.samples:
                plot_sample_responses()
        else:
            print("No eval results found at logs/eval_results.json")
