"""
Plots Training vs Validation Loss and Accuracy from results/metrics.json
and saves a side-by-side PNG to results/training_curves.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless-safe for Windows, WSL, and CI
import matplotlib.pyplot as plt


def plot_training_curves(
    metrics_path: Path = Path("results/metrics.json"),
    out_path: Path = Path("results/training_curves.png"),
) -> Path:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    history = data["history"]
    epochs = [h["epoch"] for h in history]

    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_acc = [h["val_accuracy"] * 100.0 for h in history]
    train_acc = [h["train_accuracy"] * 100.0 for h in history if "train_accuracy" in h]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    # Panel 1: Loss
    ax1.plot(epochs, train_loss, marker="o", label="Train Loss")
    ax1.plot(epochs, val_loss, marker="s", label="Val Loss")
    ax1.set_title("Training vs Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Panel 2: Accuracy
    if len(train_acc) == len(epochs):
        ax2.plot(epochs, train_acc, marker="o", label="Train Accuracy")
    ax2.plot(epochs, val_acc, marker="s", label="Val Accuracy")
    ax2.set_title("Training vs Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle(f"VoxShield-AI Training Curves (Best Val EER: {data['best_val_eer'] * 100:.2f}%)")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    assert out_path.exists() and out_path.stat().st_size > 0
    return out_path


if __name__ == "__main__":
    saved = plot_training_curves()
    print(f"Saved plot -> {saved}")