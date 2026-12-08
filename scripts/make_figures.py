"""Print-friendly figures for the Word report and slides, drawn from artifacts/metrics.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from content import stage_label

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts" / "report_figures"
M = json.loads((ROOT / "artifacts" / "metrics.json").read_text())
GREEN, BLUE, ORANGE, RED, GREY = "#1f8a5b", "#2272b4", "#d9831f", "#c0392b", "#7a8a80"
CLASSES = M["dataset"]["classes"]


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=180)
    plt.close(fig)


def curves() -> None:
    rnn, xgb = M["training_curves"]["rnn"], M["training_curves"]["xgboost"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    e = range(1, len(rnn["train_loss"]) + 1)
    axes[0].plot(e, rnn["train_loss"], color=BLUE, label="train")
    axes[0].plot(e, rnn["val_loss"], color=RED, label="validation")
    axes[0].set(title="RNN loss", xlabel="epoch")
    axes[1].plot(e, np.array(rnn["train_acc"]) * 100, color=BLUE, label="train")
    axes[1].plot(e, np.array(rnn["val_acc"]) * 100, color=RED, label="validation")
    axes[1].set(title="RNN accuracy (%)", xlabel="epoch")
    r = range(1, len(xgb["train_mlogloss"]) + 1)
    axes[2].plot(r, xgb["train_mlogloss"], color=GREEN, label="train")
    axes[2].plot(r, xgb["val_mlogloss"], color=ORANGE, label="validation")
    axes[2].set(title="XGBoost log loss", xlabel="boosting round")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    save(fig, "curves")


def confusion() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    short = [c.replace(" ", "\n") for c in CLASSES]
    for ax, name in zip(axes, ["RNN (BiGRU)", "XGBoost"]):
        cm = np.array(M["models"][name]["confusion_matrix"])
        ax.imshow(cm, cmap="Greens")
        for (i, j), v in np.ndenumerate(cm):
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=8,
                        color="white" if v > cm.max() / 2 else "black")
        ax.set(title=f"{name}: {M['models'][name]['accuracy'] * 100:.2f}% accuracy", xlabel="predicted", ylabel="actual")
        ax.set_xticks(range(8), short, fontsize=7)
        ax.set_yticks(range(8), CLASSES, fontsize=7)
    save(fig, "confusion")


def timings() -> None:
    t = {k: v for k, v in M["timings_sec"].items() if k != "total"}
    names = [stage_label(k) for k in t][::-1]
    values = list(t.values())[::-1]
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.barh(names, values, color=[BLUE if n.startswith("rnn") else GREEN if n.startswith("xgb") else GREY for n in names])
    ax.bar_label(bars, fmt="%.0f s", padding=3, fontsize=8)
    ax.set(xlabel="seconds", title=f"Time per stage (total {M['timings_sec']['total'] / 60:.1f} minutes)")
    ax.set_xlim(0, max(values) * 1.15)
    save(fig, "timings")


def samples() -> None:
    df = pd.read_csv(ROOT / "artifacts" / "dataset_manifest.csv")
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6))
    for ax, cls in zip(axes.ravel(), CLASSES):
        path = df[df.label_name == cls].filepath.iloc[3]
        ax.imshow(Image.open(path).convert("RGB").resize((320, 240)))
        ax.set_title(cls, fontsize=11)
        ax.axis("off")
    save(fig, "samples")


def duplicate_pair() -> None:
    """One real example of the same leaf sitting on both sides of a random split."""
    df = pd.read_csv(ROOT / "artifacts" / "dataset_manifest.csv")
    deep = np.load(ROOT / "artifacts" / "extracted_features.npz")["X_tab"][:, :576]
    deep = deep / np.linalg.norm(deep, axis=1, keepdims=True)
    best = None
    for _, members in df.groupby("group"):
        idx = members.index.to_numpy()
        if len(idx) < 2:
            continue
        sim = deep[idx] @ deep[idx].T
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                # visibly the same leaf, but not a byte-identical copy
                if 0.93 < sim[a, b] < 0.975 and (best is None or sim[a, b] > best[0]):
                    best = (sim[a, b], idx[a], idx[b])
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax, i, title in zip(axes, best[1:], ["image A", "image B (same leaf)"]):
        ax.imshow(Image.open(df.filepath[i]).convert("RGB").resize((400, 300)))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    save(fig, "duplicate_pair")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9})
    curves()
    confusion()
    timings()
    # These two read the dataset through files that only exist after training; a fresh clone keeps the saved copies.
    if all((ROOT / "artifacts" / n).exists() for n in ("dataset_manifest.csv", "extracted_features.npz")):
        samples()
        duplicate_pair()
    else:
        print("No training files here; keeping the saved dataset figures.")
    print(f"Figures written to {OUT.relative_to(ROOT)}")
