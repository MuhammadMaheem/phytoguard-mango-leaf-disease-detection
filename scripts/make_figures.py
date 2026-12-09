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
    knn, xgb = M["training_curves"]["knn"], M["training_curves"]["xgboost"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].plot(knn["k"], np.array(knn["cv_acc"]) * 100, color=ORANGE, label="cross-validation")
    axes[0].plot(knn["k"], np.array(knn["val_acc"]) * 100, color=BLUE, label="validation")
    axes[0].axvline(knn["best_k"], color=GREY, ls=":")
    axes[0].set(title=f"kNN accuracy (%) at each of the {len(knn['k'])} steps (chosen k = {knn['best_k']})",
                xlabel="step = number of neighbours k")
    r = range(1, len(xgb["train_mlogloss"]) + 1)
    axes[1].plot(r, xgb["train_mlogloss"], color=GREEN, label="train")
    axes[1].plot(r, xgb["val_mlogloss"], color=BLUE, label="validation")
    axes[1].set(title="XGBoost log loss", xlabel="boosting round")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    save(fig, "curves")


def confusion() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    short = [c.replace(" ", "\n") for c in CLASSES]
    for ax, name in zip(axes, ["kNN", "XGBoost"]):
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
    bars = ax.barh(names, values, color=[ORANGE if n.startswith("kNN") else GREEN if n.startswith("XGB") else GREY for n in names])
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
    feats = np.load(ROOT / "artifacts" / "extracted_features.npz")["X"]
    feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-9)
    feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    best = None
    for _, members in df.groupby("group"):
        idx = members.index.to_numpy()
        if len(idx) < 2:
            continue
        sim = feats[idx] @ feats[idx].T
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                # visibly the same leaf, but not a byte-identical copy
                if 0.80 < sim[a, b] < 0.97 and (best is None or sim[a, b] > best[0]):
                    best = (sim[a, b], idx[a], idx[b])
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax, i, title in zip(axes, best[1:], ["image A", "image B (same leaf)"]):
        ax.imshow(Image.open(df.filepath[i]).convert("RGB").resize((400, 300)))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    save(fig, "duplicate_pair")


def features_demo() -> None:
    """One real leaf and four of the measurements computed from it."""
    import cv2
    demo = ROOT / "demo_images" / "anthracnose_1.jpg"
    rgb = np.array(Image.open(demo).convert("RGB").resize((224, 224)))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    centre = gray[1:-1, 1:-1]
    code = np.zeros_like(centre, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(shifts):
        nb = gray[1 + dy: 223 + dy, 1 + dx: 223 + dx]
        code |= (nb >= centre).astype(np.uint8) << bit
    hue_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel()
    hue_hist /= hue_hist.sum()
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.9))
    axes[0].imshow(rgb); axes[0].set_title("1. The photo", fontsize=10)
    axes[1].bar(range(16), hue_hist, color=GREEN); axes[1].set_title("2. Colour: hue histogram\n(16 numbers)", fontsize=10)
    axes[1].set_xlabel("hue bin"); axes[1].set_yticks([])
    axes[2].imshow(edges, cmap="gray"); axes[2].set_title("3. Edges (Canny)\n(how much outline)", fontsize=10)
    axes[3].imshow(code, cmap="viridis"); axes[3].set_title("4. Texture (LBP code)\n(10-number histogram)", fontsize=10)
    grid = np.array([[rgb[y:y + 74, x:x + 74].reshape(-1, 3).mean(axis=0) for x in (0, 74, 148)] for y in (0, 74, 148)]).astype(np.uint8)
    axes[4].imshow(grid, interpolation="nearest"); axes[4].set_title("5. Layout: average colour\nin a 3×3 grid", fontsize=10)
    for i, ax in enumerate(axes):
        if i != 1:
            ax.axis("off")
    save(fig, "features_demo")


def knn_toy() -> None:
    """Illustration (made-up points): how the answer can change with k."""
    rng = np.random.default_rng(3)
    centres = {"Healthy": ((2.0, 2.0), GREEN), "Anthracnose": ((5.0, 4.5), ORANGE), "Sooty Mould": ((2.2, 5.2), RED)}
    pts, labels = [], []
    for name, (c, _) in centres.items():
        pts.append(rng.normal(c, 0.75, size=(18, 2)))
        labels += [name] * 18
    pts = np.vstack(pts)
    labels = np.array(labels)
    query = np.array([2.9, 4.9])
    order = np.argsort(np.linalg.norm(pts - query, axis=1))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True, sharey=True)
    for ax, k in zip(axes, (1, 5, 15)):
        for name, (_, col) in centres.items():
            m = labels == name
            ax.scatter(pts[m, 0], pts[m, 1], s=22, color=col, label=name, alpha=0.8)
        near = order[:k]
        ax.scatter(pts[near, 0], pts[near, 1], s=90, facecolors="none", edgecolors="black", linewidths=1.2)
        ax.scatter(*query, marker="*", s=240, color="black", zorder=5)
        votes = {n: int((labels[near] == n).sum()) for n in centres}
        winner = max(votes, key=votes.get)
        ax.set_title(f"k = {k}:  votes {votes['Healthy']} / {votes['Anthracnose']} / {votes['Sooty Mould']}  →  {winner}", fontsize=10)
        ax.set_xlabel("feature 1 (e.g. greenness)")
    axes[0].set_ylabel("feature 2 (e.g. dark spots)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, fontsize=9, loc="lower center", ncol=3)
    fig.subplots_adjust(bottom=0.28)
    fig.savefig(OUT / "knn_toy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def boosting_demo() -> None:
    """Real XGBoost on one real test leaf: confidence in the true class as trees are added."""
    import joblib
    X = np.load(ROOT / "artifacts" / "extracted_features.npz")["X"]
    df = pd.read_csv(ROOT / "artifacts" / "dataset_manifest.csv")
    model = joblib.load(ROOT / "artifacts" / "xgb_model.joblib")
    idx = df.index[(df.split == "test") & (df.label_name == "Powdery Mildew")][0]
    rounds = sorted({int(r) for r in np.geomspace(1, model.best_iteration + 1, 60)})
    probs = np.array([model.predict_proba(X[idx:idx + 1], iteration_range=(0, r))[0] for r in rounds])
    true = int(df.label[idx])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for cls in range(len(CLASSES)):
        if cls != true:
            ax.plot(rounds, probs[:, cls], color="#c9d3cc", lw=1)
    ax.plot(rounds, probs[:, true], color=GREEN, lw=2.6, label=f"true class: {CLASSES[true]}")
    ax.axhline(1 / len(CLASSES), color=GREY, ls=":", lw=1)
    ax.text(rounds[-1], 1 / len(CLASSES) + 0.02, "start: 1 in 8", ha="right", fontsize=8, color=GREY)
    ax.set(xlabel="trees added (boosting rounds)", ylabel="probability", ylim=(0, 1.02), xscale="log",
           title="XGBoost on one real test leaf: confidence builds round by round")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.3)
    save(fig, "boosting_demo")


def metrics_demo() -> None:
    """Confusion-matrix vocabulary on a made-up two-class example."""
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    cells = [[("True positive", "sick, said sick", GREEN), ("False negative", "sick, said healthy", RED)],
             [("False positive", "healthy, said sick", ORANGE), ("True negative", "healthy, said healthy", GREEN)]]
    for r in range(2):
        for col in range(2):
            title, sub, color = cells[r][col]
            ax.add_patch(plt.Rectangle((col, 1 - r), 1, 1, facecolor=color, alpha=0.2, edgecolor=color, lw=2))
            ax.text(col + 0.5, 1.6 - r, title, ha="center", va="center", fontsize=12, fontweight="bold")
            ax.text(col + 0.5, 1.35 - r, sub, ha="center", va="center", fontsize=9.5)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5], ["model says: sick", "model says: healthy"])
    ax.set_yticks([0.5, 1.5], ["really healthy", "really sick"])
    ax.tick_params(length=0)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    ax.set_title("Precision = TP / (TP + FP)      Recall = TP / (TP + FN)", fontsize=10, pad=10)
    save(fig, "metrics_demo")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9})
    curves()
    confusion()
    timings()
    features_demo()
    knn_toy()
    metrics_demo()
    # These two read the dataset through files that only exist after training; a fresh clone keeps the saved copies.
    if all((ROOT / "artifacts" / n).exists() for n in ("dataset_manifest.csv", "extracted_features.npz")):
        samples()
        duplicate_pair()
        boosting_demo()
    else:
        print("No training files here; keeping the saved dataset figures.")
    print(f"Figures written to {OUT.relative_to(ROOT)}")
