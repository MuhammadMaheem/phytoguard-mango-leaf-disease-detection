"""Production-Grade Training, Hyperparameter Tuning, and Benchmarking Pipeline.

Trains and rigorously compares 4 distinct model families on the MangoLeafBD dataset:
  1. XGBoost (Gradient Boosted Decision Trees — Hist, Regularized, Early-Stopped)
  2. Spatial BiGRU + Attention RNN (PyTorch Deep Recurrent Neural Network)
  3. K-Nearest Neighbors (StandardScaler + PCA + Distance-Weighted Cosine KNN)
  4. Decision Tree (Cost-Complexity Pruned CART)
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.dataset import build_manifest, download_dataset, export_demo_images
from src.dedup import find_photo_groups, grouped_split
from src.features import HybridLeafFeatureExtractor, get_all_feature_names
from src.rnn_model import predict_proba_rnn, train_spatial_rnn

SEED = 42
RNN_EPOCHS = 50  # assignment minimum


def machine_info() -> Dict[str, Any]:
    """Describe the hardware the timings were measured on."""
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    return {"cpu": cpu, "threads": os.cpu_count(), "ram_gb": round(ram, 1), "device": "CPU only"}


def single_latency_ms(predict, X: np.ndarray, n: int = 40) -> float:
    """Median time to classify ONE sample (what the live demo does)."""
    times = []
    for i in range(min(n, len(X))):
        start = time.perf_counter()
        predict(X[i : i + 1])
        times.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times))


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    train_time_sec: float,
    latency_ms: float,
    cv_mean: float,
    cv_std: float,
    best_params: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute a complete production evaluation suite for a multi-class classifier."""
    y_pred = np.argmax(y_prob, axis=1)
    y_prob_clipped = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    y_prob_clipped /= y_prob_clipped.sum(axis=1, keepdims=True)

    num_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

    roc_auc = float(
        roc_auc_score(y_true_bin, y_prob_clipped, average="macro", multi_class="ovr")
    )

    # Compute micro-averaged ROC curve (subsampled to <= 80 points for lightweight JSON)
    fpr, tpr, _ = roc_curve(y_true_bin.ravel(), y_prob_clipped.ravel())
    if len(fpr) > 80:
        idx = np.linspace(0, len(fpr) - 1, 80).astype(int)
        fpr, tpr = fpr[idx], tpr[idx]

    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    per_class = {
        cls: {
            "precision": round(float(report_dict[cls]["precision"]), 4),
            "recall": round(float(report_dict[cls]["recall"]), 4),
            "f1": round(float(report_dict[cls]["f1-score"]), 4),
            "support": int(report_dict[cls]["support"]),
        }
        for cls in class_names
    }

    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "roc_auc_macro": round(roc_auc, 4),
        "log_loss": round(float(log_loss(y_true, y_prob_clipped)), 4),
        "cv_accuracy_mean": round(float(cv_mean), 4),
        "cv_accuracy_std": round(float(cv_std), 4),
        "train_time_sec": round(float(train_time_sec), 2),
        "inference_latency_ms": round(float(latency_ms), 3),
        "best_params": best_params,
        "per_class": per_class,
        "confusion_matrix": cm,
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        },
    }


def generate_plots(
    metrics: Dict[str, Any],
    X_test_tab: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    plots_dir: Path,
) -> None:
    """Save publication-grade matplotlib/seaborn evaluation figures."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b1310",
            "axes.facecolor": "#111c17",
            "axes.edgecolor": "#263b32",
            "axes.labelcolor": "#e2efe8",
            "xtick.color": "#b7cfc3",
            "ytick.color": "#b7cfc3",
            "text.color": "#e2efe8",
            "grid.color": "#1e3028",
            "font.size": 10,
        }
    )

    model_order = ["XGBoost", "RNN (BiGRU)", "KNN", "Decision Tree"]
    palette = ["#10b981", "#38bdf8", "#f59e0b", "#a855f7"]

    # 1. Model Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=160)
    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_macro"]
    metric_labels = ["Accuracy", "Precision", "Recall", "Macro F1", "ROC-AUC"]
    x = np.arange(len(metric_keys))
    width = 0.19

    for idx, (m_name, color) in enumerate(zip(model_order, palette)):
        vals = [metrics["models"][m_name][k] * 100 for k in metric_keys]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=m_name, color=color, alpha=0.92)
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#e2efe8",
            )

    ax.set_ylabel("Score (%)")
    ax.set_title("MangoLeafBD Test-Set Benchmark: XGBoost vs RNN vs KNN vs Decision Tree", pad=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(plots_dir / "model_comparison.png")
    plt.close(fig)

    # 2. Confusion Matrices (2x2 Grid)
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), dpi=150)
    short_names = [c.replace(" ", "\n") for c in class_names]
    for ax, m_name in zip(axes.ravel(), model_order):
        cm = np.array(metrics["models"][m_name]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="YlGn",
            xticklabels=short_names,
            yticklabels=short_names,
            cbar=False,
            ax=ax,
            linewidths=0.4,
            linecolor="#0b1310",
        )
        acc = metrics["models"][m_name]["accuracy"] * 100
        ax.set_title(f"{m_name}  (Test Acc: {acc:.2f}%)", fontweight="bold", pad=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout(pad=2.0)
    fig.savefig(plots_dir / "confusion_matrices.png")
    plt.close(fig)

    # 3. Learning Curves (XGBoost mlogloss + RNN BiGRU Loss/Acc)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
    xgb_hist = metrics["training_curves"]["xgboost"]
    rounds = list(range(1, len(xgb_hist["train_mlogloss"]) + 1))
    axes[0].plot(rounds, xgb_hist["train_mlogloss"], label="Train Multi-LogLoss", color="#10b981", lw=2)
    axes[0].plot(rounds, xgb_hist["val_mlogloss"], label="Val Multi-LogLoss", color="#f59e0b", lw=2)
    axes[0].set_title("XGBoost Boosting Convergence", fontweight="bold")
    axes[0].set_xlabel("Boosting Round")
    axes[0].set_ylabel("Multi-class LogLoss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False)

    rnn_hist = metrics["training_curves"]["rnn"]
    epochs = list(range(1, len(rnn_hist["train_loss"]) + 1))
    axes[1].plot(epochs, rnn_hist["train_loss"], label="Train Loss", color="#38bdf8", lw=2)
    axes[1].plot(epochs, rnn_hist["val_loss"], label="Val Loss", color="#f43f5e", lw=2)
    ax2 = axes[1].twinx()
    ax2.plot(epochs, [a * 100 for a in rnn_hist["val_acc"]], label="Val Accuracy (%)", color="#10b981", lw=2, ls="--")
    ax2.set_ylabel("Validation Accuracy (%)", color="#10b981")
    ax2.tick_params(axis="y", colors="#10b981")
    axes[1].set_title("Spatial BiGRU RNN Training Dynamics", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(plots_dir / "training_curves.png")
    plt.close(fig)

    # 4. Top-20 XGBoost Feature Importances
    top_feats = metrics["feature_importance"]["top_20"]
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=160)
    names = [f["feature"] for f in top_feats][::-1]
    vals = [f["importance"] for f in top_feats][::-1]
    colors = ["#38bdf8" if f["group"] == "Botanical" else "#10b981" for f in top_feats][::-1]
    ax.barh(names, vals, color=colors, alpha=0.9)
    ax.set_title("Top-20 XGBoost Feature Importances (Green=Deep Visual, Blue=Botanical)", fontweight="bold")
    ax.set_xlabel("Normalized Gain Importance")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(plots_dir / "feature_importance.png")
    plt.close(fig)

    # 5. Micro-Averaged ROC Curves
    fig, ax = plt.subplots(figsize=(8, 6), dpi=160)
    for m_name, color in zip(model_order, palette):
        rc = metrics["models"][m_name]["roc_curve"]
        auc_v = metrics["models"][m_name]["roc_auc_macro"]
        ax.plot(rc["fpr"], rc["tpr"], label=f"{m_name} (Macro AUC = {auc_v:.4f})", color=color, lw=2.2)
    ax.plot([0, 1], [0, 1], "w--", alpha=0.4, lw=1.2)
    ax.set_title("Multi-Class ROC Curves (MangoLeafBD Test Set)", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(plots_dir / "roc_curves.png")
    plt.close(fig)

    # 6. 2D PCA Feature Space Projection of Test Leaves
    pca_2d = PCA(n_components=2, random_state=SEED)
    coords = pca_2d.fit_transform(StandardScaler().fit_transform(X_test_tab))
    fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=160)
    cmap = plt.get_cmap("tab10")
    for cls_idx, cls_name in enumerate(class_names):
        mask = y_test == cls_idx
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            label=cls_name,
            s=28,
            alpha=0.82,
            color=cmap(cls_idx),
            edgecolors="none",
        )
    ax.set_title("2D PCA Projection of 626-d Hybrid Plant Leaf Embeddings (Test Set)", fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}% variance)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(frameon=False, ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "embedding_pca.png")
    plt.close(fig)


def run_training_pipeline(project_root: Path) -> Dict[str, Any]:
    """Execute the full end-to-end dataset, feature extraction, training, and evaluation pipeline."""
    data_dir = project_root / "data"
    artifacts_dir = project_root / "artifacts"
    demo_dir = project_root / "demo_images"
    plots_dir = artifacts_dir / "plots"

    timings: Dict[str, float] = {}
    run_start = time.perf_counter()

    t0 = time.perf_counter()
    raw_dir = download_dataset(data_dir)
    df, class_names = build_manifest(raw_dir, artifacts_dir, random_state=SEED)
    timings["dataset_scan"] = time.perf_counter() - t0
    random_split = df["split"].to_numpy().copy()
    print(f"[Pipeline] Loaded {len(df)} images across {len(class_names)} classes: {class_names}")

    # Feature Extraction (with disk caching)
    feat_cache = artifacts_dir / "extracted_features.npz"
    t0 = time.perf_counter()
    if feat_cache.exists():
        print("[Pipeline] Loading cached features...")
        npz = np.load(feat_cache)
        X_tab_all, X_seq_all = npz["X_tab"], npz["X_seq"]
        timings["features_cached_load"] = time.perf_counter() - t0
    else:
        print("[Pipeline] Extracting 626-d tabular + 14x576 sequence features...")
        extractor = HybridLeafFeatureExtractor(device="cpu")
        X_tab_all, X_seq_all = extractor.extract_batch_paths(df["filepath"].tolist(), batch_size=64)
        np.savez_compressed(feat_cache, X_tab=X_tab_all, X_seq=X_seq_all)
        timings["feature_extraction"] = time.perf_counter() - t0

    y_all = df["label"].to_numpy(dtype=np.int64)

    # Leak-free split: all images of one source photo stay on the same side.
    print("[Pipeline] Grouping near-duplicate photos for a leak-free split...")
    t0 = time.perf_counter()
    groups, links = find_photo_groups(df, X_tab_all[:, :576])
    df["group"] = groups
    df["split"] = grouped_split(y_all, groups, seed=SEED)
    df.to_csv(artifacts_dir / "dataset_manifest.csv", index=False)
    timings["duplicate_grouping"] = time.perf_counter() - t0

    test_groups = set(groups[random_split == "test"])
    other_groups = set(groups[random_split != "test"])
    leaked = int(sum(1 for i in np.where(random_split == "test")[0] if groups[i] in other_groups))

    summary_path = artifacts_dir / "dataset_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["split_counts"] = df["split"].value_counts().to_dict()
    summary["photo_groups"] = int(len(set(groups)))
    summary["split_method"] = "Stratified 70/15/15, grouped by source photo (leak-free)"
    summary_path.write_text(json.dumps(summary, indent=2))
    export_demo_images(df, demo_dir, samples_per_class=2)
    print(f"[Pipeline] {summary['photo_groups']} source-photo groups; "
          f"a random split would have leaked {leaked} test images.")

    splits = df["split"].to_numpy()
    tr_idx = splits == "train"
    va_idx = splits == "val"
    te_idx = splits == "test"

    X_tr_tab, y_tr = X_tab_all[tr_idx], y_all[tr_idx]
    X_va_tab, y_va = X_tab_all[va_idx], y_all[va_idx]
    X_te_tab, y_te = X_tab_all[te_idx], y_all[te_idx]
    g_tr = groups[tr_idx]

    X_tr_seq = X_seq_all[tr_idx]
    X_va_seq = X_seq_all[va_idx]
    X_te_seq = X_seq_all[te_idx]

    feature_names = get_all_feature_names()
    (artifacts_dir / "feature_names.json").write_text(json.dumps(feature_names, indent=2))

    skf5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    val_f1: Dict[str, float] = {}
    models_metrics: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. XGBoost (Tuned Multi-Class Gradient Boosted Decision Trees)
    # ------------------------------------------------------------------
    print("\n[1/4] Training & Tuning XGBoost Classifier...")
    t0 = time.perf_counter()
    stage = t0

    # Systematic hyperparameter selection on validation set
    xgb_candidates = [
        {"max_depth": 4, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.50, "reg_lambda": 2.0, "reg_alpha": 0.2},
        {"max_depth": 5, "learning_rate": 0.06, "subsample": 0.85, "colsample_bytree": 0.40, "reg_lambda": 2.5, "reg_alpha": 0.3},
        {"max_depth": 6, "learning_rate": 0.05, "subsample": 0.80, "colsample_bytree": 0.35, "reg_lambda": 3.0, "reg_alpha": 0.5},
    ]
    best_xgb_cfg = xgb_candidates[0]
    best_xgb_val_acc = -1.0
    for cfg in xgb_candidates:
        probe = XGBClassifier(
            n_estimators=220,
            tree_method="hist",
            objective="multi:softprob",
            num_class=len(class_names),
            eval_metric="mlogloss",
            early_stopping_rounds=20,
            random_state=SEED,
            n_jobs=-1,
            **cfg,
        )
        probe.fit(X_tr_tab, y_tr, eval_set=[(X_va_tab, y_va)], verbose=False)
        val_acc = accuracy_score(y_va, probe.predict(X_va_tab))
        print(f"   XGBoost candidate {cfg} -> val_acc={val_acc:.4f}")
        if val_acc > best_xgb_val_acc:
            best_xgb_val_acc = val_acc
            best_xgb_cfg = cfg

    timings["xgb_tuning"] = time.perf_counter() - stage
    stage = time.perf_counter()

    # 5-Fold grouped CV on train set with best config
    xgb_cv_model = XGBClassifier(
        n_estimators=220,
        tree_method="hist",
        objective="multi:softprob",
        num_class=len(class_names),
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=-1,
        **best_xgb_cfg,
    )
    xgb_cv_scores = cross_val_score(
        xgb_cv_model, X_tr_tab, y_tr, groups=g_tr, cv=skf5, scoring="accuracy", n_jobs=1
    )
    timings["xgb_cross_validation"] = time.perf_counter() - stage
    stage = time.perf_counter()

    # Final production XGBoost fit with early stopping + full learning curve tracking
    xgb_final = XGBClassifier(
        n_estimators=900,
        tree_method="hist",
        objective="multi:softprob",
        num_class=len(class_names),
        eval_metric="mlogloss",
        early_stopping_rounds=25,
        random_state=SEED,
        n_jobs=-1,
        **best_xgb_cfg,
    )
    xgb_final.fit(
        X_tr_tab,
        y_tr,
        eval_set=[(X_tr_tab, y_tr), (X_va_tab, y_va)],
        verbose=False,
    )
    timings["xgb_final_fit"] = time.perf_counter() - stage
    xgb_train_time = time.perf_counter() - t0
    val_f1["XGBoost"] = f1_score(y_va, xgb_final.predict(X_va_tab), average="macro")
    xgb_evals = xgb_final.evals_result()

    t_inf = time.perf_counter()
    xgb_probs = xgb_final.predict_proba(X_te_tab)
    xgb_latency_ms = ((time.perf_counter() - t_inf) / len(X_te_tab)) * 1000.0

    joblib.dump(xgb_final, artifacts_dir / "xgb_model.joblib")
    models_metrics["XGBoost"] = evaluate_predictions(
        y_te,
        xgb_probs,
        class_names,
        xgb_train_time,
        xgb_latency_ms,
        float(xgb_cv_scores.mean()),
        float(xgb_cv_scores.std()),
        {**best_xgb_cfg, "best_iteration": int(xgb_final.best_iteration)},
    )
    print(
        f"   [XGBoost] Test Acc={models_metrics['XGBoost']['accuracy']*100:.2f}% | "
        f"F1={models_metrics['XGBoost']['f1_macro']*100:.2f}% | "
        f"5-Fold CV={xgb_cv_scores.mean()*100:.2f}% ± {xgb_cv_scores.std()*100:.2f}%"
    )

    # Feature importance summary
    importances = xgb_final.feature_importances_
    top_idx = np.argsort(importances)[::-1][:20]
    botanical_start = 576
    top_20_feats = [
        {
            "feature": feature_names[i],
            "importance": round(float(importances[i]), 5),
            "group": "Botanical" if i >= botanical_start else "Deep Visual",
        }
        for i in top_idx
    ]
    deep_imp_share = float(importances[:botanical_start].sum())
    bot_imp_share = float(importances[botanical_start:].sum())

    # ------------------------------------------------------------------
    # 2. Spatial BiGRU + Attention RNN (PyTorch)
    # ------------------------------------------------------------------
    print("\n[2/4] Training Spatial BiGRU + Attention RNN (PyTorch)...")
    t0 = time.perf_counter()

    # 3-Fold grouped CV: same epoch count, scored on the final-epoch weights
    skf3 = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    rnn_cv_accs = []
    for fold, (f_tr, f_va) in enumerate(skf3.split(X_tr_seq, y_tr, groups=g_tr), start=1):
        print(f"[RNN BiGRU] CV fold {fold}/3")
        m_cv, _, norm_cv = train_spatial_rnn(
            X_tr_seq[f_tr],
            y_tr[f_tr],
            X_tr_seq[f_va],
            y_tr[f_va],
            num_classes=len(class_names),
            epochs=RNN_EPOCHS,
            seed=SEED + fold,
            restore_best=False,
            log_every=25,
        )
        p_cv = predict_proba_rnn(m_cv, X_tr_seq[f_va], norm_cv)
        rnn_cv_accs.append(accuracy_score(y_tr[f_va], np.argmax(p_cv, axis=1)))
    timings["rnn_cross_validation"] = time.perf_counter() - t0

    # Final fit: all 50 epochs, every epoch logged
    stage = time.perf_counter()
    rnn_model, rnn_history, rnn_norm = train_spatial_rnn(
        X_tr_seq,
        y_tr,
        X_va_seq,
        y_va,
        num_classes=len(class_names),
        epochs=RNN_EPOCHS,
        batch_size=64,
        lr=1.2e-3,
        weight_decay=1e-2,
        seed=SEED,
        log_every=1,
    )
    timings["rnn_final_fit"] = time.perf_counter() - stage
    rnn_train_time = time.perf_counter() - t0
    val_f1["RNN (BiGRU)"] = f1_score(
        y_va, predict_proba_rnn(rnn_model, X_va_seq, rnn_norm).argmax(1), average="macro"
    )

    t_inf = time.perf_counter()
    rnn_probs = predict_proba_rnn(rnn_model, X_te_seq, rnn_norm)
    rnn_latency_ms = ((time.perf_counter() - t_inf) / len(X_te_seq)) * 1000.0

    torch.save(
        {
            "state_dict": rnn_model.state_dict(),
            "input_dim": int(X_tr_seq.shape[-1]),
            "num_classes": len(class_names),
            "classes": class_names,
        },
        artifacts_dir / "rnn_model.pt",
    )
    np.savez(artifacts_dir / "rnn_norm.npz", mean=rnn_norm["mean"], std=rnn_norm["std"])

    models_metrics["RNN (BiGRU)"] = evaluate_predictions(
        y_te,
        rnn_probs,
        class_names,
        rnn_train_time,
        rnn_latency_ms,
        float(np.mean(rnn_cv_accs)),
        float(np.std(rnn_cv_accs)),
        {
            "architecture": "2-Layer BiGRU + Additive Attention",
            "hidden_size": 160,
            "seq_len": 14,
            "optimizer": "AdamW + CosineAnnealingLR",
            "epochs_run": len(rnn_history["train_loss"]),
            "best_epoch": rnn_history["best_epoch"],
        },
    )
    print(
        f"   [RNN BiGRU] Test Acc={models_metrics['RNN (BiGRU)']['accuracy']*100:.2f}% | "
        f"F1={models_metrics['RNN (BiGRU)']['f1_macro']*100:.2f}% | "
        f"3-Fold CV={np.mean(rnn_cv_accs)*100:.2f}% ± {np.std(rnn_cv_accs)*100:.2f}%"
    )

    # ------------------------------------------------------------------
    # 3. K-Nearest Neighbors (Scaler + PCA + GridSearchCV)
    # ------------------------------------------------------------------
    print("\n[3/4] Training & Tuning K-Nearest Neighbors (KNN)...")
    t0 = time.perf_counter()
    knn_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=128, random_state=SEED)),
            ("knn", KNeighborsClassifier()),
        ]
    )
    knn_grid = GridSearchCV(
        knn_pipe,
        param_grid={
            "knn__n_neighbors": [3, 5, 7, 11],
            "knn__weights": ["distance", "uniform"],
            "knn__metric": ["cosine", "euclidean"],
        },
        cv=skf5,
        scoring="accuracy",
        n_jobs=-1,
    )
    knn_grid.fit(X_tr_tab, y_tr, groups=g_tr)
    knn_best = knn_grid.best_estimator_
    knn_train_time = time.perf_counter() - t0
    timings["knn_grid_search"] = knn_train_time
    val_f1["KNN"] = f1_score(y_va, knn_best.predict(X_va_tab), average="macro")

    t_inf = time.perf_counter()
    knn_probs = knn_best.predict_proba(X_te_tab)
    knn_latency_ms = ((time.perf_counter() - t_inf) / len(X_te_tab)) * 1000.0

    joblib.dump(knn_best, artifacts_dir / "knn_model.joblib")
    knn_cv_std = float(knn_grid.cv_results_["std_test_score"][knn_grid.best_index_])
    models_metrics["KNN"] = evaluate_predictions(
        y_te,
        knn_probs,
        class_names,
        knn_train_time,
        knn_latency_ms,
        float(knn_grid.best_score_),
        knn_cv_std,
        knn_grid.best_params_,
    )
    print(
        f"   [KNN] Test Acc={models_metrics['KNN']['accuracy']*100:.2f}% | "
        f"F1={models_metrics['KNN']['f1_macro']*100:.2f}% | "
        f"Best Params={knn_grid.best_params_}"
    )

    # ------------------------------------------------------------------
    # 4. Decision Tree (Cost-Complexity Pruned CART + GridSearchCV)
    # ------------------------------------------------------------------
    print("\n[4/4] Training & Tuning Decision Tree Classifier...")
    t0 = time.perf_counter()
    dt_grid = GridSearchCV(
        DecisionTreeClassifier(random_state=SEED),
        param_grid={
            "criterion": ["gini", "entropy"],
            "max_depth": [10, 16, 22, None],
            "min_samples_split": [2, 6, 12],
            "ccp_alpha": [0.0, 0.0005, 0.001],
        },
        cv=skf5,
        scoring="accuracy",
        n_jobs=-1,
    )
    dt_grid.fit(X_tr_tab, y_tr, groups=g_tr)
    dt_best = dt_grid.best_estimator_
    dt_train_time = time.perf_counter() - t0
    timings["decision_tree_grid_search"] = dt_train_time
    val_f1["Decision Tree"] = f1_score(y_va, dt_best.predict(X_va_tab), average="macro")

    t_inf = time.perf_counter()
    dt_probs = dt_best.predict_proba(X_te_tab)
    dt_latency_ms = ((time.perf_counter() - t_inf) / len(X_te_tab)) * 1000.0

    joblib.dump(dt_best, artifacts_dir / "dt_model.joblib")
    dt_cv_std = float(dt_grid.cv_results_["std_test_score"][dt_grid.best_index_])
    models_metrics["Decision Tree"] = evaluate_predictions(
        y_te,
        dt_probs,
        class_names,
        dt_train_time,
        dt_latency_ms,
        float(dt_grid.best_score_),
        dt_cv_std,
        dt_grid.best_params_,
    )
    print(
        f"   [Decision Tree] Test Acc={models_metrics['Decision Tree']['accuracy']*100:.2f}% | "
        f"F1={models_metrics['Decision Tree']['f1_macro']*100:.2f}% | "
        f"Best Params={dt_grid.best_params_}"
    )

    # Single-image latency (models only, excluding shared feature extraction)
    latency_probes = {
        "XGBoost": (xgb_final.predict_proba, X_te_tab),
        "RNN (BiGRU)": (lambda x: predict_proba_rnn(rnn_model, x, rnn_norm), X_te_seq),
        "KNN": (knn_best.predict_proba, X_te_tab),
        "Decision Tree": (dt_best.predict_proba, X_te_tab),
    }
    for name, (predict, X) in latency_probes.items():
        models_metrics[name]["single_latency_ms"] = round(single_latency_ms(predict, X), 3)
        models_metrics[name]["val_f1_macro"] = round(float(val_f1[name]), 4)

    # Audit: same two assigned models on the old RANDOM split, to measure the leak's effect
    print("\n[Audit] Re-fitting XGBoost and RNN on a plain random split for comparison...")
    t0 = time.perf_counter()
    r_tr, r_va, r_te = (random_split == k for k in ("train", "val", "test"))
    r_xgb = XGBClassifier(**xgb_final.get_params())
    r_xgb.fit(X_tab_all[r_tr], y_all[r_tr], eval_set=[(X_tab_all[r_va], y_all[r_va])], verbose=False)
    r_rnn, _, r_norm = train_spatial_rnn(
        X_seq_all[r_tr], y_all[r_tr], X_seq_all[r_va], y_all[r_va],
        num_classes=len(class_names), epochs=RNN_EPOCHS, seed=SEED, log_every=25,
    )
    split_audit = {
        "leaked_test_images_random_split": leaked,
        "test_size": int(r_te.sum()),
        "random_split_accuracy": {
            "XGBoost": round(float(accuracy_score(y_all[r_te], r_xgb.predict(X_tab_all[r_te]))), 4),
            "RNN (BiGRU)": round(float(accuracy_score(
                y_all[r_te], predict_proba_rnn(r_rnn, X_seq_all[r_te], r_norm).argmax(1))), 4),
        },
        "grouped_split_accuracy": {
            k: models_metrics[k]["accuracy"] for k in ("XGBoost", "RNN (BiGRU)")
        },
    }
    timings["random_split_audit"] = time.perf_counter() - t0

    # Assemble master metrics JSON (best model is chosen on validation, never on test)
    dataset_summary = json.loads((artifacts_dir / "dataset_summary.json").read_text())
    best_model_name = max(val_f1, key=val_f1.get)
    timings["total"] = time.perf_counter() - run_start

    master_metrics = {
        "dataset": dataset_summary,
        "best_model": best_model_name,
        "models": models_metrics,
        "split_audit": split_audit,
        "timings_sec": {k: round(v, 1) for k, v in timings.items()},
        "machine": machine_info(),
        "training_curves": {
            "xgboost": {
                "train_mlogloss": [round(float(x), 5) for x in xgb_evals["validation_0"]["mlogloss"]],
                "val_mlogloss": [round(float(x), 5) for x in xgb_evals["validation_1"]["mlogloss"]],
            },
            "rnn": rnn_history,
        },
        "feature_importance": {
            "top_20": top_20_feats,
            "deep_visual_share_pct": round(deep_imp_share * 100.0, 2),
            "botanical_share_pct": round(bot_imp_share * 100.0, 2),
        },
    }

    (artifacts_dir / "metrics.json").write_text(json.dumps(master_metrics, indent=2))
    generate_plots(master_metrics, X_te_tab, y_te, class_names, plots_dir)
    print(f"\n[Pipeline] Complete! Best model: {best_model_name}. Artifacts saved to {artifacts_dir}")
    return master_metrics


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    run_training_pipeline(root)
