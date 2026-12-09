"""Training, tuning and benchmarking for the two assigned models: kNN and XGBoost.

Both models read the same 96 hand-made colour and texture numbers per photo (see src/features.py);
no neural network is involved anywhere.

  1. XGBoost: gradient-boosted decision trees, tuned on the validation split, early stopping.
  2. kNN: k-nearest neighbours on standardised features. kNN has no training epochs (fitting only stores
     the training photos), so the assignment's "50 epochs" is run as 50 steps, k = 1 ... 50, each one
     scored with grouped cross-validation and on the validation split.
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
import seaborn as sns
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
from xgboost import XGBClassifier

from src.dataset import build_manifest, download_dataset, export_demo_images
from src.dedup import find_photo_groups, grouped_split
from src.features import N_FEATURES, extract_batch_paths, get_feature_groups, get_feature_names

SEED = 42
KNN_STEPS = 50  # assignment minimum: kNN is stepped through k = 1 ... 50
MODEL_ORDER = ["XGBoost", "kNN"]
PALETTE = {"XGBoost": "#10b981", "kNN": "#f59e0b"}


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
    """Compute a complete evaluation suite for a multi-class classifier."""
    y_pred = np.argmax(y_prob, axis=1)
    y_prob_clipped = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    y_prob_clipped /= y_prob_clipped.sum(axis=1, keepdims=True)

    num_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
    roc_auc = float(roc_auc_score(y_true_bin, y_prob_clipped, average="macro", multi_class="ovr"))

    # micro-averaged ROC curve, thinned to <= 80 points to keep the JSON small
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

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc_macro": round(roc_auc, 4),
        "log_loss": round(float(log_loss(y_true, y_prob_clipped)), 4),
        "cv_accuracy_mean": round(float(cv_mean), 4),
        "cv_accuracy_std": round(float(cv_std), 4),
        "train_time_sec": round(float(train_time_sec), 2),
        "inference_latency_ms": round(float(latency_ms), 3),
        "best_params": best_params,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        },
    }


def generate_plots(
    metrics: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    plots_dir: Path,
) -> None:
    """Save the evaluation figures used by the dashboard, notebook, report and slides."""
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

    # 1. Model comparison bar chart
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=160)
    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_macro"]
    metric_labels = ["Accuracy", "Precision", "Recall", "Macro F1", "ROC-AUC"]
    x = np.arange(len(metric_keys))
    width = 0.34
    for idx, m_name in enumerate(MODEL_ORDER):
        vals = [metrics["models"][m_name][k] * 100 for k in metric_keys]
        bars = ax.bar(x + (idx - 0.5) * width, vals, width, label=m_name, color=PALETTE[m_name], alpha=0.92)
        for b in bars:
            ax.annotate(
                f"{b.get_height():.1f}%",
                xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#e2efe8",
            )
    ax.set_ylabel("Score (%)")
    ax.set_title("MangoLeafBD test set: XGBoost vs kNN", pad=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(plots_dir / "model_comparison.png")
    plt.close(fig)

    # 2. Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), dpi=150)
    short_names = [c.replace(" ", "\n") for c in class_names]
    for ax, m_name in zip(axes, MODEL_ORDER):
        sns.heatmap(
            np.array(metrics["models"][m_name]["confusion_matrix"]),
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
        ax.set_title(f"{m_name}  (test accuracy {metrics['models'][m_name]['accuracy'] * 100:.2f}%)", fontweight="bold", pad=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout(pad=2.0)
    fig.savefig(plots_dir / "confusion_matrices.png")
    plt.close(fig)

    # 3. Training curves: XGBoost boosting rounds, kNN steps k = 1 ... 50
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
    xgb_hist = metrics["training_curves"]["xgboost"]
    rounds = list(range(1, len(xgb_hist["train_mlogloss"]) + 1))
    axes[0].plot(rounds, xgb_hist["train_mlogloss"], label="Train log loss", color="#10b981", lw=2)
    axes[0].plot(rounds, xgb_hist["val_mlogloss"], label="Validation log loss", color="#38bdf8", lw=2)
    axes[0].set_title("XGBoost: log loss per boosting round", fontweight="bold")
    axes[0].set_xlabel("Boosting round")
    axes[0].set_ylabel("Multi-class log loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False)

    sweep = metrics["training_curves"]["knn"]
    axes[1].plot(sweep["k"], [a * 100 for a in sweep["cv_acc"]], label="Cross-validation accuracy", color="#f59e0b", lw=2)
    axes[1].plot(sweep["k"], [a * 100 for a in sweep["val_acc"]], label="Validation accuracy", color="#38bdf8", lw=2)
    best_k = sweep["best_k"]
    axes[1].axvline(best_k, color="#e2efe8", ls=":", lw=1.2)
    axes[1].annotate(f"chosen k = {best_k}", xy=(best_k, axes[1].get_ylim()[0]), xytext=(4, 8),
                     textcoords="offset points", fontsize=9)
    axes[1].set_title("kNN: accuracy at each of the 50 steps (k = 1 ... 50)", fontweight="bold")
    axes[1].set_xlabel("Step = number of neighbours k")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(plots_dir / "training_curves.png")
    plt.close(fig)

    # 4. Feature importance, top 20, coloured by feature group
    top_feats = metrics["feature_importance"]["top_20"]
    group_names = sorted({f["group"] for f in top_feats})
    cmap = plt.get_cmap("tab10")
    group_color = {g: cmap(i) for i, g in enumerate(group_names)}
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=160)
    ax.barh([f["feature"] for f in top_feats][::-1], [f["importance"] for f in top_feats][::-1],
            color=[group_color[f["group"]] for f in top_feats][::-1], alpha=0.92)
    ax.set_title("XGBoost: 20 most useful features", fontweight="bold")
    ax.set_xlabel("Share of total gain")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=group_color[g]) for g in group_names],
              labels=group_names, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(plots_dir / "feature_importance.png")
    plt.close(fig)

    # 5. Micro-averaged ROC curves
    fig, ax = plt.subplots(figsize=(8, 6), dpi=160)
    for m_name in MODEL_ORDER:
        rc = metrics["models"][m_name]["roc_curve"]
        auc_v = metrics["models"][m_name]["roc_auc_macro"]
        ax.plot(rc["fpr"], rc["tpr"], label=f"{m_name} (macro AUC = {auc_v:.4f})", color=PALETTE[m_name], lw=2.2)
    ax.plot([0, 1], [0, 1], "w--", alpha=0.4, lw=1.2)
    ax.set_title("ROC curves, MangoLeafBD test set", fontweight="bold")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(plots_dir / "roc_curves.png")
    plt.close(fig)

    # 6. Feature space: 2D PCA of the test leaves
    pca_2d = PCA(n_components=2, random_state=SEED)
    coords = pca_2d.fit_transform(StandardScaler().fit_transform(X_test))
    fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=160)
    cmap = plt.get_cmap("tab10")
    for cls_idx, cls_name in enumerate(class_names):
        mask = y_test == cls_idx
        ax.scatter(coords[mask, 0], coords[mask, 1], label=cls_name, s=28, alpha=0.82,
                   color=cmap(cls_idx), edgecolors="none")
    ax.set_title(f"2D PCA of the {N_FEATURES} hand-made features (test set)", fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1] * 100:.1f}% variance)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(frameon=False, ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(plots_dir / "embedding_pca.png")
    plt.close(fig)


def make_xgb(num_classes: int, cfg: Dict[str, Any], **extra: Any) -> XGBClassifier:
    return XGBClassifier(
        tree_method="hist",
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=-1,
        **cfg,
        **extra,
    )


def make_knn(k: int = 5, weights: str = "distance", metric: str = "euclidean") -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric)),
        ]
    )


def run_training_pipeline(project_root: Path) -> Dict[str, Any]:
    """Run the whole pipeline: data, features, leak-free split, both models, evaluation, figures."""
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

    # Features (cached on disk)
    feat_cache = artifacts_dir / "extracted_features.npz"
    t0 = time.perf_counter()
    if feat_cache.exists() and np.load(feat_cache).get("X", np.empty((0, 0))).shape == (len(df), N_FEATURES):
        print("[Pipeline] Loading cached features...")
        X_all = np.load(feat_cache)["X"]
    else:
        print(f"[Pipeline] Extracting {N_FEATURES} hand-made features per image...")
        X_all = extract_batch_paths(df["filepath"].tolist())
        np.savez_compressed(feat_cache, X=X_all)
        timings["feature_extraction"] = time.perf_counter() - t0
    y_all = df["label"].to_numpy(dtype=np.int64)

    # Leak-free split: every image of one source photo stays on the same side.
    print("[Pipeline] Grouping near-duplicate photos for a leak-free split...")
    t0 = time.perf_counter()
    groups, _ = find_photo_groups(df, X_all)
    df["group"] = groups
    df["split"] = grouped_split(y_all, groups, seed=SEED)
    df.to_csv(artifacts_dir / "dataset_manifest.csv", index=False)
    timings["duplicate_grouping"] = time.perf_counter() - t0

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
    tr, va, te = (splits == "train"), (splits == "val"), (splits == "test")
    X_tr, y_tr, g_tr = X_all[tr], y_all[tr], groups[tr]
    X_va, y_va = X_all[va], y_all[va]
    X_te, y_te = X_all[te], y_all[te]

    feature_names = get_feature_names()
    feature_groups = get_feature_groups()
    (artifacts_dir / "feature_names.json").write_text(json.dumps(feature_names, indent=2))

    skf5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    val_f1: Dict[str, float] = {}
    models_metrics: Dict[str, Any] = {}
    num_classes = len(class_names)

    # ------------------------------------------------------------------
    # 1. XGBoost
    # ------------------------------------------------------------------
    print("\n[1/2] Training and tuning XGBoost...")
    t0 = time.perf_counter()
    stage = t0
    xgb_candidates = [
        {"max_depth": 4, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.50, "reg_lambda": 2.0, "reg_alpha": 0.2},
        {"max_depth": 5, "learning_rate": 0.06, "subsample": 0.85, "colsample_bytree": 0.40, "reg_lambda": 2.5, "reg_alpha": 0.3},
        {"max_depth": 6, "learning_rate": 0.05, "subsample": 0.80, "colsample_bytree": 0.35, "reg_lambda": 3.0, "reg_alpha": 0.5},
    ]
    best_xgb_cfg, best_xgb_val_acc = xgb_candidates[0], -1.0
    for cfg in xgb_candidates:
        probe = make_xgb(num_classes, cfg, n_estimators=220, early_stopping_rounds=20)
        probe.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        val_acc = accuracy_score(y_va, probe.predict(X_va))
        print(f"   candidate {cfg} -> val_acc={val_acc:.4f}")
        if val_acc > best_xgb_val_acc:
            best_xgb_val_acc, best_xgb_cfg = val_acc, cfg
    timings["xgb_tuning"] = time.perf_counter() - stage
    stage = time.perf_counter()

    xgb_cv_scores = cross_val_score(
        make_xgb(num_classes, best_xgb_cfg, n_estimators=220),
        X_tr, y_tr, groups=g_tr, cv=skf5, scoring="accuracy", n_jobs=1,
    )
    timings["xgb_cross_validation"] = time.perf_counter() - stage
    stage = time.perf_counter()

    xgb_final = make_xgb(num_classes, best_xgb_cfg, n_estimators=900, early_stopping_rounds=25)
    xgb_final.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=False)
    timings["xgb_final_fit"] = time.perf_counter() - stage
    xgb_train_time = time.perf_counter() - t0
    val_f1["XGBoost"] = f1_score(y_va, xgb_final.predict(X_va), average="macro")
    xgb_evals = xgb_final.evals_result()

    t_inf = time.perf_counter()
    xgb_probs = xgb_final.predict_proba(X_te)
    xgb_latency_ms = ((time.perf_counter() - t_inf) / len(X_te)) * 1000.0
    joblib.dump(xgb_final, artifacts_dir / "xgb_model.joblib")
    models_metrics["XGBoost"] = evaluate_predictions(
        y_te, xgb_probs, class_names, xgb_train_time, xgb_latency_ms,
        float(xgb_cv_scores.mean()), float(xgb_cv_scores.std()),
        {**best_xgb_cfg, "best_iteration": int(xgb_final.best_iteration)},
    )
    print(
        f"   [XGBoost] test acc={models_metrics['XGBoost']['accuracy'] * 100:.2f}% | "
        f"F1={models_metrics['XGBoost']['f1_macro'] * 100:.2f}% | "
        f"5-fold CV={xgb_cv_scores.mean() * 100:.2f}% +/- {xgb_cv_scores.std() * 100:.2f}%"
    )

    importances = xgb_final.feature_importances_
    top_idx = np.argsort(importances)[::-1][:20]
    top_20_feats = [
        {"feature": feature_names[i], "group": feature_groups[i], "importance": round(float(importances[i]), 5)}
        for i in top_idx
    ]
    group_share = {
        g: round(float(sum(importances[i] for i, gi in enumerate(feature_groups) if gi == g)) * 100.0, 2)
        for g in dict.fromkeys(feature_groups)
    }

    # ------------------------------------------------------------------
    # 2. kNN: choose weights/metric/k by grouped CV, then step through k = 1 ... 50
    # ------------------------------------------------------------------
    print("\n[2/2] Training and tuning kNN...")
    t0 = time.perf_counter()
    knn_grid = GridSearchCV(
        make_knn(),
        param_grid={
            "knn__n_neighbors": list(range(1, KNN_STEPS + 1)),
            "knn__weights": ["uniform", "distance"],
            "knn__metric": ["euclidean", "manhattan", "cosine"],
        },
        cv=skf5,
        scoring="accuracy",
        n_jobs=-1,
    )
    knn_grid.fit(X_tr, y_tr, groups=g_tr)
    knn_best = knn_grid.best_estimator_
    knn_train_time = time.perf_counter() - t0
    timings["knn_grid_search"] = knn_train_time
    best_weights = knn_grid.best_params_["knn__weights"]
    best_metric = knn_grid.best_params_["knn__metric"]
    best_k = int(knn_grid.best_params_["knn__n_neighbors"])
    val_f1["kNN"] = f1_score(y_va, knn_best.predict(X_va), average="macro")

    # The 50 "epochs": step k from 1 to 50 with the chosen weights/metric.
    t0 = time.perf_counter()
    sweep: Dict[str, Any] = {"k": [], "cv_acc": [], "cv_std": [], "val_acc": [], "val_f1": [], "step_sec": []}
    for k in range(1, KNN_STEPS + 1):
        step_start = time.perf_counter()
        step_model = make_knn(k, best_weights, best_metric)
        scores = cross_val_score(step_model, X_tr, y_tr, groups=g_tr, cv=skf5, scoring="accuracy", n_jobs=1)
        step_model.fit(X_tr, y_tr)
        val_pred = step_model.predict(X_va)
        sweep["k"].append(k)
        sweep["cv_acc"].append(round(float(scores.mean()), 4))
        sweep["cv_std"].append(round(float(scores.std()), 4))
        sweep["val_acc"].append(round(float(accuracy_score(y_va, val_pred)), 4))
        sweep["val_f1"].append(round(float(f1_score(y_va, val_pred, average="macro")), 4))
        sweep["step_sec"].append(round(time.perf_counter() - step_start, 3))
        if k % 10 == 0 or k == 1:
            print(f"   step {k:2d}/{KNN_STEPS}: CV acc={sweep['cv_acc'][-1]:.4f} | val acc={sweep['val_acc'][-1]:.4f}")
    timings["knn_sweep"] = time.perf_counter() - t0
    sweep["best_k"] = best_k
    sweep["weights"] = best_weights
    sweep["metric"] = best_metric

    t_inf = time.perf_counter()
    knn_probs = knn_best.predict_proba(X_te)
    knn_latency_ms = ((time.perf_counter() - t_inf) / len(X_te)) * 1000.0
    joblib.dump(knn_best, artifacts_dir / "knn_model.joblib")
    np.save(artifacts_dir / "knn_train_labels.npy", y_tr)  # lets the app name each neighbour's class
    models_metrics["kNN"] = evaluate_predictions(
        y_te, knn_probs, class_names, knn_train_time, knn_latency_ms,
        float(knn_grid.best_score_),
        float(knn_grid.cv_results_["std_test_score"][knn_grid.best_index_]),
        {"k": best_k, "weights": best_weights, "metric": best_metric, "scaler": "StandardScaler", "steps_run": KNN_STEPS},
    )
    print(
        f"   [kNN] test acc={models_metrics['kNN']['accuracy'] * 100:.2f}% | "
        f"F1={models_metrics['kNN']['f1_macro'] * 100:.2f}% | k={best_k}, {best_weights}, {best_metric}"
    )

    # Single-photo latency (models only, feature extraction excluded)
    for name, predict in {"XGBoost": xgb_final.predict_proba, "kNN": knn_best.predict_proba}.items():
        models_metrics[name]["single_latency_ms"] = round(single_latency_ms(predict, X_te), 3)
        models_metrics[name]["val_f1_macro"] = round(float(val_f1[name]), 4)

    # Audit: the same two models on the old RANDOM split, to measure what the leak was worth
    print("\n[Audit] Re-fitting both models on a plain random split...")
    t0 = time.perf_counter()
    r_tr, r_va, r_te = (random_split == k for k in ("train", "val", "test"))
    r_xgb = XGBClassifier(**xgb_final.get_params())
    r_xgb.fit(X_all[r_tr], y_all[r_tr], eval_set=[(X_all[r_va], y_all[r_va])], verbose=False)
    r_knn = make_knn(best_k, best_weights, best_metric).fit(X_all[r_tr], y_all[r_tr])
    split_audit = {
        "leaked_test_images_random_split": leaked,
        "test_size": int(r_te.sum()),
        "random_split_accuracy": {
            "XGBoost": round(float(accuracy_score(y_all[r_te], r_xgb.predict(X_all[r_te]))), 4),
            "kNN": round(float(accuracy_score(y_all[r_te], r_knn.predict(X_all[r_te]))), 4),
        },
        "grouped_split_accuracy": {k: models_metrics[k]["accuracy"] for k in MODEL_ORDER},
    }
    timings["random_split_audit"] = time.perf_counter() - t0

    # Master metrics (the best model is chosen on validation, never on test)
    best_model_name = max(val_f1, key=val_f1.get)
    timings["total"] = time.perf_counter() - run_start
    master_metrics = {
        "dataset": json.loads(summary_path.read_text()),
        "best_model": best_model_name,
        "models": models_metrics,
        "split_audit": split_audit,
        "timings_sec": {k: round(v, 1) for k, v in timings.items()},
        "machine": machine_info(),
        "features": {"count": N_FEATURES, "groups": {g: feature_groups.count(g) for g in dict.fromkeys(feature_groups)}},
        "training_curves": {
            "xgboost": {
                "train_mlogloss": [round(float(x), 5) for x in xgb_evals["validation_0"]["mlogloss"]],
                "val_mlogloss": [round(float(x), 5) for x in xgb_evals["validation_1"]["mlogloss"]],
            },
            "knn": sweep,
        },
        "feature_importance": {"top_20": top_20_feats, "group_share_pct": group_share},
    }
    (artifacts_dir / "metrics.json").write_text(json.dumps(master_metrics, indent=2))
    generate_plots(master_metrics, X_te, y_te, class_names, plots_dir)
    print(f"\n[Pipeline] Done. Best model on validation: {best_model_name}. Artifacts saved to {artifacts_dir}")
    return master_metrics


if __name__ == "__main__":
    run_training_pipeline(Path(__file__).resolve().parent.parent)
