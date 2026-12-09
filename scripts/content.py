"""Facts and comparison sentences shared by the report and the slides.

Every number comes from artifacts/metrics.json, so re-training and re-generating
keeps the documents correct.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
M = json.loads((ROOT / "artifacts" / "metrics.json").read_text())
LINKS = json.loads((ROOT / "links.json").read_text())
FIG = ROOT / "artifacts" / "report_figures"
SHOTS = ROOT / "artifacts" / "screenshots"

KNN, XGB = M["models"]["kNN"], M["models"]["XGBoost"]
DATA, AUDIT, T, MACHINE = M["dataset"], M["split_audit"], M["timings_sec"], M["machine"]
CLASSES = DATA["classes"]
DATASET_URL = "https://www.kaggle.com/datasets/aryashah2k/mango-leaf-disease-dataset"

SWEEP = M["training_curves"]["knn"]
KNN_STEPS = len(SWEEP["k"])
BEST_K = SWEEP["best_k"]
ROUNDS = len(M["training_curves"]["xgboost"]["val_mlogloss"])
N_FEATURES = M["features"]["count"]


def pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def duration(seconds: float) -> str:
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes} min {secs} s" if minutes else f"{secs} s"


def link(key: str) -> tuple[str, bool]:
    """(text, is_real) for a submission link; a loud placeholder when missing."""
    url = LINKS.get(key, "").strip()
    label = {"kaggle": "KAGGLE NOTEBOOK", "notebook": "NOTEBOOK", "code": "CODE"}.get(key, key.upper())
    return (url, True) if url else (f"[ ADD YOUR {label} LINK ]", False)


def authors() -> list[str]:
    """One "Name  ·  ID" line per group member."""
    return [f"{s['name']}  ·  {s['id']}" for s in LINKS["students"]]


def errors(model: dict) -> int:
    cm = model["confusion_matrix"]
    return sum(v for i, row in enumerate(cm) for j, v in enumerate(row) if i != j)


TEST_N = sum(sum(row) for row in XGB["confusion_matrix"])


def winner(key: str, lower_is_better: bool = False) -> str:
    a, b = KNN[key], XGB[key]
    if a == b:
        return "Tie"
    return "kNN" if (a < b) == lower_is_better else "XGBoost"


STAGE_LABELS = {
    "dataset_scan": "Scan the dataset",
    "feature_extraction": "Extract features",
    "duplicate_grouping": "Group duplicate photos",
    "xgb_tuning": "XGBoost tuning",
    "xgb_cross_validation": "XGBoost cross-validation",
    "xgb_final_fit": "XGBoost final training",
    "knn_grid_search": "kNN search over k, weights, metric",
    "knn_sweep": "kNN 50-step curve (k = 1 to 50)",
    "random_split_audit": "Random-split audit",
    "total": "Total",
}


def stage_label(key: str) -> str:
    return STAGE_LABELS.get(key, key.replace("_", " "))


# (label, kNN text, XGBoost text, winner)
COMPARISON = [
    ("Test accuracy", pct(KNN["accuracy"]), pct(XGB["accuracy"]), winner("accuracy")),
    ("Macro precision", pct(KNN["precision_macro"]), pct(XGB["precision_macro"]), winner("precision_macro")),
    ("Macro recall", pct(KNN["recall_macro"]), pct(XGB["recall_macro"]), winner("recall_macro")),
    ("Macro F1", pct(KNN["f1_macro"]), pct(XGB["f1_macro"]), winner("f1_macro")),
    ("ROC-AUC", f"{KNN['roc_auc_macro']:.4f}", f"{XGB['roc_auc_macro']:.4f}", winner("roc_auc_macro")),
    ("Log loss (lower is better)", f"{KNN['log_loss']:.4f}", f"{XGB['log_loss']:.4f}", winner("log_loss", True)),
    ("Cross-validation accuracy",
     f"{pct(KNN['cv_accuracy_mean'])} ± {pct(KNN['cv_accuracy_std'])}",
     f"{pct(XGB['cv_accuracy_mean'])} ± {pct(XGB['cv_accuracy_std'])}", winner("cv_accuracy_mean")),
    ("Test mistakes", f"{errors(KNN)} of {TEST_N}", f"{errors(XGB)} of {TEST_N}",
     "Tie" if errors(KNN) == errors(XGB) else ("kNN" if errors(KNN) < errors(XGB) else "XGBoost")),
    ("Training time (incl. tuning)", duration(KNN["train_time_sec"]), duration(XGB["train_time_sec"]),
     winner("train_time_sec", True)),
    ("Model time per leaf", f"{KNN['single_latency_ms']:.1f} ms", f"{XGB['single_latency_ms']:.1f} ms",
     winner("single_latency_ms", True)),
]


def accuracy_verdict() -> str:
    gap = errors(XGB) - errors(KNN)
    if gap == 0:
        return f"Both models make {errors(KNN)} mistakes on {TEST_N} test leaves: a tie on accuracy."
    better, worse = ("kNN", "XGBoost") if gap > 0 else ("XGBoost", "kNN")
    note = " A gap this small is within chance for one test set." if abs(gap) <= 5 else ""
    return (f"{better} is more accurate: {abs(gap)} fewer mistake{'s' if abs(gap) > 1 else ''} "
            f"than {worse} on {TEST_N} test leaves.{note}")


def audit_sentence() -> str:
    r, g = AUDIT["random_split_accuracy"], AUDIT["grouped_split_accuracy"]
    return (f"On a random split kNN scores {pct(r['kNN'])} and XGBoost {pct(r['XGBoost'])}; "
            f"on the grouped split {pct(g['kNN'])} and {pct(g['XGBoost'])}. "
            "The two test sets contain different images, so small differences are not all due to leakage.")


def knn_k_note() -> str:
    """Plain-language note on what the chosen k means for reading kNN's scores."""
    if BEST_K == 1:
        return (f"The best k was 1: the single most similar training photo decides, with no vote. kNN then gives only "
                f"0 or 1 as probabilities, so its log loss ({KNN['log_loss']:.3f}) and ROC-AUC ({KNN['roc_auc_macro']:.4f}) "
                "are not comparable with XGBoost's, which are computed from smooth probabilities. Accuracy and F1 "
                "are comparable. Accuracy falls steadily as k grows (see the accuracy-against-k curve), which suggests that photos of one "
                "class closely resemble each other, for example in background and lighting; this has not been tested.")
    return f"The best k was {BEST_K}, so each answer is a vote among {BEST_K} neighbours."
