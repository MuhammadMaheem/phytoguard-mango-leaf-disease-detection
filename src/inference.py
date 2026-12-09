"""Loads the trained XGBoost and kNN models and classifies one leaf photo at a time."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from PIL import Image

from src.disease_info import get_disease_info
from src.features import extract_features

MODEL_NAMES = ["XGBoost", "kNN"]


class PlantDiseaseInferenceEngine:
    """Real-time classification with both assigned models."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        metrics_path = artifacts_dir / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(
                f"Trained artifacts not found at {artifacts_dir}. Run `python -m src.train_pipeline` first."
            )

        self.metrics: Dict[str, Any] = json.loads(metrics_path.read_text())
        self.class_names: List[str] = self.metrics["dataset"]["classes"]
        self.best_model_name: str = self.metrics["best_model"]

        self.xgb_model = joblib.load(artifacts_dir / "xgb_model.joblib")
        self.knn_model = joblib.load(artifacts_dir / "knn_model.joblib")
        # Label of every training photo, so a neighbour index can be turned into a class name.
        self.knn_train_labels = np.load(artifacts_dir / "knn_train_labels.npy")
        self.models = {"XGBoost": self.xgb_model, "kNN": self.knn_model}

    def _format_model_result(self, probs: np.ndarray, latency_ms: float) -> Dict[str, Any]:
        top_idx = int(np.argmax(probs))
        sorted_indices = np.argsort(probs)[::-1]
        return {
            "predicted_class": self.class_names[top_idx],
            "confidence": round(float(probs[top_idx]), 4),
            "latency_ms": round(float(latency_ms), 2),
            "top_3": [
                {"class_name": self.class_names[i], "probability": round(float(probs[i]), 4)}
                for i in sorted_indices[:3]
            ],
            "probabilities": {self.class_names[i]: round(float(probs[i]), 4) for i in sorted_indices},
        }

    def predict_image(self, pil_img: Image.Image) -> Dict[str, Any]:
        """Extract features once, then run both models."""
        t_feat = time.perf_counter()
        features, telemetry = extract_features(pil_img)
        feat_ms = (time.perf_counter() - t_feat) * 1000.0
        X = features.reshape(1, -1)

        predictions: Dict[str, Any] = {}
        for name, model in self.models.items():
            t0 = time.perf_counter()
            probs = model.predict_proba(X)[0]
            predictions[name] = self._format_model_result(probs, (time.perf_counter() - t0) * 1000.0)

        votes = Counter(v["predicted_class"] for v in predictions.values())
        consensus_class, consensus_count = votes.most_common(1)[0]

        # The primary prediction comes from the model that scored best on the validation split.
        primary = self.best_model_name
        return {
            "primary_model": primary,
            "primary_prediction": predictions[primary]["predicted_class"],
            "primary_confidence": predictions[primary]["confidence"],
            "consensus": {
                "class_name": consensus_class,
                "agreement_count": consensus_count,
                "total_models": len(predictions),
                "unanimous": consensus_count == len(predictions),
            },
            "feature_extraction_ms": round(feat_ms, 2),
            "total_inference_ms": round(feat_ms + sum(v["latency_ms"] for v in predictions.values()), 2),
            "botanical_telemetry": telemetry,
            "explain": self.explain(X),
            "disease_info": get_disease_info(predictions[primary]["predicted_class"]),
            "models": predictions,
        }

    # ------------------------------------------------------------------
    # Explanations used by the interactive dashboard
    # ------------------------------------------------------------------
    def explain(self, X: np.ndarray, checkpoints: int = 40) -> Dict[str, Any]:
        """kNN: the neighbours that voted. XGBoost: probabilities as trees are added."""
        scaler, knn = self.knn_model.named_steps["scaler"], self.knn_model.named_steps["knn"]
        distances, indices = knn.kneighbors(scaler.transform(X))
        neighbours = [
            {"class_name": self.class_names[int(self.knn_train_labels[i])], "distance": round(float(d), 3)}
            for d, i in zip(distances[0], indices[0])
        ]
        # Each neighbour's vote counts 1 (uniform) or 1 / distance (distance-weighted).
        weighted = knn.weights == "distance"
        tally: Dict[str, float] = {name: 0.0 for name in self.class_names}
        for n in neighbours:
            tally[n["class_name"]] += 1.0 / max(n["distance"], 1e-9) if weighted else 1.0
        total = sum(tally.values()) or 1.0

        best = getattr(self.xgb_model, "best_iteration", None)
        total_rounds = (best + 1) if best is not None else self.xgb_model.get_booster().num_boosted_rounds()
        rounds = sorted({int(round(v)) for v in np.geomspace(1, total_rounds, checkpoints)})
        staged = [self.xgb_model.predict_proba(X, iteration_range=(0, r))[0] for r in rounds]
        return {
            "knn_k": int(knn.n_neighbors),
            "knn_weights": knn.weights,
            "knn_neighbours": neighbours,
            "knn_votes": {name: round(value / total, 4) for name, value in tally.items()},
            "xgb_rounds": rounds,
            "xgb_staged": [[round(float(p), 4) for p in probs] for probs in staged],
        }

    def occlusion_map(self, pil_img: Image.Image, model_name: str, grid: int = 7) -> Dict[str, Any]:
        """Hide a 3x3-tile patch around each tile; score each tile by how far the predicted class falls."""
        base = pil_img.convert("RGB").resize((224, 224), Image.BILINEAR)
        fill = tuple(int(v) for v in np.asarray(base).reshape(-1, 3).mean(axis=0))
        step = 224 // grid
        variants = [base]
        for row in range(grid):
            for col in range(grid):
                tile = base.copy()
                box = (max(0, (col - 1) * step), max(0, (row - 1) * step),
                       min(224, (col + 2) * step), min(224, (row + 2) * step))
                tile.paste(fill, box)
                variants.append(tile)

        X = np.stack([extract_features(v)[0] for v in variants])
        probs = self.models[model_name].predict_proba(X)
        target = int(np.argmax(probs[0]))
        drops = np.clip(probs[0, target] - probs[1:, target], 0.0, None).reshape(grid, grid)
        return {
            "model": model_name,
            "class_name": self.class_names[target],
            "base_probability": round(float(probs[0, target]), 4),
            "grid": [[round(float(v), 4) for v in row] for row in drops],
            "max_drop": round(float(drops.max()), 4),
        }
