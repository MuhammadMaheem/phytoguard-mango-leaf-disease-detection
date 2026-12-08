"""Real-time Multi-Model Plant Disease Inference Engine."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import torch
from PIL import Image

from src.disease_info import get_disease_info
from src.features import HybridLeafFeatureExtractor
from src.rnn_model import SpatialLeafBiGRU, predict_proba_rnn


class PlantDiseaseInferenceEngine:
    """Loads all 4 trained models and performs real-time plant leaf classification."""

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

        # Load hybrid feature extractor
        self.extractor = HybridLeafFeatureExtractor(device="cpu")

        # Load tabular models
        self.xgb_model = joblib.load(artifacts_dir / "xgb_model.joblib")
        self.knn_model = joblib.load(artifacts_dir / "knn_model.joblib")
        self.dt_model = joblib.load(artifacts_dir / "dt_model.joblib")

        # Load PyTorch Spatial BiGRU RNN
        rnn_ckpt = torch.load(artifacts_dir / "rnn_model.pt", map_location="cpu", weights_only=True)
        self.rnn_model = SpatialLeafBiGRU(
            input_dim=int(rnn_ckpt["input_dim"]),
            num_classes=int(rnn_ckpt["num_classes"]),
        )
        self.rnn_model.load_state_dict(rnn_ckpt["state_dict"])
        self.rnn_model.eval()
        norm_npz = np.load(artifacts_dir / "rnn_norm.npz")
        self.rnn_norm = {"mean": norm_npz["mean"], "std": norm_npz["std"]}

    def _format_model_result(
        self, probs: np.ndarray, latency_ms: float
    ) -> Dict[str, Any]:
        top_idx = int(np.argmax(probs))
        sorted_indices = np.argsort(probs)[::-1]
        prob_map = {
            self.class_names[i]: round(float(probs[i]), 4)
            for i in sorted_indices
        }
        top3 = [
            {
                "class_name": self.class_names[i],
                "probability": round(float(probs[i]), 4),
            }
            for i in sorted_indices[:3]
        ]
        return {
            "predicted_class": self.class_names[top_idx],
            "confidence": round(float(probs[top_idx]), 4),
            "latency_ms": round(float(latency_ms), 2),
            "top_3": top3,
            "probabilities": prob_map,
        }

    def predict_image(self, pil_img: Image.Image) -> Dict[str, Any]:
        """Run end-to-end real-time feature extraction and 4-model inference."""
        t_feat = time.perf_counter()
        tabular, spatial_seq, telemetry = self.extractor.extract_single(pil_img)
        feat_ms = (time.perf_counter() - t_feat) * 1000.0

        X_tab = tabular.reshape(1, -1)
        X_seq = spatial_seq.reshape(1, spatial_seq.shape[0], spatial_seq.shape[1])

        predictions: Dict[str, Any] = {}

        # 1. XGBoost
        t0 = time.perf_counter()
        xgb_probs = self.xgb_model.predict_proba(X_tab)[0]
        predictions["XGBoost"] = self._format_model_result(
            xgb_probs, (time.perf_counter() - t0) * 1000.0
        )

        # 2. Spatial BiGRU RNN
        t0 = time.perf_counter()
        rnn_probs = predict_proba_rnn(self.rnn_model, X_seq, self.rnn_norm)[0]
        predictions["RNN (BiGRU)"] = self._format_model_result(
            rnn_probs, (time.perf_counter() - t0) * 1000.0
        )

        # 3. KNN
        t0 = time.perf_counter()
        knn_probs = self.knn_model.predict_proba(X_tab)[0]
        predictions["KNN"] = self._format_model_result(
            knn_probs, (time.perf_counter() - t0) * 1000.0
        )

        # 4. Decision Tree
        t0 = time.perf_counter()
        dt_probs = self.dt_model.predict_proba(X_tab)[0]
        predictions["Decision Tree"] = self._format_model_result(
            dt_probs, (time.perf_counter() - t0) * 1000.0
        )

        # Consensus analysis
        votes = [v["predicted_class"] for v in predictions.values()]
        vote_counts = Counter(votes)
        consensus_class, consensus_count = vote_counts.most_common(1)[0]

        # Primary prediction uses the model that scored best on the validation split
        primary_model = self.best_model_name
        primary_pred = predictions[primary_model]["predicted_class"]
        primary_conf = predictions[primary_model]["confidence"]

        return {
            "primary_model": primary_model,
            "primary_prediction": primary_pred,
            "primary_confidence": primary_conf,
            "consensus": {
                "class_name": consensus_class,
                "agreement_count": consensus_count,
                "total_models": len(predictions),
                "unanimous": consensus_count == len(predictions),
            },
            "feature_extraction_ms": round(feat_ms, 2),
            "total_inference_ms": round(
                feat_ms + sum(v["latency_ms"] for v in predictions.values()), 2
            ),
            "botanical_telemetry": telemetry,
            "explain": self.explain(X_tab, X_seq),
            "disease_info": get_disease_info(primary_pred),
            "models": predictions,
        }

    # ------------------------------------------------------------------
    # Explanations used by the interactive dashboard
    # ------------------------------------------------------------------
    def explain(self, X_tab: np.ndarray, X_seq: np.ndarray, checkpoints: int = 40) -> Dict[str, Any]:
        """RNN attention per scan step and XGBoost probabilities as trees are added."""
        normed = ((X_seq - self.rnn_norm["mean"]) / self.rnn_norm["std"]).astype(np.float32)
        with torch.no_grad():
            _, weights = self.rnn_model.forward_with_attention(torch.from_numpy(normed))

        best = getattr(self.xgb_model, "best_iteration", None)
        total = (best + 1) if best is not None else self.xgb_model.get_booster().num_boosted_rounds()
        rounds = sorted({int(round(v)) for v in np.geomspace(1, total, checkpoints)})
        staged = [self.xgb_model.predict_proba(X_tab, iteration_range=(0, r))[0] for r in rounds]
        return {
            "rnn_attention": [round(float(w), 4) for w in weights[0].tolist()],
            "xgb_rounds": rounds,
            "xgb_staged": [[round(float(p), 4) for p in probs] for probs in staged],
        }

    def occlusion_map(self, pil_img: Image.Image, model_name: str, grid: int = 7) -> Dict[str, Any]:
        """Slide a 3x3-tile patch over the leaf; score each tile by how far the predicted class falls when the patch is centred on it."""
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

        extracted = [self.extractor.extract_single(v) for v in variants]
        X_tab = np.stack([e[0] for e in extracted])
        X_seq = np.stack([e[1] for e in extracted])
        if model_name == "RNN (BiGRU)":
            probs = predict_proba_rnn(self.rnn_model, X_seq, self.rnn_norm)
        else:
            tabular = {"XGBoost": self.xgb_model, "KNN": self.knn_model, "Decision Tree": self.dt_model}
            probs = tabular[model_name].predict_proba(X_tab)

        target = int(np.argmax(probs[0]))
        drops = np.clip(probs[0, target] - probs[1:, target], 0.0, None).reshape(grid, grid)
        return {
            "model": model_name,
            "class_name": self.class_names[target],
            "base_probability": round(float(probs[0, target]), 4),
            "grid": [[round(float(v), 4) for v in row] for row in drops],
            "max_drop": round(float(drops.max()), 4),
        }
