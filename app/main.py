"""FastAPI Backend serving real-time 4-model plant disease inference & interactive dashboard."""

from __future__ import annotations

import io
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.disease_info import DISEASE_METADATA
from src.inference import PlantDiseaseInferenceEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEMO_DIR = PROJECT_ROOT / "demo_images"
EMBEDDINGS_CACHE = ARTIFACTS_DIR / "embeddings.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MODEL_NAMES = ["XGBoost", "RNN (BiGRU)", "KNN", "Decision Tree"]

# One inference at a time: handlers run in a thread pool and share the same models.
inference_lock = threading.Lock()

engine: PlantDiseaseInferenceEngine | None = None
demo_manifest: List[Dict[str, str]] = []
embeddings_payload: Dict[str, Any] = {}


def _build_embeddings_payload(eng: PlantDiseaseInferenceEngine) -> Dict[str, Any]:
    """Precompute 3D PCA projection & model predictions on held-out test set for interactive 2D/3D exploration."""
    feat_path = ARTIFACTS_DIR / "extracted_features.npz"
    manifest_path = ARTIFACTS_DIR / "dataset_manifest.csv"
    if not feat_path.exists() or not manifest_path.exists():
        # A fresh clone has neither (too large to publish); use the saved projection.
        if EMBEDDINGS_CACHE.exists():
            return json.loads(EMBEDDINGS_CACHE.read_text())
        return {"points": [], "explained_variance": [0.0, 0.0, 0.0]}

    df = pd.read_csv(manifest_path)
    npz = np.load(feat_path)
    X_tab = npz["X_tab"]

    tr_mask = (df["split"] == "train").to_numpy()
    te_mask = (df["split"] == "test").to_numpy()

    scaler = StandardScaler().fit(X_tab[tr_mask])
    pca = PCA(n_components=3, random_state=42).fit(scaler.transform(X_tab[tr_mask]))
    coords = pca.transform(scaler.transform(X_tab[te_mask]))

    te_df = df[te_mask].reset_index(drop=True)
    X_te = X_tab[te_mask]
    xgb_preds = eng.xgb_model.predict(X_te)

    # Indices of botanical features inside the 626-d vector:
    # 576 + 32 (HSV) + 9 (LAB) = 617 -> veg_exg_mean, 624 -> lesion_dark_ratio
    points = []
    for idx, row in te_df.iterrows():
        points.append(
            {
                "x": round(float(coords[idx, 0]), 3),
                "y": round(float(coords[idx, 1]), 3),
                "z": round(float(coords[idx, 2]), 3),
                "label": row["label_name"],
                "xgb_pred": eng.class_names[int(xgb_preds[idx])],
                "filename": row["filename"],
                "exg": round(float(X_te[idx, 617]), 3),
                "dark_pct": round(float(X_te[idx, 624] * 100.0), 1),
            }
        )

    return {
        "explained_variance": [
            round(float(v * 100.0), 2) for v in pca.explained_variance_ratio_
        ],
        "total_points": len(points),
        "points": points,
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine, demo_manifest, embeddings_payload
    engine = PlantDiseaseInferenceEngine(ARTIFACTS_DIR)
    manifest_file = DEMO_DIR / "demo_manifest.json"
    if manifest_file.exists():
        demo_manifest = json.loads(manifest_file.read_text())
    embeddings_payload = _build_embeddings_payload(engine)
    yield


app = FastAPI(
    title="PhytoGuard AI — MangoLeafBD Multi-Model Plant Pathology Studio",
    description=(
        "Production-grade real-time plant leaf disease classification comparing "
        "XGBoost, Spatial BiGRU+Attention RNN, KNN, and Pruned Decision Tree."
    ),
    version="3.0.0",
    lifespan=lifespan,
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
DEMO_DIR.mkdir(parents=True, exist_ok=True)
(ARTIFACTS_DIR / "plots").mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/demo", StaticFiles(directory=str(DEMO_DIR)), name="demo")
app.mount("/plots", StaticFiles(directory=str(ARTIFACTS_DIR / "plots")), name="plots")


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found.")
    return FileResponse(
        index_file,
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": "3.0.0",
        "models_loaded": engine is not None,
        "available_models": MODEL_NAMES,
        "demo_images_count": len(demo_manifest),
        "embedding_points": embeddings_payload.get("total_points", 0),
    }


@app.get("/api/metrics")
async def get_metrics() -> JSONResponse:
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")
    return JSONResponse(content=engine.metrics)


@app.get("/api/embeddings")
async def get_embeddings() -> JSONResponse:
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")
    return JSONResponse(content=embeddings_payload)


@app.get("/api/diseases")
async def get_diseases() -> Dict[str, Any]:
    return DISEASE_METADATA


@app.get("/api/demo-images")
async def get_demo_images() -> List[Dict[str, str]]:
    return [
        {**item, "url": f"/demo/{item['filename']}"}
        for item in demo_manifest
    ]


def _read_image(file: UploadFile) -> Image.Image:
    """Validate an upload (size + decodability) and return it as RGB."""
    raw_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB.")
    try:
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="That file is not a readable image.") from exc


def _require_engine() -> PlantDiseaseInferenceEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")
    return engine


# Plain `def` handlers: FastAPI runs them in a thread pool, so CPU-bound
# inference no longer blocks the event loop.
@app.post("/api/predict")
def predict_uploaded_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    eng = _require_engine()
    pil_img = _read_image(file)
    with inference_lock:
        result = eng.predict_image(pil_img)
    result["source"] = {
        "type": "upload",
        "filename": file.filename or "uploaded_leaf.jpg",
        "dimensions": f"{pil_img.width}×{pil_img.height}",
    }
    return result


@app.post("/api/occlusion")
def occlusion(file: UploadFile = File(...), model: str = Form("XGBoost")) -> Dict[str, Any]:
    eng = _require_engine()
    if model not in MODEL_NAMES:
        raise HTTPException(status_code=422, detail="Unknown model name.")
    pil_img = _read_image(file)
    with inference_lock:
        return eng.occlusion_map(pil_img, model)


@app.post("/api/predict-demo/{demo_id}")
def predict_demo_image(demo_id: str) -> Dict[str, Any]:
    eng = _require_engine()
    match = next((item for item in demo_manifest if item["id"] == demo_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail="Unknown demo image.")

    img_path = DEMO_DIR / match["filename"]
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Demo image file missing on disk.")

    with Image.open(img_path) as im:
        pil_img = im.convert("RGB")
    with inference_lock:
        result = eng.predict_image(pil_img)

    result["source"] = {
        "type": "demo",
        "id": demo_id,
        "filename": match["filename"],
        "url": f"/demo/{match['filename']}",
        "ground_truth": match["true_label"],
        "dimensions": f"{pil_img.width}×{pil_img.height}",
    }
    return result
