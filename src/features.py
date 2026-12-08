"""Hybrid Deep-Visual + Botanical Handcrafted Feature Extractor for Plant Leaf Images.

Produces:
  1. Tabular feature vector (626-d):
       - 576-d MobileNetV3-Small global visual embedding
       - 50-d domain-specific botanical color, vegetation index, and lesion texture descriptors
  2. Spatial sequence tensor (14 x 576):
       - 7 horizontal scan strips + 7 vertical scan strips from the 7x7 conv feature map,
         designed specifically for Bidirectional GRU/LSTM (Spatial Vision-RNN) processing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.stats import skew
from torchvision import models, transforms

IMG_SIZE = 224
DEEP_DIM = 576
SEQ_LEN = 14  # 7 row scans + 7 column scans


def get_botanical_feature_names() -> List[str]:
    """Return ordered human-readable names for the 50 handcrafted botanical features."""
    names: List[str] = []
    names.extend([f"hsv_hue_bin_{i:02d}" for i in range(16)])
    names.extend([f"hsv_sat_bin_{i:02d}" for i in range(8)])
    names.extend([f"hsv_val_bin_{i:02d}" for i in range(8)])
    for ch in ("L", "a", "b"):
        names.extend([f"lab_{ch}_mean", f"lab_{ch}_std", f"lab_{ch}_skew"])
    names.extend(
        [
            "veg_exg_mean",
            "veg_exg_std",
            "veg_ngrdi_mean",
            "tex_laplacian_var",
            "tex_sobel_mean",
            "tex_sobel_std",
            "tex_canny_density",
            "lesion_dark_ratio",
            "mildew_white_ratio",
        ]
    )
    return names


def get_all_feature_names() -> List[str]:
    """Return all 626 feature names (576 deep + 50 botanical)."""
    deep_names = [f"cnn_feat_{i:03d}" for i in range(DEEP_DIM)]
    return deep_names + get_botanical_feature_names()


def extract_botanical_features(pil_img: Image.Image) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute 50 botanical color, vegetation index, and lesion texture features."""
    rgb = np.array(pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))

    # 1. HSV Color Histograms (32 features)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    h_hist /= h_hist.sum() + 1e-8
    s_hist /= s_hist.sum() + 1e-8
    v_hist /= v_hist.sum() + 1e-8

    # 2. CIELAB Color Moments (9 features)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_feats: List[float] = []
    for c in range(3):
        vals = lab[:, :, c].ravel()
        lab_feats.append(float(np.mean(vals)))
        lab_feats.append(float(np.std(vals)))
        s_val = float(skew(vals)) if np.std(vals) > 1e-6 else 0.0
        lab_feats.append(s_val)

    # 3. Agronomic Vegetation Indices (3 features, stored with the texture block)
    r = rgb[:, :, 0].astype(np.float32) / 255.0
    g = rgb[:, :, 1].astype(np.float32) / 255.0
    b = rgb[:, :, 2].astype(np.float32) / 255.0

    exg = 2.0 * g - r - b  # Excess Green Index
    ngrdi = (g - r) / (g + r + 1e-6)  # Normalized Green-Red Difference Index
    exg_mean = float(np.mean(exg))
    exg_std = float(np.std(exg))
    ngrdi_mean = float(np.mean(ngrdi))

    # 4. Lesion & Leaf Texture Descriptors (6 features)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 1000.0
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.hypot(sobel_x, sobel_y)
    sobel_mean = float(np.mean(sobel_mag)) / 255.0
    sobel_std = float(np.std(sobel_mag)) / 255.0
    canny_density = float(np.mean(cv2.Canny(gray, 80, 180) > 0))

    # Dark necrotic / sooty mould pixel ratio (low V in HSV)
    dark_lesion_ratio = float(np.mean(hsv[:, :, 2] < 55))
    # White powdery mildew pixel ratio (low S, high V in HSV)
    white_mildew_ratio = float(np.mean((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 180)))

    extra = np.array(
        [
            exg_mean,
            exg_std,
            ngrdi_mean,
            laplacian_var,
            sobel_mean,
            sobel_std,
            canny_density,
            dark_lesion_ratio,
            white_mildew_ratio,
        ],
        dtype=np.float32,
    )

    feat_vec = np.concatenate(
        [h_hist, s_hist, v_hist, np.array(lab_feats, dtype=np.float32), extra]
    ).astype(np.float32)

    telemetry = {
        "excess_green_index": round(exg_mean, 4),
        "ngrdi_chlorophyll": round(ngrdi_mean, 4),
        "dark_lesion_pct": round(dark_lesion_ratio * 100.0, 2),
        "white_mildew_pct": round(white_mildew_ratio * 100.0, 2),
        "edge_density_pct": round(canny_density * 100.0, 2),
        "texture_sharpness": round(laplacian_var, 4),
    }
    return feat_vec, telemetry


class HybridLeafFeatureExtractor:
    """Extracts both 626-d tabular embeddings and 14x576 spatial sequences on CPU."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device(device)
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        backbone = models.mobilenet_v3_small(weights=weights)
        self.conv_features = backbone.features.to(self.device).eval()
        for p in self.conv_features.parameters():
            p.requires_grad = False

        self.transform = transforms.Compose(
            [
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    @torch.no_grad()
    def extract_single(
        self, pil_img: Image.Image
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Extract (tabular_626, spatial_seq_14x576, telemetry) for one PIL image."""
        rgb_img = pil_img.convert("RGB")
        botanical_vec, telemetry = extract_botanical_features(rgb_img)

        tensor = self.transform(rgb_img).unsqueeze(0).to(self.device)
        fmap = self.conv_features(tensor)  # [1, 576, 7, 7]

        # Global average pooling -> [576]
        global_emb = fmap.mean(dim=(2, 3)).squeeze(0).cpu().numpy().astype(np.float32)

        # Row-wise scan [7, 576] + Column-wise scan [7, 576] -> [14, 576]
        row_seq = fmap.mean(dim=3).squeeze(0).transpose(0, 1)  # [7, 576]
        col_seq = fmap.mean(dim=2).squeeze(0).transpose(0, 1)  # [7, 576]
        spatial_seq = (
            torch.cat([row_seq, col_seq], dim=0).cpu().numpy().astype(np.float32)
        )

        tabular = np.concatenate([global_emb, botanical_vec]).astype(np.float32)
        return tabular, spatial_seq, telemetry

    @torch.no_grad()
    def extract_batch_paths(
        self, filepaths: List[str], batch_size: int = 64
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch-extract tabular (N, 626) and spatial sequence (N, 14, 576) features."""
        n = len(filepaths)
        bot_dim = len(get_botanical_feature_names())
        tabular_all = np.zeros((n, DEEP_DIM + bot_dim), dtype=np.float32)
        seq_all = np.zeros((n, SEQ_LEN, DEEP_DIM), dtype=np.float32)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_paths = filepaths[start:end]
            tensors = []
            botanical_batch = []

            for fp in batch_paths:
                with Image.open(Path(fp)) as im:
                    rgb = im.convert("RGB")
                    b_vec, _ = extract_botanical_features(rgb)
                    botanical_batch.append(b_vec)
                    tensors.append(self.transform(rgb))

            batch_t = torch.stack(tensors, dim=0).to(self.device)
            fmap = self.conv_features(batch_t)  # [B, 576, 7, 7]

            global_emb = fmap.mean(dim=(2, 3)).cpu().numpy().astype(np.float32)
            row_seq = fmap.mean(dim=3).transpose(1, 2)  # [B, 7, 576]
            col_seq = fmap.mean(dim=2).transpose(1, 2)  # [B, 7, 576]
            spatial_seq = (
                torch.cat([row_seq, col_seq], dim=1).cpu().numpy().astype(np.float32)
            )

            tabular_all[start:end] = np.concatenate(
                [global_emb, np.stack(botanical_batch, axis=0)], axis=1
            )
            seq_all[start:end] = spatial_seq

            if end % 512 == 0 or end == n:
                print(f"[Features] Extracted {end}/{n} images...")

        return tabular_all, seq_all
