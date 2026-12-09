"""Hand-made image features for leaf photos (no neural network involved).

Every photo becomes one row of numbers. Eight groups of measurements, computed with OpenCV and NumPy only:

  color_hsv     32  hue / saturation / brightness histograms
  color_lab      9  mean, spread and skew of the L, a, b channels
  color_rgb      6  mean and spread of red, green, blue
  vegetation     3  excess-green index (mean, spread) and green-red difference
  spots          5  share of dark, white, brown, yellow and green pixels
  edges          4  Laplacian variance, Sobel mean and spread, Canny edge density
  texture_lbp   10  local binary pattern histogram (fine surface texture)
  layout_grid   27  L, a, b means in a 3 x 3 grid (where on the leaf the colours sit)

kNN and XGBoost both read this one table, so they are compared on identical inputs.
"""

from __future__ import annotations

import os
from multiprocessing import Pool
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.stats import skew

IMG_SIZE = 224

GROUP_SIZES: Dict[str, int] = {
    "color_hsv": 32,
    "color_lab": 9,
    "color_rgb": 6,
    "vegetation": 3,
    "spots": 5,
    "edges": 4,
    "texture_lbp": 10,
    "layout_grid": 27,
}
N_FEATURES = sum(GROUP_SIZES.values())



def _lbp_lookup() -> np.ndarray:
    """Map each 8-bit pattern to one of 10 rotation-invariant 'uniform' classes."""
    table = np.zeros(256, dtype=np.uint8)
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        table[code] = sum(bits) if transitions <= 2 else 9
    return table


_LBP_TABLE = _lbp_lookup()


def get_feature_names() -> List[str]:
    """Names in the same order as the columns produced by `extract_features`."""
    names: List[str] = []
    names += [f"hsv_hue_bin_{i:02d}" for i in range(16)]
    names += [f"hsv_sat_bin_{i:02d}" for i in range(8)]
    names += [f"hsv_val_bin_{i:02d}" for i in range(8)]
    for ch in ("L", "a", "b"):
        names += [f"lab_{ch}_mean", f"lab_{ch}_std", f"lab_{ch}_skew"]
    for ch in ("R", "G", "B"):
        names += [f"rgb_{ch}_mean", f"rgb_{ch}_std"]
    names += ["veg_exg_mean", "veg_exg_std", "veg_ngrdi_mean"]
    names += ["spot_dark_ratio", "spot_white_ratio", "spot_brown_ratio", "spot_yellow_ratio", "spot_green_ratio"]
    names += ["edge_laplacian_var", "edge_sobel_mean", "edge_sobel_std", "edge_canny_density"]
    names += [f"lbp_{i}" for i in range(10)]
    for row in range(3):
        for col in range(3):
            names += [f"grid_r{row}c{col}_{ch}" for ch in ("L", "a", "b")]
    return names


def get_feature_groups() -> List[str]:
    """Group label for every column, in the same order as `get_feature_names`."""
    groups: List[str] = []
    for group, size in GROUP_SIZES.items():
        groups += [group] * size
    return groups


def extract_features(pil_img: Image.Image) -> Tuple[np.ndarray, Dict[str, float]]:
    """Return the feature row for one photo and a few readable measurements for the app."""
    rgb = np.array(pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # colour histograms
    hist = [
        cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel(),
        cv2.calcHist([hsv], [1], None, [8], [0, 256]).ravel(),
        cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel(),
    ]
    color_hsv = np.concatenate([h / (h.sum() + 1e-8) for h in hist])

    # colour moments
    color_lab = []
    for c in range(3):
        v = lab[:, :, c].ravel()
        color_lab += [v.mean(), v.std(), float(skew(v)) if v.std() > 1e-6 else 0.0]
    color_rgb = []
    for c in range(3):
        v = rgb[:, :, c].astype(np.float32).ravel() / 255.0
        color_rgb += [v.mean(), v.std()]

    # vegetation indices
    r, g, b = (rgb[:, :, i].astype(np.float32) / 255.0 for i in range(3))
    exg = 2.0 * g - r - b
    ngrdi = (g - r) / (g + r + 1e-6)
    vegetation = [exg.mean(), exg.std(), ngrdi.mean()]

    # coloured spots
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    dark = float(np.mean(val < 55))
    white = float(np.mean((sat < 45) & (val > 180)))
    brown = float(np.mean((hue >= 5) & (hue < 20) & (sat > 70) & (val > 40)))
    yellow = float(np.mean((hue >= 20) & (hue < 35) & (sat > 70) & (val > 80)))
    green = float(np.mean((hue >= 35) & (hue < 90) & (sat > 40)))
    spots = [dark, white, brown, yellow, green]

    # edges
    sobel = np.hypot(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 1000.0
    canny = float(np.mean(cv2.Canny(gray, 80, 180) > 0))
    edges = [laplacian_var, sobel.mean() / 255.0, sobel.std() / 255.0, canny]

    # local binary patterns: compare each pixel with its 8 neighbours
    centre = gray[1:-1, 1:-1]
    code = np.zeros_like(centre, dtype=np.uint8)
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(shifts):
        neighbour = gray[1 + dy : gray.shape[0] - 1 + dy, 1 + dx : gray.shape[1] - 1 + dx]
        code |= (neighbour >= centre).astype(np.uint8) << bit
    lbp = np.bincount(_LBP_TABLE[code].ravel(), minlength=10).astype(np.float32)
    lbp /= lbp.sum()

    # where on the leaf the colours sit
    step = IMG_SIZE // 3
    grid = [
        lab[y : y + step, x : x + step, c].mean()
        for y in range(0, step * 3, step)
        for x in range(0, step * 3, step)
        for c in range(3)
    ]

    vec = np.concatenate(
        [color_hsv, color_lab, color_rgb, vegetation, spots, edges, lbp, grid]
    ).astype(np.float32)
    assert vec.shape[0] == N_FEATURES

    telemetry = {
        "excess_green_index": round(float(exg.mean()), 4),
        "ngrdi_chlorophyll": round(float(ngrdi.mean()), 4),
        "dark_lesion_pct": round(dark * 100.0, 2),
        "white_mildew_pct": round(white * 100.0, 2),
        "brown_spot_pct": round(brown * 100.0, 2),
        "yellow_pct": round(yellow * 100.0, 2),
        "edge_density_pct": round(canny * 100.0, 2),
        "texture_sharpness": round(laplacian_var, 4),
    }
    return vec, telemetry


def _extract_path(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return extract_features(im)[0]


def extract_batch_paths(filepaths: List[str], workers: int = 0) -> np.ndarray:
    """Feature matrix (N, N_FEATURES) for a list of image files, using all CPU cores."""
    with Pool(workers or os.cpu_count() or 1) as pool:
        rows = pool.map(_extract_path, filepaths, chunksize=32)
    return np.stack(rows).astype(np.float32)
