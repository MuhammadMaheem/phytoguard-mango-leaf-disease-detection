"""Near-duplicate detection and leak-free (source-photo grouped) splitting.

MangoLeafBD contains several images of the same leaf (copies, zooms, rotations and
burst shots). A plain random split puts versions of one leaf in both train and test.
Images are grouped here, and a whole group is always kept on one side of the split.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd

MIN_INLIERS = 30  # ORB keypoints that must agree on one rotate/zoom/shift transform
NEIGHBOURS = 40   # nearest neighbours in feature space that are verified per image


def find_photo_groups(df: pd.DataFrame, features: np.ndarray) -> Tuple[np.ndarray, int]:
    """Return a group id per image; images showing the same photo/leaf share an id.

    `features` (one row per image) only proposes candidates: look-alike rows are checked
    with ORB keypoints, and only a verified match joins two images into one group.
    """
    scaled = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-9)
    unit = scaled / (np.linalg.norm(scaled, axis=1, keepdims=True) + 1e-9)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -1.0)

    paths = df["filepath"].tolist()
    labels = df["label"].to_numpy()
    digests = [hashlib.md5(Path(p).read_bytes()).hexdigest() for p in paths]

    orb = cv2.ORB_create(1500)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    cache: Dict[int, tuple] = {}

    def keypoints(i: int):
        if i not in cache:
            cache[i] = orb.detectAndCompute(cv2.imread(paths[i], cv2.IMREAD_GRAYSCALE), None)
        return cache[i]

    def inliers(i: int, j: int) -> int:
        (k1, d1), (k2, d2) = keypoints(i), keypoints(j)
        if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
            return 0
        good = [
            pair[0]
            for pair in matcher.knnMatch(d1, d2, k=2)
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
        ]
        if len(good) < 12:
            return 0
        src = np.float32([k1[m.queryIdx].pt for m in good])
        dst = np.float32([k2[m.trainIdx].pt for m in good])
        _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
        return 0 if mask is None else int(mask.sum())

    parent = list(range(len(df)))

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    by_digest: Dict[str, List[int]] = {}
    for i, digest in enumerate(digests):
        by_digest.setdefault(digest, []).append(i)

    verified = 0
    for i in range(len(df)):
        candidates = set(np.argsort(similarity[i])[::-1][:NEIGHBOURS].tolist())
        candidates.update(by_digest[digests[i]])
        for j in sorted(candidates):
            if j == i or labels[i] != labels[j] or root(i) == root(j):
                continue
            if digests[i] == digests[j] or inliers(i, j) >= MIN_INLIERS:
                parent[root(i)] = root(j)
                verified += 1
    return np.array([root(i) for i in range(len(df))]), verified


def grouped_split(labels: np.ndarray, groups: np.ndarray, seed: int = 42) -> np.ndarray:
    """Per-class 70/15/15 split that never separates the members of a group."""
    rng = np.random.default_rng(seed)
    split = np.full(len(labels), "train", dtype=object)
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        ids = rng.permutation(np.unique(groups[idx]))
        target = {"test": round(len(idx) * 0.15), "val": round(len(idx) * 0.15)}
        filled = {"test": 0, "val": 0}
        for gid in ids:
            members = idx[groups[idx] == gid]
            for name in ("test", "val"):
                if filled[name] + len(members) <= target[name]:
                    split[members] = name
                    filled[name] += len(members)
                    break
    return split
