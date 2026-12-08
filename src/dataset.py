"""Dataset acquisition, integrity verification, and stratified splitting for MangoLeafBD."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import kagglehub
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

KAGGLE_DATASET_SLUG = "aryashah2k/mango-leaf-disease-dataset"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def download_dataset(data_dir: Path) -> Path:
    """Download the MangoLeafBD dataset from Kaggle and organize into `data_dir/raw`.

    Returns the directory containing class subdirectories.
    """
    raw_dir = data_dir / "raw"
    if raw_dir.exists() and any(raw_dir.iterdir()):
        class_dirs = [p for p in raw_dir.iterdir() if p.is_dir()]
        if len(class_dirs) >= 6:
            return raw_dir

    print(f"[Dataset] Downloading '{KAGGLE_DATASET_SLUG}' from Kaggle via kagglehub...")
    cached_path = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    print(f"[Dataset] Kaggle cache located at: {cached_path}")

    # Locate the folder containing the 8 class subdirectories
    source_root = _find_class_root(cached_path)
    raw_dir.mkdir(parents=True, exist_ok=True)

    for class_folder in sorted(source_root.iterdir()):
        if not class_folder.is_dir():
            continue
        dest_folder = raw_dir / class_folder.name.strip()
        if not dest_folder.exists():
            shutil.copytree(class_folder, dest_folder)

    return raw_dir


def _find_class_root(root: Path) -> Path:
    """Breadth-first search for the directory containing the leaf disease class folders."""
    queue = [root]
    while queue:
        current = queue.pop(0)
        subdirs = sorted(p for p in current.iterdir() if p.is_dir() and not p.name.startswith("."))
        if len(subdirs) >= 6:
            return current
        queue.extend(subdirs)
    raise RuntimeError(f"No directory with class folders found under {root}")


def build_manifest(
    raw_dir: Path,
    artifacts_dir: Path,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, List[str]]:
    """Scan all images, verify readability, and create stratified 70/15/15 splits."""
    records = []
    class_names = sorted(
        [p.name for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
    )
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    corrupted = 0
    for cls_name in class_names:
        cls_dir = raw_dir / cls_name
        for img_path in sorted(cls_dir.rglob("*")):
            if img_path.suffix.lower() not in VALID_EXTENSIONS:
                continue
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
                    mode = im.mode
                records.append(
                    {
                        "filepath": str(img_path.resolve()),
                        "filename": img_path.name,
                        "label_name": cls_name,
                        "label": class_to_idx[cls_name],
                        "width": w,
                        "height": h,
                        "mode": mode,
                    }
                )
            except Exception:
                corrupted += 1

    if corrupted:
        print(f"[Dataset] Skipped {corrupted} unreadable image(s).")

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"No valid images found in {raw_dir}")

    # Stratified 70% train / 15% val / 15% test
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=random_state
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=random_state
    )

    df["split"] = "train"
    df.loc[val_df.index, "split"] = "val"
    df.loc[test_df.index, "split"] = "test"

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(artifacts_dir / "dataset_manifest.csv", index=False)

    summary = {
        "dataset_name": "MangoLeafBD (Mango Leaf Disease Dataset)",
        "kaggle_slug": KAGGLE_DATASET_SLUG,
        "total_images": int(len(df)),
        "num_classes": len(class_names),
        "classes": class_names,
        "split_counts": df["split"].value_counts().to_dict(),
        "class_counts": df["label_name"].value_counts().sort_index().to_dict(),
        "avg_width": float(df["width"].mean()),
        "avg_height": float(df["height"].mean()),
    }
    (artifacts_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    return df, class_names


def export_demo_images(
    df: pd.DataFrame,
    demo_dir: Path,
    samples_per_class: int = 2,
) -> List[Dict[str, str]]:
    """Copy curated unseen test-set images into `demo_dir` for real-time dashboard testing."""
    demo_dir.mkdir(parents=True, exist_ok=True)
    # Old demo files may belong to the training set of a new split, so remove them first.
    for stale in demo_dir.iterdir():
        if stale.suffix.lower() in VALID_EXTENSIONS:
            stale.unlink()
    test_df = df[df["split"] == "test"].copy()

    manifest = []
    for cls_name, group in test_df.groupby("label_name"):
        selected = group.sample(
            n=min(samples_per_class, len(group)), random_state=42
        )
        slug = cls_name.lower().replace(" ", "_")
        for idx, (_, row) in enumerate(selected.iterrows(), start=1):
            src = Path(row["filepath"])
            dst_name = f"{slug}_{idx}{src.suffix.lower()}"
            dst = demo_dir / dst_name
            shutil.copy2(src, dst)
            manifest.append(
                {
                    "id": f"{slug}_{idx}",
                    "filename": dst_name,
                    "true_label": cls_name,
                    "display_name": f"{cls_name} #{idx}",
                }
            )

    (demo_dir / "demo_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
