"""Build a self-contained notebook that trains everything from scratch (runs on Kaggle too).

The notebook writes the exact `src/` modules of this project to disk and then runs them,
so the code you submit and the code you demo cannot drift apart.

    python scripts/build_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
MODULES = ["__init__", "dataset", "dedup", "features", "disease_info", "inference", "train_pipeline"]

INTRO = """# Mango Leaf Disease Classification: kNN vs XGBoost
**Machine Learning Theory, Assignment 3**

Dataset: [MangoLeafBD](https://www.kaggle.com/datasets/aryashah2k/mango-leaf-disease-dataset), 4,000 images, 8 classes.

* Both models read the same **96 hand-made colour and texture numbers** per photo (OpenCV and NumPy, no neural network).
* **kNN**: k-nearest neighbours. kNN has no training epochs, so it is run for **50 steps, k = 1 to 50**; every step is scored by cross-validation and on the validation set.
* **XGBoost**: gradient-boosted trees, tuned on the validation set.

The split is **grouped by source photo**, so copies, zooms and rotations of one leaf never
appear in both training and test.

**On Kaggle:** turn **Internet ON** (Settings) so the dataset can be downloaded, then *Run All*."""


def main() -> None:
    nb = nbf.v4.new_notebook()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [md(INTRO), md("## 1. Project code\nEach cell below saves one module."), code("!mkdir -p src")]
    for name in MODULES:
        source = (ROOT / "src" / f"{name}.py").read_text().rstrip()
        cells.append(code(f"%%writefile src/{name}.py\n{source}"))

    cells += [
        md("## 2. Train\nFeature extraction, leak-free split, XGBoost tuning, the kNN search and its 50 steps "
           "(k = 1 to 50), cross-validation and evaluation. Per-stage times are recorded."),
        code("from pathlib import Path\nfrom src.train_pipeline import run_training_pipeline\n\n"
             "metrics = run_training_pipeline(Path.cwd())"),
        md("## 3. kNN vs XGBoost (held-out test set)"),
        code("import pandas as pd\n\n"
             "keys = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'roc_auc_macro', 'log_loss',\n"
             "        'cv_accuracy_mean', 'train_time_sec', 'single_latency_ms']\n"
             "pd.DataFrame({m: {k: v[k] for k in keys} for m, v in metrics['models'].items()}).T"),
        md("## 4. The kNN 50 steps\nkNN has no epochs. Each step is one value of k."),
        code("sweep = pd.DataFrame({key: metrics['training_curves']['knn'][key]\n"
             "                      for key in ['k', 'cv_acc', 'val_acc', 'val_f1']})\n"
             "print('chosen k:', metrics['training_curves']['knn']['best_k'])\n"
             "sweep.set_index('k')"),
        md("## 5. Training time on this machine"),
        code("print(metrics['machine'])\npd.Series(metrics['timings_sec'], name='seconds').to_frame()"),
        md("## 6. How much did leakage matter?"),
        code("metrics['split_audit']"),
        md("## 7. Curves, confusion matrices and feature importance"),
        code("from IPython.display import Image, display\n\n"
             "for name in ['training_curves', 'model_comparison', 'confusion_matrices', 'roc_curves',\n"
             "             'feature_importance', 'embedding_pca']:\n"
             "    display(Image(f'artifacts/plots/{name}.png', width=950))"),
        md("## 8. Inference on unseen leaves"),
        code("import json\nfrom PIL import Image as PILImage\nfrom src.inference import PlantDiseaseInferenceEngine\n\n"
             "engine = PlantDiseaseInferenceEngine(Path('artifacts'))\n"
             "rows = []\n"
             "for item in json.loads(Path('demo_images/demo_manifest.json').read_text())[::2]:\n"
             "    result = engine.predict_image(PILImage.open(Path('demo_images') / item['filename']))\n"
             "    rows.append({'truth': item['true_label'],\n"
             "                 **{m: r['predicted_class'] for m, r in result['models'].items()}})\n"
             "pd.DataFrame(rows)"),
    ]
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = ROOT / "Plant_Disease_ML_Pipeline.ipynb"
    nbf.write(nb, out)
    print(f"Wrote {out.name} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
