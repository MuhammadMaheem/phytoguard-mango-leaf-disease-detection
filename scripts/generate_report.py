"""Assignment 3 comparison report (.docx). Prose lives here; render_docx.js writes the file."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import content as c

OUT = c.ROOT / "Assignment3_Comparison_Report.docx"
blocks: list[dict] = []


def h(text, level=1):
    blocks.append({"type": "h", "level": level, "text": text})


def p(text):
    blocks.append({"type": "p", "text": text})


def bullets(*items):
    blocks.append({"type": "bullets", "items": list(items)})


def table(rows, widths):
    blocks.append({"type": "table", "rows": [[str(x) for x in r] for r in rows], "widths": widths})


def image(path: Path, caption: str, width: int = 620):
    if path.exists():
        blocks.append({"type": "image", "path": str(path), "caption": caption, "width": width})


def links_block():
    for label, (text, real) in (
        ("Kaggle notebook", c.link("kaggle")),
        ("Notebook (GitHub)", c.link("notebook")),
        ("Code", c.link("code")),
        ("Dataset", (c.DATASET_URL, True)),
    ):
        blocks.append({"type": "link", "label": label, "url": text if real else "", "text": text})


def build() -> None:
    d, a = c.DATA, c.AUDIT
    split = d["split_counts"]
    blocks.append({"type": "title", "text": "kNN vs XGBoost for Mango Leaf Disease Classification",
                   "sub": f"{c.LINKS['course']} · Assignment No. 3",
                   "by": c.authors()})
    links_block()

    h("1. Problem and summary")
    h("1.1 The problem", 2)
    p("Diseases and pests of mango leaves reduce fruit quality and yield. A farmer who can tell early which problem "
      "a leaf shows can treat the right one before it spreads. Looking at a leaf and naming its condition is a "
      "supervised multi-class classification task. Supervised means every training photo comes with its correct label. "
      "Classification means the answer is a category, not a number; predicting a number, such as the area of a leaf, would be "
      "regression. The input is one photograph of a leaf, the output is one of "
      f"{d['num_classes']} conditions (seven problems and healthy), and the model learns from photographs whose "
      "correct label is known. Success is the share of leaves it labels correctly on photographs it has never seen.")
    h("1.2 What the assignment asks and how we approached it", 2)
    p("The assignment asks for kNN and XGBoost on a Plants / Fruits dataset, kNN trained for at least 50 epochs, a "
      "comparison report and slides. The work was done in this order, and the rest of the report follows it:")
    bullets("Data: describe and check the dataset (section 2).",
            "Clean split: find duplicate leaves and keep each group in one set so the test is fair (section 2.1).",
            f"Features: turn each photo into {c.N_FEATURES} measurable numbers (section 3.1).",
            "Models: kNN and XGBoost, tuned and trained on the same table (sections 3.2 and 3.3).",
            "Measure: accuracy, F1, confusion matrices and cost, on the untouched test set (sections 4 and 5).",
            "Application: a browser app that diagnoses a leaf live and explains each model (section 6).")
    h("1.3 Summary of results", 2)
    p(f"On {c.TEST_N} held-out images kNN reached {c.pct(c.KNN['accuracy'])} accuracy and XGBoost "
      f"{c.pct(c.XGB['accuracy'])}. Both read the same {c.N_FEATURES} hand-made colour and texture measurements "
      f"per photo; no neural network is used. {c.accuracy_verdict()}")

    h("2. Dataset")
    p(f"MangoLeafBD (Plants / Fruits category) has {d['total_images']:,} colour images in {d['num_classes']} balanced "
      f"classes of 500: {', '.join(c.CLASSES)}.")
    image(c.FIG / "samples.png", "Figure 1. One example of each class.")
    h("2.1 Duplicate leaves and how they were handled", 2)
    p("Many images in this dataset show the same leaf again: copied files, burst shots, zoomed and rotated "
      "versions. A plain random split puts versions of one leaf in both training and test, so the test is no longer "
      f"fully unseen. This matters most for kNN, which simply looks up the most similar stored image. With a random "
      f"70/15/15 split, {a['leaked_test_images_random_split']} of {a['test_size']} test "
      "images had such a twin. Twins were detected with keypoint matching (ORB with a RANSAC rotate/zoom/shift fit) "
      f"among each image's nearest neighbours in feature space, giving {d['photo_groups']:,} photo groups. Each group was kept "
      f"entirely in one set: {split['train']:,} training, {split['val']} validation and {split['test']} test images. "
      "Detection is automatic, so a few twins may remain, and a few similar but different leaves may be grouped.")
    image(c.FIG / "duplicate_pair.png", "Figure 2. Two different files showing the same leaf.")
    p(c.audit_sentence())

    h("3. Method")
    h("3.1 Features", 2)
    p(f"A model cannot read a picture directly, so each photo is measured the way a plant doctor would look at it: "
      f"colour, spots, edges and texture. Each image is resized to 224×224 and turned into {c.N_FEATURES} numbers "
      "with OpenCV and NumPy. No neural network or pretrained model is involved. Both algorithms receive exactly "
      "this table.")
    image(c.FIG / "features_demo.png", "Figure 3. One real leaf and four of the measurements computed from it.", 640)
    notes_by_group = {
        "color_hsv": "hue, saturation and brightness histograms",
        "color_lab": "mean, spread and skew of the L, a, b channels",
        "color_rgb": "mean and spread of red, green, blue",
        "vegetation": "excess-green index (mean, spread) and green-red difference",
        "spots": "share of dark, white, brown, yellow and green pixels",
        "edges": "Laplacian variance, Sobel mean and spread, Canny edge density",
        "texture_lbp": "local binary pattern histogram (fine surface texture)",
        "layout_grid": "L, a, b means in a 3×3 grid (where on the leaf the colours sit)",
    }
    table([["Group", "Numbers", "What it measures"]]
          + [[g, n, notes_by_group.get(g, "")] for g, n in c.M["features"]["groups"].items()], [22, 14, 64])
    h("3.2 k-nearest neighbours (kNN)", 2)
    p("kNN keeps every training photo. To classify a new photo it scales the features, finds the k closest "
      "training photos by distance, and lets them vote; with distance weighting, closer photos count more. "
      "The value of k, the weighting and the distance measure are chosen by cross-validation on the training data.")
    p(f"kNN has no epochs. Fitting only stores the training data; there are no weights to update and nothing to "
      f"repeat. The assignment asks for at least 50 epochs, so kNN was instead stepped through {c.KNN_STEPS} "
      f"steps, k = 1 to {c.KNN_STEPS}. At every step the model was refitted with that k and scored by grouped "
      "5-fold cross-validation and on the validation set (Figure 6). This is the closest honest equivalent: it "
      "shows how accuracy responds as the model is changed step by step. The k with the best cross-validation "
      "accuracy was chosen; the test set played no part in that choice.")
    image(c.FIG / "knn_toy.png", "Figure 4. Illustration with made-up points: the star is a new leaf, circled points "
          "are its k nearest neighbours; the votes (Healthy / Anthracnose / Sooty Mould) can change with k.", 600)
    sp = c.SWEEP
    table([["Setting", "Value"], ["Steps run", f"{c.KNN_STEPS} (k = 1 to {c.KNN_STEPS})"],
           ["Chosen k", c.BEST_K], ["Vote weighting", sp["weights"]], ["Distance", sp["metric"]],
           ["Scaling", "standardised (mean 0, spread 1), fitted on training data only"]], [32, 68])
    h("3.3 XGBoost", 2)
    p("Each boosting round adds one small tree per class to correct the remaining error. Three configurations were "
      "compared on the validation set; the best one was cross-validated and refitted with early stopping.")
    params = c.XGB["best_params"]
    table([["Setting", "Value"]] + [[k.replace("_", " "), v] for k, v in params.items()]
          + [["rounds trained", c.ROUNDS]], [32, 68])
    image(c.FIG / "boosting_demo.png", "Figure 5. One real test leaf: the trained model's confidence in the true "
          "class grows as trees are added.", 520)
    h("3.4 Protocol", 2)
    bullets("Same train, validation and test images for every model.",
            "Cross-validation folds are also grouped by photo (5 folds).",
            "The test set is used once for the final scores; model choice uses validation and cross-validation scores.",
            "Scaling statistics come from training data only. Random seed 42.")

    h("4. Training")
    image(c.FIG / "curves.png", f"Figure 6. kNN accuracy at each of the {c.KNN_STEPS} steps; XGBoost loss per boosting round.")
    h("4.1 Time on the training machine", 2)
    p(f"{c.MACHINE['cpu']}, {c.MACHINE['threads']} threads, {c.MACHINE['ram_gb']} GB RAM, CPU only. The whole run, "
      f"from images to evaluated models, took {c.duration(c.T['total'])}.")
    table([["Stage", "Time"]] + [[c.stage_label(k), c.duration(v)] for k, v in c.T.items()], [60, 40])
    p("Times vary with temperature and other programs running on a laptop.")

    h("5. Comparison: kNN vs XGBoost")
    p("How to read the measures. Accuracy is the share of all leaves classified correctly. Precision answers: when "
      "the model says a class, how often is it right? Recall answers: of the leaves that really belong to a class, how "
      "many did it find? F1 balances precision and recall, and macro F1 averages the 8 classes equally. A confusion "
      "matrix lists what was predicted against what is true. Log loss and ROC-AUC judge the probabilities, not only "
      "the final answer.")
    image(c.FIG / "metrics_demo.png", "Figure 7. The confusion-matrix vocabulary on a two-class illustration.", 420)
    table([["Measure", "kNN", "XGBoost", "Better"]] + [list(r) for r in c.COMPARISON], [31, 27, 27, 15])
    p(c.accuracy_verdict())
    p(c.knn_k_note())
    image(c.FIG / "confusion.png", "Figure 8. Confusion matrices on the test set.")
    h("5.1 Per-class F1", 2)
    table([["Class", "kNN F1", "XGBoost F1", "Test images"]]
          + [[k, c.pct(c.KNN["per_class"][k]["f1"]), c.pct(c.XGB["per_class"][k]["f1"]),
              c.XGB["per_class"][k]["support"]] for k in c.CLASSES], [40, 20, 20, 20])
    h("5.2 Discussion", 2)
    top = c.M["feature_importance"]["top_20"][0]
    shares = sorted(c.M["feature_importance"]["group_share_pct"].items(), key=lambda kv: -kv[1])
    bullets(
        "kNN: needs no training and is easy to explain (the most similar stored leaves vote), but it must keep "
        "every training photo and compare against all of them for each new leaf, and every feature counts equally "
        "in the distance, so uninformative features add noise.",
        f"XGBoost: learns which features matter. Its most used feature is {top['feature']}; by share of total gain "
        f"the groups rank {', '.join(f'{g} {v:.0f}%' for g, v in shares[:3])}. It takes longer to tune and train.",
        "Both models receive identical inputs, so this is a comparison of the algorithms on one fixed table of "
        "features.",
        "Accuracy of both depends on the hand-made features. Unusual lighting or a different camera can shift "
        "colour measurements.",
    )

    h("6. Application")
    p("The trained models run behind a FastAPI server with a browser dashboard. A leaf photo is uploaded or picked "
      "from unseen test images and both models answer within about a second. The dashboard also replays training, "
      "shows which stored leaves voted for kNN's answer, shows XGBoost's confidence as trees are added, draws a "
      "heatmap by covering patches of the image to see which ones a model depends on, and lets the user paint over a "
      "lesion and diagnose again.")
    p("Each diagnosis is also drawn as a graph that lights up step by step: the photo, the hand-made features, "
      "the two models and the final verdict. Every step can be clicked to see its real values.")
    image(c.SHOTS / "diagnosis.png", "Figure 9. Live diagnosis screen.", 520)
    image(c.SHOTS / "flow.png", "Figure 10. The model graph.", 600)
    image(c.SHOTS / "inside.png", "Figure 11. Inside-the-models screen.", 440)

    h("7. Limitations")
    bullets("All photos come from one dataset with similar backgrounds and lighting. Accuracy on field photos from "
            "other orchards or phones is expected to be lower and has not been measured.",
            "The model always answers with one of the 8 classes, even for a photo that is not a mango leaf.",
            "kNN's answer time grows with the amount of stored training data.",
            "A single test split: differences of a few images between models are not statistically firm.")

    h("8. Conclusion")
    p(f"Both algorithms classify this dataset well from hand-made features alone. {c.accuracy_verdict()} kNN is the "
      "simplest to understand and needs no training; XGBoost learns which features matter and reports them. The "
      "most important lesson was about data: duplicate leaves must be grouped before splitting, otherwise the "
      "test score cannot be trusted, and this affects kNN most.")

    h("9. Links and references")
    links_block()
    bullets("Ahmed et al. (2023). MangoLeafBD: an image dataset to classify diseased and healthy mango leaves. "
            "Data in Brief.",
            "Chen and Guestrin (2016). XGBoost: a scalable tree boosting system. KDD.",
            "Cover and Hart (1967). Nearest neighbor pattern classification. IEEE Transactions on Information Theory.",
            "Ojala, Pietikäinen and Mäenpää (2002). Multiresolution gray-scale and rotation invariant texture "
            "classification with local binary patterns. IEEE TPAMI.")


def main() -> None:
    build()
    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / "report.json"
        spec.write_text(json.dumps(blocks))
        node_root = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True, check=True).stdout.strip()
        subprocess.run(["node", str(c.ROOT / "scripts" / "render_docx.js"), str(spec), str(OUT)],
                       check=True, env={**os.environ, "NODE_PATH": node_root})
    print(f"Wrote {OUT.name}")


if __name__ == "__main__":
    main()
