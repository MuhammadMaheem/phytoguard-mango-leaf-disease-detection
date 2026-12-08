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
        ("Notebook (GitHub)", c.link("notebook")),
        ("Code", c.link("code")),
        ("Dataset", (c.DATASET_URL, True)),
    ):
        blocks.append({"type": "link", "label": label, "url": text if real else "", "text": text})


def build() -> None:
    d, a = c.DATA, c.AUDIT
    split = d["split_counts"]
    blocks.append({"type": "title", "text": "RNN vs XGBoost for Mango Leaf Disease Classification",
                   "sub": f"{c.LINKS['course']} · Assignment No. 3",
                   "by": c.authors()})
    links_block()

    h("1. Summary")
    p(f"Two models were trained to recognise {d['num_classes']} conditions of mango leaves from photographs: a "
      f"recurrent neural network (a bidirectional GRU with attention, trained for {c.EPOCHS} epochs) and XGBoost "
      f"(gradient-boosted decision trees). On {c.TEST_N} held-out images the RNN reached {c.pct(c.RNN['accuracy'])} "
      f"accuracy and XGBoost {c.pct(c.XGB['accuracy'])}. {c.accuracy_verdict()}")

    h("2. Dataset")
    p(f"MangoLeafBD (Plants / Fruits category) has {d['total_images']:,} colour images in {d['num_classes']} balanced "
      f"classes of 500: {', '.join(c.CLASSES)}.")
    image(c.FIG / "samples.png", "Figure 1. One example of each class.")
    h("2.1 Duplicate leaves and how they were handled", 2)
    p("Many images in this dataset show the same leaf again: copied files, burst shots, zoomed and rotated "
      "versions. A plain random split puts versions of one leaf in both training and test, so the test is no longer "
      f"fully unseen. With a random 70/15/15 split, {a['leaked_test_images_random_split']} of {a['test_size']} test "
      "images had such a twin. Twins were detected with keypoint matching (ORB with a RANSAC rotate/zoom/shift fit) "
      f"among each image's nearest neighbours, giving {d['photo_groups']:,} photo groups. Each group was kept entirely "
      f"in one set: {split['train']:,} training, {split['val']} validation and {split['test']} test images. "
      "Detection is automatic, so a few twins may remain, and a few similar but different leaves may be grouped.")
    image(c.FIG / "duplicate_pair.png", "Figure 2. Two different files showing the same leaf.")
    p(c.audit_sentence())

    h("3. Method")
    h("3.1 Features", 2)
    p("A MobileNetV3-Small network pretrained on ImageNet, with frozen weights, turns each 224×224 image into a "
      "7×7×576 feature map. Two inputs are built from it:")
    bullets("For XGBoost: the 576 channel averages plus 50 hand-made colour, vegetation-index and texture measures "
            "(626 numbers).",
            "For the RNN: a sequence of 14 steps, the 7 row averages followed by the 7 column averages, "
            "each 576 numbers.")
    h("3.2 Recurrent neural network", 2)
    p("A linear projection (576 to 256), then a 2-layer bidirectional GRU with 160 units per direction, additive "
      "attention pooling plus mean pooling, and a small classifier. An image has no natural time order: the row and "
      "column strips are treated as a sequence so that a recurrent model can be applied to it.")
    table([["Setting", "Value"], ["Epochs", f"{c.EPOCHS} (no early stopping)"],
           ["Weights kept", f"lowest validation loss, epoch {c.RNN_BEST_EPOCH}"], ["Batch size", "64"],
           ["Optimiser", "AdamW, learning rate 0.0012, weight decay 0.01, cosine decay"],
           ["Regularisation", "dropout 0.35, label smoothing 0.05, input noise, gradient clipping"]], [32, 68])
    h("3.3 XGBoost", 2)
    p("Each boosting round adds one small tree per class to correct the remaining error. Three configurations were "
      "compared on the validation set; the best one was cross-validated and refitted with early stopping.")
    params = c.XGB["best_params"]
    table([["Setting", "Value"]] + [[k.replace("_", " "), v] for k, v in params.items()]
          + [["rounds trained", c.ROUNDS]], [32, 68])
    h("3.4 Protocol", 2)
    bullets("Same train, validation and test images for every model.",
            "Cross-validation folds are also grouped by photo (5 folds for XGBoost, 3 for the RNN).",
            "The test set is used once for the final scores; model choice uses validation scores.",
            "Normalisation statistics come from training data only. Random seed 42.")

    h("4. Training")
    image(c.FIG / "curves.png", "Figure 3. RNN loss and accuracy per epoch, XGBoost loss per boosting round.")
    h("4.1 Time on the training machine", 2)
    p(f"{c.MACHINE['cpu']}, {c.MACHINE['threads']} threads, {c.MACHINE['ram_gb']} GB RAM, CPU only. The whole run, "
      f"from images to evaluated models, took {c.duration(c.T['total'])}.")
    table([["Stage", "Time"]] + [[c.stage_label(k), c.duration(v)] for k, v in c.T.items()], [60, 40])
    p("Times vary with temperature and other programs running on a laptop.")

    h("5. Comparison: RNN vs XGBoost")
    table([["Measure", "RNN (BiGRU)", "XGBoost", "Better"]] + [list(r) for r in c.COMPARISON], [31, 27, 27, 15])
    p(c.accuracy_verdict())
    image(c.FIG / "confusion.png", "Figure 4. Confusion matrices on the test set.")
    h("5.1 Per-class F1", 2)
    table([["Class", "RNN F1", "XGBoost F1", "Test images"]]
          + [[k, c.pct(c.RNN["per_class"][k]["f1"]), c.pct(c.XGB["per_class"][k]["f1"]),
              c.XGB["per_class"][k]["support"]] for k in c.CLASSES], [40, 20, 20, 20])
    h("5.2 Discussion", 2)
    fi = c.M["feature_importance"]
    bullets(
        "RNN: reads the leaf strip by strip and gives attention weights that can be shown. These hint at, but do not "
        "prove, which strip mattered, because each step also carries information from its neighbours. "
        f"It needs {c.EPOCHS} epochs of training and has many more parameters.",
        "XGBoost: simpler to tune, works directly on a table of numbers and reports which features it used "
        f"({fi['deep_visual_share_pct']}% of split gain from CNN features, {fi['botanical_share_pct']}% from the "
        "hand-made ones).",
        "Both depend heavily on the same pretrained CNN, which probably explains why they score so close to each other.",
        "The two receive different inputs (a 14-step sequence against a 626-number table that also holds the "
        "hand-made measures), so this compares two complete pipelines, not the two algorithms in isolation.",
    )
    h("5.3 Extra baselines", 2)
    p("Not required by the assignment, shown for context.")
    table([["Model", "Accuracy", "Macro F1", "Log loss"]]
          + [[n, c.pct(m["accuracy"]), c.pct(m["f1_macro"]), f"{m['log_loss']:.4f}"] for n, m in c.M["models"].items()],
          [40, 20, 20, 20])

    h("6. Application")
    p("The trained models run behind a FastAPI server with a browser dashboard. A leaf photo is uploaded or picked "
      "from unseen test images and all four models answer within about a second. The dashboard also replays training, "
      "shows the RNN's attention strip by strip, shows XGBoost's confidence as trees are added, draws a heatmap by "
      "covering patches of the image to see which ones a model depends on, and lets the user paint over a lesion and diagnose again.")
    p("Each diagnosis is also drawn as a graph that lights up step by step: the photo, the two kinds of features, "
      "the four models and the final verdict. Every step can be clicked to see its real values.")
    image(c.SHOTS / "diagnosis.png", "Figure 5. Live diagnosis screen.", 520)
    image(c.SHOTS / "flow.png", "Figure 6. The model graph, with the RNN step opened.", 600)
    image(c.SHOTS / "inside.png", "Figure 7. Inside-the-models screen.", 440)

    h("7. Limitations")
    bullets("All photos come from one dataset with similar backgrounds and lighting. Accuracy on field photos from "
            "other orchards or phones is expected to be lower and has not been measured.",
            "The model always answers with one of the 8 classes, even for a photo that is not a mango leaf.",
            "The CNN backbone is frozen; it was not fine-tuned.",
            "A single test split: differences of a few images between models are not statistically firm.")

    h("8. Conclusion")
    p(f"Both algorithms classify this dataset very well. {c.accuracy_verdict()} XGBoost is the simpler choice when a "
      "table of features is available and explanations by feature matter; the RNN applies when the data can be read "
      "as a sequence. The most important lesson was about data: duplicate leaves must be grouped before "
      "splitting, otherwise the test score cannot be trusted.")

    h("9. Links and references")
    links_block()
    bullets("Ahmed et al. (2023). MangoLeafBD: an image dataset to classify diseased and healthy mango leaves. "
            "Data in Brief.",
            "Chen and Guestrin (2016). XGBoost: a scalable tree boosting system. KDD.",
            "Cho et al. (2014). Learning phrase representations using RNN encoder-decoder. EMNLP.",
            "Howard et al. (2019). Searching for MobileNetV3. ICCV.")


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
