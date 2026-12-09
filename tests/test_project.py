"""Checks for the guarantees this project makes. Run after training:

    .venv/bin/python -m unittest discover -s tests -v
"""

import io
import json
import unittest
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
METRICS = json.loads((ROOT / "artifacts" / "metrics.json").read_text())
MANIFEST = ROOT / "artifacts" / "dataset_manifest.csv"
needs_manifest = unittest.skipUnless(MANIFEST.exists(), "run the training pipeline to create the dataset manifest")


class TrainingGuarantees(unittest.TestCase):
    def test_knn_ran_at_least_50_steps(self):
        sweep = METRICS["training_curves"]["knn"]
        self.assertGreaterEqual(len(sweep["k"]), 50)
        self.assertEqual(sweep["k"][:3], [1, 2, 3])
        self.assertEqual(len(sweep["cv_acc"]), len(sweep["k"]))
        self.assertEqual(len(sweep["val_acc"]), len(sweep["k"]))
        self.assertGreaterEqual(METRICS["models"]["kNN"]["best_params"]["steps_run"], 50)

    def test_only_the_two_assigned_models(self):
        self.assertEqual(set(METRICS["models"]), {"XGBoost", "kNN"})

    def test_no_neural_network_code(self):
        for path in (ROOT / "src").glob("*.py"):
            text = path.read_text()
            for banned in ("import torch", "torchvision", "mobilenet", "MobileNet", "GRU"):
                self.assertNotIn(banned, text, f"{banned} found in {path.name}")

    @needs_manifest
    def test_no_photo_group_crosses_splits(self):
        df = pd.read_csv(MANIFEST)
        self.assertEqual(int(df.groupby("group")["split"].nunique().max()), 1)

    @needs_manifest
    def test_demo_leaves_come_from_the_test_split(self):
        df = pd.read_csv(MANIFEST)
        test_sizes = {Path(p).stat().st_size for p in df[df.split == "test"].filepath}
        for item in json.loads((ROOT / "demo_images" / "demo_manifest.json").read_text()):
            self.assertIn((ROOT / "demo_images" / item["filename"]).stat().st_size, test_sizes)

    def test_best_model_is_chosen_on_validation(self):
        scores = {name: m["val_f1_macro"] for name, m in METRICS["models"].items()}
        self.assertEqual(scores[METRICS["best_model"]], max(scores.values()))


class ApiBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient

        from app.main import app

        cls.context = TestClient(app)
        cls.client = cls.context.__enter__()
        cls.demo = cls.client.get("/api/demo-images").json()[0]

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def test_demo_prediction_includes_explanations(self):
        body = self.client.post(f"/api/predict-demo/{self.demo['id']}").json()
        self.assertEqual(set(body["models"]), {"XGBoost", "kNN"})
        explain = body["explain"]
        self.assertEqual(len(explain["knn_neighbours"]), explain["knn_k"])
        self.assertAlmostEqual(sum(explain["knn_votes"].values()), 1.0, places=2)
        distances = [n["distance"] for n in explain["knn_neighbours"]]
        self.assertEqual(distances, sorted(distances))
        self.assertEqual(len(body["explain"]["xgb_rounds"]), len(body["explain"]["xgb_staged"]))
        final = max(body["explain"]["xgb_staged"][-1])
        self.assertAlmostEqual(final, body["models"]["XGBoost"]["confidence"], places=3)
        self.assertEqual(body["primary_model"], METRICS["best_model"])

    def test_occlusion_returns_7x7_grid(self):
        data = (ROOT / "demo_images" / self.demo["filename"]).read_bytes()
        body = self.client.post("/api/occlusion", files={"file": ("a.jpg", data)}, data={"model": "kNN"}).json()
        self.assertEqual([len(row) for row in body["grid"]], [7] * 7)

    def test_bad_uploads_are_rejected(self):
        self.assertEqual(self.client.post("/api/predict", files={"file": ("a.jpg", b"")}).status_code, 400)
        junk = self.client.post("/api/predict", files={"file": ("a.jpg", b"not an image")})
        self.assertEqual(junk.status_code, 400)
        self.assertNotIn("Traceback", junk.text)
        big = self.client.post("/api/predict", files={"file": ("a.jpg", b"0" * (10 * 1024 * 1024 + 1))})
        self.assertEqual(big.status_code, 413)

    def test_unknown_names_are_rejected(self):
        self.assertEqual(self.client.post("/api/predict-demo/nope").status_code, 404)
        buffer = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buffer, "PNG")
        res = self.client.post("/api/occlusion", files={"file": ("a.png", buffer.getvalue())}, data={"model": "SVM"})
        self.assertEqual(res.status_code, 422)


if __name__ == "__main__":
    unittest.main()
