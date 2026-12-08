# PhytoGuard: mango leaf disease detection

Four models look at the same photo of a mango leaf and say which of 8 conditions it shows, in a local web app that
draws each step as it happens. The main comparison is **RNN (bidirectional GRU) against XGBoost**.

![The model graph lighting up step by step](docs/images/model-graph.gif)

**[Slides (PDF)](docs/Assignment3_Presentation.pdf)** ·
**[Slides (PowerPoint)](Assignment3_Presentation.pptx)** ·
**[Comparison report (Word)](Assignment3_Comparison_Report.docx)** ·
**[Training notebook](Plant_Disease_ML_Pipeline.ipynb)**

Machine Learning Theory, Assignment No. 3 · BSAI, Superior University Lahore

| Group member | Roll number |
|---|---|
| Muhammad Maheem | SU92-BSAIM-F24-054 |
| Abdullah | SU92-BSAIM-F24-002 |

## Results

Scores on 599 held-out images.

| Model | Accuracy | Macro F1 | Log loss | Mistakes |
|---|---|---|---|---|
| **RNN (BiGRU + attention, 50 epochs)** | **99.83%** | **99.83%** | 0.0417 | **1** |
| **XGBoost** | 99.00% | 98.99% | 0.0338 | 6 |
| KNN (extra baseline) | 98.83% | 98.83% | **0.0202** | 7 |
| Decision tree (extra baseline) | 92.82% | 92.81% | 1.1594 | 43 |

How to read these numbers:

- The RNN and XGBoost receive different inputs, so this compares two pipelines, not two algorithms in isolation.
- A gap of 5 images on one test set is small.
- The photos share similar backgrounds and lighting. Accuracy on field photos has not been measured.

### Duplicate leaves

The dataset holds many versions of the same leaf (copies, burst shots, rotations, zooms). A random split put a twin of
304 of its 600 test images into training or validation. Photos are now grouped with ORB keypoints and RANSAC, and a
group never crosses sets: 2,802 train, 599 validation, 599 test. Detection is automatic, so a few twins may remain.

### Training time

25 min 27 s for the whole run (feature extraction, tuning, cross-validation, training, audit) on an Intel i7-8550U
laptop with 8 threads, 31 GB RAM and no GPU.

## How it works

```mermaid
flowchart LR
    A["Leaf photo<br/>224x224"] --> B["MobileNetV3-Small<br/>frozen, 7x7x576"]
    A --> H["50 hand-made<br/>pixel measures"]
    B --> S["14 strips<br/>7 rows and 7 columns"]
    B --> T["Table<br/>576 + 50 = 626 numbers"]
    H --> T
    S --> R["RNN: BiGRU<br/>with attention"]
    T --> X["XGBoost"]
    T --> K["KNN"]
    T --> D["Decision tree"]
    R --> V["Verdict"]
    X --> V
    K --> V
    D --> V
```

## The app

| Light | Dark |
|---|---|
| ![Live diagnosis, light theme](docs/images/diagnosis-light.png) | ![Live diagnosis, dark theme](docs/images/diagnosis-dark.png) |

- **Live diagnosis**: pick a test leaf, upload or paste a photo; the model graph lights up step by step. Click any
  step for its real values, replay it slowly or one step at a time. Paint over a lesion and diagnose again.
- **Inside the models**: the RNN reading strip by strip, XGBoost growing tree by tree, and a heatmap of the areas a
  model depends on.
- **Training & results**, **Errors** and **Feature space**: training replay, confusion matrix drill-down and a 3D map
  of the test leaves.

![The model graph with the RNN step opened](docs/images/model-graph.png)

![Inside the models](docs/images/inside-the-models.png)

<details>
<summary>More screens</summary>

![Training and results](docs/images/training-and-results.png)
![Errors](docs/images/errors.png)
![Feature space](docs/images/feature-space.png)

</details>

## Slides

<p>
  <img src="docs/slides/slide-01.png" width="49%" alt="Title slide">
  <img src="docs/slides/slide-09.png" width="49%" alt="Head to head on the test set">
  <img src="docs/slides/slide-04.png" width="49%" alt="Duplicate leaves in train and test">
  <img src="docs/slides/slide-14.png" width="49%" alt="The live model graph">
</p>

<details>
<summary>All 19 slides</summary>
<p>
  <img src="docs/slides/slide-01.png" width="49%" alt="Slide 1">
  <img src="docs/slides/slide-02.png" width="49%" alt="Slide 2">
  <img src="docs/slides/slide-03.png" width="49%" alt="Slide 3">
  <img src="docs/slides/slide-04.png" width="49%" alt="Slide 4">
  <img src="docs/slides/slide-05.png" width="49%" alt="Slide 5">
  <img src="docs/slides/slide-06.png" width="49%" alt="Slide 6">
  <img src="docs/slides/slide-07.png" width="49%" alt="Slide 7">
  <img src="docs/slides/slide-08.png" width="49%" alt="Slide 8">
  <img src="docs/slides/slide-09.png" width="49%" alt="Slide 9">
  <img src="docs/slides/slide-10.png" width="49%" alt="Slide 10">
  <img src="docs/slides/slide-11.png" width="49%" alt="Slide 11">
  <img src="docs/slides/slide-12.png" width="49%" alt="Slide 12">
  <img src="docs/slides/slide-13.png" width="49%" alt="Slide 13">
  <img src="docs/slides/slide-14.png" width="49%" alt="Slide 14">
  <img src="docs/slides/slide-15.png" width="49%" alt="Slide 15">
  <img src="docs/slides/slide-16.png" width="49%" alt="Slide 16">
  <img src="docs/slides/slide-17.png" width="49%" alt="Slide 17">
  <img src="docs/slides/slide-18.png" width="49%" alt="Slide 18">
  <img src="docs/slides/slide-19.png" width="49%" alt="Slide 19">
</p>
</details>

## Run it

You need Python 3.12 and about 2 GB of free disk space. No GPU is needed. The trained models are in the repository,
so you do not have to train anything.

**1. Clone**

```bash
git clone https://github.com/MuhammadMaheem/phytoguard-mango-leaf-disease-detection.git
```

```bash
cd phytoguard-mango-leaf-disease-detection
```

**2. Install** (the second command picks the small CPU build of PyTorch)

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

```bash
.venv/bin/pip install -r requirements.txt
```

**3. Start**

```bash
./run_dashboard.sh
```

Open http://127.0.0.1:8000 and press **Guided demo**. Arrow keys move through it, Esc closes it, keys 1-5 switch tabs.

The first start downloads the pretrained MobileNetV3 weights, so it needs internet once. After that the app works
offline.

On Windows (not tested), create the environment with `python`, use `.venv\Scripts\pip` for the install steps and start with
`.venv\Scripts\uvicorn app.main:app --port 8000`.

## Test, retrain, rebuild the documents

```bash
.venv/bin/python -m unittest discover -s tests
```

On a fresh clone two tests are skipped, because they need the file list that training creates.

Train again from scratch (about 25 minutes on the laptop above; downloads the dataset if it is missing):

```bash
.venv/bin/python -m src.train_pipeline
```

Rebuild the figures, report and slides (needs Node.js and `npm install -g docx`):

```bash
./make_docs.sh
```

Student names and links live in [`links.json`](links.json). The slide images and the PDF in `docs/` are exported
separately from the PowerPoint file.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | dashboard |
| GET | `/api/health` | status and loaded models |
| GET | `/api/metrics` | scores, curves, confusion matrices, timings, split audit |
| GET | `/api/demo-images` | 16 unseen test leaves |
| GET | `/api/diseases` | disease descriptions and advice |
| POST | `/api/predict` | four-model diagnosis of an uploaded image (10 MB limit) |
| POST | `/api/predict-demo/{demo_id}` | diagnosis of a bundled leaf |
| POST | `/api/occlusion` | heatmap of image areas a model depends on |

## Project layout

| Path | Contents |
|---|---|
| `src/dataset.py`, `src/dedup.py` | download, duplicate grouping, split |
| `src/features.py` | CNN features and hand-made measures |
| `src/rnn_model.py` | BiGRU with attention and its training loop |
| `src/train_pipeline.py` | tuning, cross-validation, training, evaluation, timing |
| `src/inference.py`, `src/disease_info.py` | prediction, explanations, advice text |
| `app/main.py`, `app/static/` | FastAPI server and dashboard |
| `artifacts/` | trained models, metrics and plots |
| `demo_images/` | 16 test leaves used by the app |
| `scripts/` | builds the notebook, figures, report, slides and zip |
| `tests/` | split, epoch-count and API checks |

## Credits and licences

- **Dataset**: [MangoLeafBD](https://data.mendeley.com/datasets/hxsnvwty3r/1) (2022), by Sawkat Ali, Muhammad Ibrahim,
  Sarder Iftekhar Ahmed, Md. Nadim, Mizanur Rahman Mizanur, Maria Mehjabin Shejunti and Taskeed Jabid,
  DOI 10.17632/hxsnvwty3r.1, licensed [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/). Downloaded
  through this [Kaggle copy](https://www.kaggle.com/datasets/aryashah2k/mango-leaf-disease-dataset). The leaf photos in
  `demo_images/`, the screenshots and the figures come from it and are for non-commercial use only. Some are resized,
  cropped or overlaid.
- **Feature extractor**: MobileNetV3-Small with ImageNet weights, from torchvision.
- **Charts**: [Plotly.js](https://github.com/plotly/plotly.js) (MIT).
- **Typeface**: [Geist](https://github.com/vercel/geist-font) ([SIL Open Font License](app/static/fonts/Geist-OFL.txt)).
- **Interface design method**: unslop by Damir Sokolovsky ([@heydamir](https://x.com/heydamir)), CC BY 4.0.
