"""Build docs/Study_Guide.pdf: a plain-language study guide for the mango leaf project.

    .venv/bin/python scripts/make_study_guide.py [--metrics PATH] [--out PATH] [--skip-figures]

What it does
  1. reads the numbers from artifacts/metrics.json (never hard-coded; use --metrics to try other numbers),
  2. draws the figures into artifacts/guide_figures/ (real leaf photos and real results where possible),
  3. writes artifacts/guide_figures/study_guide.html,
  4. prints it to PDF with headless Chrome, twice, so the contents page shows real page numbers
     (page text is read back with Ghostscript).

Needs: the project's .venv, google-chrome and gs (Ghostscript). Does not touch git or any other project file.
Every "Tiny example" box in the guide is executed while building, so the output shown is real.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import html as htmllib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # tiny examples in the guide use project-relative paths such as demo_images/healthy_1.jpg

ap = argparse.ArgumentParser()
ap.add_argument("--metrics", default=str(ROOT / "artifacts" / "metrics.json"))
ap.add_argument("--out", default=str(ROOT / "docs" / "Study_Guide.pdf"))
ap.add_argument("--figures-only", action="store_true", help="draw the figures and stop")
ARGS = ap.parse_args()

FIGDIR = ROOT / "artifacts" / "guide_figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
M = json.loads(Path(ARGS.metrics).read_text())
LINKS = json.loads((ROOT / "links.json").read_text())
DEMO = ROOT / "demo_images"
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "artifacts" / "dataset_manifest.csv"
FEATS = ROOT / "artifacts" / "extracted_features.npz"
HAVE_RAW = RAW.exists() and any(RAW.iterdir())
HAVE_TABLE = MANIFEST.exists() and FEATS.exists()

GREEN, DARK, TINT = "#1f8a5b", "#14573a", "#e8f4ee"
BLUE, ORANGE, RED, GREY, INK = "#2272b4", "#d9831f", "#c0392b", "#7a8a80", "#1b2a22"
GROUP_COLOURS = {
    "color_hsv": "#1f8a5b", "color_lab": "#2272b4", "color_rgb": "#7b5ea7", "vegetation": "#8fb339",
    "spots": "#c0392b", "edges": "#d9831f", "texture_lbp": "#4aa3a2", "layout_grid": "#8a6d3b",
}

# ----------------------------------------------------------------------------------------------
# Numbers from metrics.json (everything the text says about results comes from here)
# ----------------------------------------------------------------------------------------------
DATA, AUDIT, TIM, MACH = M["dataset"], M["split_audit"], M["timings_sec"], M["machine"]
CLASSES = DATA["classes"]
KNN, XGB = M["models"]["kNN"], M["models"]["XGBoost"]
SW = M["training_curves"]["knn"]
XC = M["training_curves"]["xgboost"]
FEAT = M["features"]
IMP = M["feature_importance"]
BEST_K, K_W, K_METRIC = SW["best_k"], SW["weights"], SW["metric"]
N_FEAT = FEAT["count"]
N_ROUNDS = len(XC["val_mlogloss"])
BEST_ITER = XGB["best_params"]["best_iteration"]
BEST_MODEL = M["best_model"]
OTHER_MODEL = "kNN" if BEST_MODEL == "XGBoost" else "XGBoost"
TEST_N = sum(sum(r) for r in XGB["confusion_matrix"])
GROUP_NAMES = list(FEAT["groups"])
SPLIT = DATA["split_counts"]


def pct(v: float, d: int = 2) -> str:
    return f"{v * 100:.{d}f}%"


def errors(model: dict) -> int:
    cm = model["confusion_matrix"]
    return sum(v for i, r in enumerate(cm) for j, v in enumerate(r) if i != j)


def dur(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    return f"{m} min {s} s" if m else f"{s} s"


def _const(rel: str, name: str) -> int:
    m = re.search(rf"^{name}\s*=\s*(\d+)", (ROOT / rel).read_text(), re.M)
    return int(m.group(1)) if m else 0


_tp = (ROOT / "src" / "train_pipeline.py").read_text()
PROBE_TREES, PROBE_PAT = (int(x) for x in re.search(r"probe = make_xgb\(num_classes, cfg, n_estimators=(\d+), early_stopping_rounds=(\d+)\)", _tp).groups())
FINAL_CAP, FINAL_PAT = (int(x) for x in re.search(r"xgb_final = make_xgb\(num_classes, best_xgb_cfg, n_estimators=(\d+), early_stopping_rounds=(\d+)\)", _tp).groups())
CV_TREES = int(re.search(r"make_xgb\(num_classes, best_xgb_cfg, n_estimators=(\d+)\),\n\s+X_tr", _tp).group(1))
MIN_INLIERS = _const("src/dedup.py", "MIN_INLIERS")
NEIGHBOURS = _const("src/dedup.py", "NEIGHBOURS")
ERR_K, ERR_X = errors(KNN), errors(XGB)
NAME_ERR = {"kNN": ERR_K, "XGBoost": ERR_X}
FEWER = "kNN" if ERR_K < ERR_X else ("XGBoost" if ERR_X < ERR_K else "tie")


def xgb_candidates() -> list[dict]:
    """The three XGBoost settings tried by train_pipeline.py, read from the source."""
    found = []
    for line in (ROOT / "src" / "train_pipeline.py").read_text().splitlines():
        s = line.strip().rstrip(",")
        if s.startswith('{"max_depth"'):
            found.append(ast.literal_eval(s))
    return found


CANDS = xgb_candidates()
BEST_CFG = {k: v for k, v in XGB["best_params"].items() if k != "best_iteration"}
CHOSEN_CAND = next((i + 1 for i, c in enumerate(CANDS) if c == BEST_CFG), None)
HIT_CAP = BEST_ITER + 1 >= N_ROUNDS  # the last round was the best one: early stopping never fired

# ----------------------------------------------------------------------------------------------
# Reading real code from the repository (snippets are never pasted by hand)
# ----------------------------------------------------------------------------------------------
_SRC: dict[str, str] = {}


def source(rel: str) -> str:
    if rel not in _SRC:
        _SRC[rel] = (ROOT / rel).read_text()
    return _SRC[rel]


def func_src(rel: str, name: str, with_doc: bool = True) -> str:
    """Source of one top-level function/class (or method 'Class.method') taken from the file."""
    text = source(rel)
    tree = ast.parse(text)
    parts = name.split(".")
    nodes = tree.body
    node = None
    for p in parts:
        node = next(n for n in nodes if getattr(n, "name", None) == p)
        nodes = getattr(node, "body", [])
    seg = ast.get_source_segment(text, node)
    lines = seg.splitlines()
    if len(parts) > 1:
        lines = textwrap.dedent("\n".join(lines)).splitlines()
    return "\n".join(lines)


def block(rel: str, start: str, n: int, skip: int = 0) -> str:
    """n lines of a file starting at the first line that contains `start` (build fails if it is not found)."""
    lines = source(rel).splitlines()
    for i, ln in enumerate(lines):
        if start in ln:
            return textwrap.dedent("\n".join(lines[i + skip : i + n]))
    raise SystemExit(f"snippet start not found in {rel}: {start!r}")


def trim(code: str, keep: int) -> str:
    lines = code.splitlines()
    return "\n".join(lines[:keep] + (["    ..."] if len(lines) > keep else []))


# ----------------------------------------------------------------------------------------------
# HTML building blocks
# ----------------------------------------------------------------------------------------------
esc = htmllib.escape
V: dict[str, str] = {}


def sub(text: str) -> str:
    """Fill [[name]] placeholders from V."""
    return re.sub(r"\[\[(\w+)\]\]", lambda m: V[m.group(1)], text)


BODY: list[str] = []
TOC: list[tuple[int, str, str]] = []  # (level, number-title, id)
_counters = {"fig": 0, "tab": 0, "h1": 0, "h2": 0, "id": 0}


def out(s: str) -> None:
    BODY.append(sub(s))


def slug(s: str) -> str:
    _counters["id"] += 1
    return f"s{_counters['id']}"


def chapter(title: str, lead: str = "") -> None:
    _counters["h1"] += 1
    _counters["h2"] = 0
    full = f"{_counters['h1']}. {title}"
    sid = slug(full)
    TOC.append((1, full, sid))
    out(f'<h1 id="{sid}">{esc(full)}</h1>')
    if lead:
        out(f'<p class="lead">{lead}</p>')


def appendix(letter: str, title: str, lead: str = "") -> None:
    full = f"{letter}. {title}"
    sid = slug(full)
    TOC.append((1, full, sid))
    out(f'<h1 id="{sid}">{esc(full)}</h1>')
    if lead:
        out(f'<p class="lead">{lead}</p>')


def section(title: str) -> None:
    _counters["h2"] += 1
    full = f"{_counters['h1']}.{_counters['h2']} {title}"
    sid = slug(full)
    TOC.append((2, full, sid))
    out(f'<h2 id="{sid}">{esc(full)}</h2>')


def p(text: str) -> None:
    out(f"<p>{text}</p>")


def ul(*items: str) -> None:
    out("<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")


def ol(*items: str) -> None:
    out("<ol>" + "".join(f"<li>{i}</li>" for i in items) + "</ol>")


def fig(name: str | None, caption: str, width: str = "100%", kind: str = "") -> None:
    if not name or not (FIGDIR / name).exists():
        return
    _counters["fig"] += 1
    out(
        f'<figure class="{kind}"><img src="{name}" style="width:{width}"><figcaption><b>Figure {_counters["fig"]}.</b> '
        f"{caption}</figcaption></figure>"
    )


def code(src: str, output: str | None = None, label: str = "") -> str:
    h = f'<div class="code-label">{esc(label)}</div>' if label else ""
    s = f'{h}<pre class="code">{esc(src.rstrip())}</pre>'
    if output is not None:
        s += f'<pre class="code outp"><span class="out-tag">output</span>{esc(output.rstrip())}</pre>'
    return s


_NS: dict = {}


def run(src: str, ns: dict | None = None) -> str:
    """Execute a tiny example and return what it printed (so the output in the guide is real)."""
    buf = io.StringIO()
    src = textwrap.dedent(src).strip("\n")
    with contextlib.redirect_stdout(buf):
        exec(compile(src, "<example>", "exec"), ns if ns is not None else _NS)
    return buf.getvalue()


def ex(src: str, ns: dict | None = None) -> str:
    """A code block with its real output."""
    src = textwrap.dedent(src).strip("\n")
    return code(src, run(src, ns))


def card(title: str, what: str, simple: str, example: str = "", where: str = "", mistake: str = "", tag: str = "") -> None:
    rows = [("What it is", what), ("In simple words", simple)]
    if example:
        rows.append(("Tiny example", example))
    if where:
        rows.append(("Where we used it", where))
    if mistake:
        rows.append(("Common mistake", mistake))
    body = "".join(
        f'<div class="row{" mistake" if lab == "Common mistake" else ""}{" wide" if lab == "Tiny example" else ""}"><div class="lab">{lab}</div><div class="val">{val}</div></div>'
        for lab, val in rows
    )
    t = f'<span class="tag">{esc(tag)}</span>' if tag else ""
    out(f'<div class="card"><div class="card-head"><span>{title}</span>{t}</div>{body}</div>')


def callout(kind: str, title: str, text: str) -> None:
    out(f'<div class="callout {kind}"><div class="co-title">{title}</div>{text}</div>')


def story(letter: str, title: str, situation: str, did: str, solved: str, viva: str) -> None:
    out(
        f'<div class="story"><div class="story-head"><span class="badge">{letter}</span>{title}</div>'
        f'<div class="srow"><b>Situation</b><div>{situation}</div></div>'
        f'<div class="srow"><b>What we did</b><div>{did}</div></div>'
        f'<div class="srow"><b>Problem it solved</b><div>{solved}</div></div>'
        f'<div class="srow viva"><b>What to say in the viva</b><div>{viva}</div></div></div>'
    )


def table(head: list[str], rows: list[list[str]], cls: str = "", widths: list[str] | None = None) -> None:
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    cg = "".join(f'<col style="width:{w}">' for w in widths) if widths else ""
    out(f'<table class="{cls}"><colgroup>{cg}</colgroup><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>')


def kbd(s: str) -> str:
    return f"<code>{esc(s)}</code>"


def mono(s: str) -> str:
    return f"<code>{esc(s)}</code>"


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#9db3a6", "axes.labelcolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "xtick.color": INK,
        "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    }
)
FIGURES: list = []


def figure(f):
    FIGURES.append(f)
    return f


def save(fig_, name: str, dpi: int = 170) -> str:
    fig_.savefig(FIGDIR / name, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig_)
    return name


def leaf(cls: str, i: int = 1) -> Image.Image:
    f = DEMO / f"{cls.lower().replace(' ', '_')}_{i}.jpg"
    if f.exists():
        return Image.open(f).convert("RGB")
    d = RAW / cls
    return Image.open(sorted(d.glob("*.jpg"))[i]).convert("RGB")


def leaf224(cls: str, i: int = 1) -> np.ndarray:
    return np.array(leaf(cls, i).resize((224, 224), Image.BILINEAR))


def rbox(ax, x, y, w, h, text, fc=TINT, ec=GREEN, fs=9, tc=INK, bold=False, lw=1.4, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, color=GREY, lw=1.6, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"))


def blank(ax, w, h):
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")


def table_arrays():
    """(features (N,96), manifest DataFrame) when the training files exist, else (None, None)."""
    if not HAVE_TABLE:
        return None, None
    import pandas as pd

    return np.load(FEATS)["X"], pd.read_csv(MANIFEST)


@figure
def f_cover():
    fig_, axes = plt.subplots(1, 8, figsize=(16, 2.1))
    for ax, c in zip(axes, CLASSES):
        ax.imshow(leaf(c, 1).resize((300, 300)))
        ax.axis("off")
    fig_.subplots_adjust(wspace=0.04, left=0, right=1, top=1, bottom=0)
    return save(fig_, "cover_strip.png", 150)


@figure
def f_pipeline():
    fig_, ax = plt.subplots(figsize=(11, 6.4))
    blank(ax, 110, 64)
    ax.text(0, 61, "The main line: one photo in, one verdict out", fontsize=11, fontweight="bold", color=DARK)
    ax.imshow(np.array(leaf("Anthracnose", 1).resize((160, 160))), extent=(1, 17, 36, 52), zorder=2)
    ax.add_patch(Rectangle((1, 36), 16, 16, fc="none", ec=GREEN, lw=1.5, zorder=3))
    ax.text(9, 33.3, "1. Leaf photo", ha="center", fontsize=9, fontweight="bold")
    rbox(ax, 26, 35, 24, 17, f"2. Features\n{N_FEAT} numbers\ncolour, spots,\nedges, texture", fc="#fff6e8", ec=ORANGE, bold=False)
    rbox(ax, 60, 44, 22, 9, "3a. kNN\nlooks at neighbours", fc="#eaf2fa", ec=BLUE)
    rbox(ax, 60, 34, 22, 9, "3b. XGBoost\nasks many tree questions", fc="#eaf2fa", ec=BLUE)
    rbox(ax, 91, 35, 18, 17, "4. Verdict\none of 8 classes\n+ confidence", fc=TINT, ec=DARK, bold=True)
    arrow(ax, 18, 44, 25.5, 44)
    arrow(ax, 50.5, 46, 59.5, 48.5)
    arrow(ax, 50.5, 42, 59.5, 38.5)
    arrow(ax, 82.5, 48.5, 90.5, 46)
    arrow(ax, 82.5, 38.5, 90.5, 42)
    ax.text(26, 30.5, "same 96 numbers go to both models", fontsize=8, color=GREY, style="italic")
    ax.text(0, 25, "The supporting pieces around it", fontsize=11, fontweight="bold", color=DARK)
    sup = [
        ("Leak-free split", "duplicate leaves are grouped\n(ORB + RANSAC) so a group\nnever crosses train/val/test", 0),
        ("Evaluation", "accuracy, F1, log loss,\nROC-AUC, confusion matrix,\ncross-validation", 27.5),
        ("Web app", "FastAPI server + dashboard\nshows each step of one\nreal prediction", 55),
        ("Report and slides", "built by scripts from\nmetrics.json so the\nnumbers never drift", 82.5),
    ]
    for t, d, x in sup:
        rbox(ax, x + 0.5, 3, 25, 17, "", fc="#f4f7f5", ec="#9db3a6")
        ax.text(x + 13, 17, t, ha="center", fontsize=9.5, fontweight="bold", color=DARK)
        ax.text(x + 13, 9.5, d, ha="center", va="center", fontsize=8, linespacing=1.35)
    return save(fig_, "pipeline.png")


@figure
def f_classes():
    fig_, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    for ax, c in zip(axes.ravel(), CLASSES):
        ax.imshow(leaf(c, 1))
        ax.set_title(c, fontsize=10.5, color=DARK)
        ax.axis("off")
    fig_.tight_layout()
    return save(fig_, "classes.png")


@figure
def f_pixels():
    img = leaf224("Anthracnose", 1)
    best, pos = -1, (0, 0)
    for y in range(8, 200, 6):
        for x in range(8, 200, 6):
            s = img[y : y + 6, x : x + 6].astype(float).std()
            if s > best:
                best, pos = s, (y, x)
    y, x = pos
    crop = img[y : y + 6, x : x + 6]
    fig_ = plt.figure(figsize=(11, 4.1))
    gs = fig_.add_gridspec(1, 5, width_ratios=[1.25, 1.0, 1, 1, 1], wspace=0.12)
    ax = fig_.add_subplot(gs[0])
    ax.imshow(img)
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 6, 6, fc="none", ec=RED, lw=1.8))
    ax.set_title("A 224 x 224 photo", fontsize=9)
    ax.axis("off")
    ax = fig_.add_subplot(gs[1])
    ax.imshow(crop, interpolation="nearest")
    ax.set_title("the red 6 x 6 patch,\nmagnified", fontsize=9)
    ax.axis("off")
    for k, (name, col, cm) in enumerate([("R (red)", "#c0392b", "Reds"), ("G (green)", "#1f8a5b", "Greens"), ("B (blue)", "#2272b4", "Blues")]):
        ax = fig_.add_subplot(gs[2 + k])
        ax.imshow(crop[:, :, k], cmap=cm, vmin=0, vmax=255, interpolation="nearest")
        for (i, j), v in np.ndenumerate(crop[:, :, k]):
            ax.text(j, i, int(v), ha="center", va="center", fontsize=7, color="white" if v > 150 else "black")
        ax.set_title(name, fontsize=9, color=col)
        ax.axis("off")
    return save(fig_, "pixels.png")


@figure
def f_channels():
    img = leaf224("Powdery Mildew", 1)
    fig_, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    axes[0].imshow(img)
    axes[0].set_title("Photo = R + G + B")
    for k, (n, cm) in enumerate([("Red channel", "Reds"), ("Green channel", "Greens"), ("Blue channel", "Blues")]):
        axes[k + 1].imshow(img[:, :, k], cmap=cm, vmin=0, vmax=255)
        axes[k + 1].set_title(n)
    for a in axes:
        a.axis("off")
    fig_.tight_layout()
    return save(fig_, "channels.png")


@figure
def f_splits():
    tr, va, te = SPLIT["train"], SPLIT["val"], SPLIT["test"]
    tot = tr + va + te
    fig_, ax = plt.subplots(figsize=(11, 3.3))
    blank(ax, 110, 33)
    x = 0
    for n, name, col, role in [(tr, "Train", GREEN, "practice questions"), (va, "Validation", BLUE, "mock exam"), (te, "Test", ORANGE, "final exam")]:
        w = 108 * n / tot
        ax.add_patch(Rectangle((1 + x, 14), w, 10, fc=col, ec="white", lw=2))
        ax.text(1 + x + w / 2, 19, f"{name}\n{n:,} photos ({n / tot * 100:.0f}%)", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        ax.text(1 + x + w / 2, 10.5, role, ha="center", fontsize=9, color=col, fontweight="bold")
        x += w
    ax.text(1 + 108 * tr / tot / 2, 6.5, "the model learns from these", ha="center", fontsize=8, color=GREY)
    ax.text(1 + 108 * (tr + va / 2) / tot, 6.5, "we tune settings\nand pick the model", ha="center", fontsize=8, color=GREY, va="center")
    ax.text(1 + 108 * (tr + va + te / 2) / tot, 6.5, "opened once,\nfor the final score", ha="center", fontsize=8, color=GREY, va="center")
    ax.text(1, 28, f"All {tot:,} photos, split about 70 / 15 / 15", fontsize=10, fontweight="bold", color=DARK)
    return save(fig_, "splits.png")


@figure
def f_balance():
    X, df = table_arrays()
    fig_, ax = plt.subplots(figsize=(11, 3.2))
    if df is not None:
        cnt = df.groupby(["label_name", "split"]).size().unstack(fill_value=0).reindex(CLASSES)
        bottom = np.zeros(len(CLASSES))
        for s, col in [("train", GREEN), ("val", BLUE), ("test", ORANGE)]:
            ax.bar(range(8), cnt[s].values, bottom=bottom, color=col, label=s, width=0.65)
            bottom += cnt[s].values
        ax.set_title("Photos per class, split into train / validation / test (each class keeps about the same 70/15/15 mix)")
        ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.38))
    else:
        ax.bar(range(8), [DATA["class_counts"][c] for c in CLASSES], color=GREEN, width=0.65)
        ax.set_title("Photos per class")
    ax.set_xticks(range(8), CLASSES, fontsize=8.5)
    ax.set_ylabel("photos")
    return save(fig_, "balance.png")


@figure
def f_leak_toy():
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    rng = np.random.default_rng(3)
    cols = [GREEN, BLUE, ORANGE, RED, "#7b5ea7", "#4aa3a2"]
    groups = [0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 5]
    for ax, mode in zip(axes, ["random", "grouped"]):
        blank(ax, 20, 12)
        ax.set_title("Random split: twins end up on both sides" if mode == "random" else "Grouped split: a group stays together", color=RED if mode == "random" else DARK)
        if mode == "random":
            side = [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]
        else:
            gside = {0: 0, 1: 0, 2: 1, 3: 0, 4: 0, 5: 1}
            side = [gside[g] for g in groups]
        ax.add_patch(Rectangle((0.3, 0.5), 12.4, 10, fc="#eaf6ef", ec=GREEN))
        ax.add_patch(Rectangle((13.3, 0.5), 6.4, 10, fc="#fdf1e0", ec=ORANGE))
        ax.text(6.5, 11.1, "TRAIN", ha="center", fontsize=9, color=GREEN, fontweight="bold")
        ax.text(16.5, 11.1, "TEST", ha="center", fontsize=9, color=ORANGE, fontweight="bold")
        cnt = [0, 0]
        for g, s in zip(groups, side):
            n = cnt[s]
            cnt[s] += 1
            cx = 1.6 + (n % 5) * 2.4 if s == 0 else 15.0 + (n % 2) * 3.0
            cy = 8.6 - (n // 5) * 2.7 if s == 0 else 8.6 - (n // 2) * 2.7
            ax.add_patch(Circle((cx, cy), 0.95, fc=cols[g], ec="white", lw=1.5))
        if mode == "random":
            ax.text(10, 0.0, "same colour = photos of the same leaf", ha="center", fontsize=8, color=GREY)
    fig_.tight_layout()
    return save(fig_, "leak_toy.png")


def _orb_pair():
    """A real pair of photos of one leaf (from the saved groups) plus the ORB matches that RANSAC accepted."""
    import cv2
    import pandas as pd

    df = pd.read_csv(MANIFEST)
    orb = cv2.ORB_create(1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    best = None
    for _, g in df.groupby("group"):
        if len(g) < 2 or len(g) > 4:
            continue
        idx = list(g.index)
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                pa, pb = df.filepath[idx[a]], df.filepath[idx[b]]
                if Path(pa).read_bytes() == Path(pb).read_bytes():
                    continue
                ia, ib = cv2.imread(pa, 0), cv2.imread(pb, 0)
                ka, da = orb.detectAndCompute(ia, None)
                kb, db = orb.detectAndCompute(ib, None)
                if da is None or db is None or len(ka) < 50 or len(kb) < 50:
                    continue
                good = [m[0] for m in bf.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
                if len(good) < 40:
                    continue
                src = np.float32([ka[m.queryIdx].pt for m in good])
                dst = np.float32([kb[m.trainIdx].pt for m in good])
                _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
                n_in = int(mask.sum()) if mask is not None else 0
                score = n_in if 60 <= n_in <= 150 else 0
                if score and (best is None or score > best[0]):
                    best = (score, pa, pb, ka, kb, good, mask, len(good), n_in)
        if best and best[0] > 110:
            break
    return best


@figure
def f_orb():
    import cv2

    if not HAVE_TABLE or not HAVE_RAW:
        src = ROOT / "artifacts" / "report_figures" / "duplicate_pair.png"
        if src.exists():
            shutil.copy(src, FIGDIR / "orb_matches.png")
            return "orb_matches.png"
        return None
    best = _orb_pair()
    if best is None:
        return None
    _, pa, pb, ka, kb, good, mask, n_good, n_in = best
    ia, ib = cv2.cvtColor(cv2.imread(pa), cv2.COLOR_BGR2RGB), cv2.cvtColor(cv2.imread(pb), cv2.COLOR_BGR2RGB)
    inl = [m for m, k in zip(good, mask.ravel()) if k]
    res = cv2.drawMatches(ia, ka, ib, kb, inl[:60], None, matchColor=(31, 138, 91), singlePointColor=(217, 131, 31),
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    fig_, ax = plt.subplots(figsize=(11, 3.9))
    ax.imshow(res)
    ax.axis("off")
    ax.set_title(f"Two different photo files of one leaf. ORB found {len(ka)} and {len(kb)} keypoints; {n_good} look alike, "
                 f"{n_in} agree on one rotate/zoom/shift (RANSAC)", fontsize=9)
    V["orb_pair"] = f"{n_in} agreeing matches (the guide's rule needs at least {MIN_INLIERS})"
    return save(fig_, "orb_matches.png")


@figure
def f_group_sizes():
    X, df = table_arrays()
    if df is None or "group" not in df:
        return None
    sizes = df.groupby("group").size()
    vc = sizes.value_counts().sort_index()
    fig_, ax = plt.subplots(figsize=(8.5, 3.0))
    ax.bar(vc.index.astype(str), vc.values, color=GREEN, width=0.7)
    for i, (k, v) in enumerate(vc.items()):
        ax.text(i, v, f" {v}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("photos of the same leaf (group size)")
    ax.set_ylabel("number of groups")
    ax.set_title(f"{len(sizes):,} groups for {len(df):,} photos: most leaves appear once, some up to {int(sizes.max())} times")
    V["g_single"] = f"{int((sizes == 1).sum()):,}"
    V["g_multi"] = f"{int((sizes > 1).sum()):,}"
    V["g_max"] = str(int(sizes.max()))
    return save(fig_, "group_sizes.png")


@figure
def f_unionfind():
    fig_, axes = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1.1, 1.1, 1]})
    pos = {"A": (1, 3), "B": (3, 3.6), "C": (5, 3), "D": (1, 1), "E": (3, 1.4), "F": (5, 1.2)}
    for ax, title, edges, cols in [
        (axes[0], "1. Six photos, no links yet", [], {}),
        (axes[1], "2. ORB verified A-B, B-C, D-E", [("A", "B"), ("B", "C"), ("D", "E")], {"A": GREEN, "B": GREEN, "C": GREEN, "D": BLUE, "E": BLUE}),
    ]:
        blank(ax, 6, 4.6)
        ax.set_title(title, fontsize=9)
        for a, b in edges:
            ax.plot(*zip(pos[a], pos[b]), color=GREY, lw=2, zorder=1)
        for n, (x, y) in pos.items():
            ax.add_patch(Circle((x, y), 0.42, fc=cols.get(n, "#d8dfdb"), ec="white", lw=2, zorder=2))
            ax.text(x, y, n, ha="center", va="center", color="white" if n in cols else INK, fontweight="bold", zorder=3)
    ax = axes[2]
    blank(ax, 6, 4.6)
    ax.set_title("3. Groups = connected photos", fontsize=9)
    for i, (t, c) in enumerate([("group 1: A, B, C", GREEN), ("group 2: D, E", BLUE), ("group 3: F (alone)", GREY)]):
        rbox(ax, 0.4, 3.2 - i * 1.25, 5.2, 0.8, t, fc="white", ec=c, fs=9, bold=True)
    fig_.tight_layout()
    return save(fig_, "unionfind.png")


@figure
def f_dedup_flow():
    fig_, ax = plt.subplots(figsize=(11, 2.6))
    blank(ax, 110, 26)
    steps = [
        ("4,000 photos\n+ 96 features each", "#fff6e8", ORANGE),
        ("Cheap guess:\n40 most similar photos\n(cosine, same class)", "#eaf2fa", BLUE),
        ("Check each guess:\nmd5 identical? or\nORB + RANSAC >= 30", TINT, GREEN),
        ("Union-find joins\nverified pairs\ninto groups", TINT, GREEN),
        ("Split whole groups\n70 / 15 / 15\nper class", "#fdf1e0", ORANGE),
    ]
    for i, (t, fc, ec) in enumerate(steps):
        x = 1 + i * 21.8
        rbox(ax, x, 5, 18, 16, t, fc=fc, ec=ec, fs=8.5)
        if i < 4:
            arrow(ax, x + 18.5, 13, x + 21.3, 13)
    return save(fig_, "dedup_flow.png")


V.update({"orb_pair": ""})


# ---- "What kind of problem is this?" figures ----
@figure
def f_ml_types():
    fig_, ax = plt.subplots(figsize=(11, 3.6))
    blank(ax, 110, 36)
    cols = [
        ("Supervised", "learn from examples\nthat come WITH answers", "photo + label\n'Anthracnose'", GREEN, "#e8f4ee", "OUR PROJECT"),
        ("Unsupervised", "find structure in data\nthat has NO answers", "photos only: group\nsimilar leaves together", BLUE, "#eaf2fa", ""),
        ("Reinforcement", "an agent tries actions and\ngets rewards or penalties", "robot learns to\nwin a game by trial", ORANGE, "#fdf1e0", ""),
    ]
    for i, (t, d, e, c, fc, tagt) in enumerate(cols):
        x = 1 + i * 36.5
        rbox(ax, x, 4, 34, 28, "", fc=fc, ec=c, lw=2 if tagt else 1.2)
        ax.text(x + 17, 28, t, ha="center", fontsize=11, fontweight="bold", color=c)
        ax.text(x + 17, 20.5, d, ha="center", va="center", fontsize=8.8, linespacing=1.4)
        ax.text(x + 17, 10, "example: " + e, ha="center", va="center", fontsize=8.3, color=GREY, linespacing=1.4)
        if tagt:
            ax.text(x + 17, 1.5, tagt, ha="center", fontsize=8.5, color=GREEN, fontweight="bold")
    return save(fig_, "ml_types.png")


@figure
def f_reg_clf():
    rng = np.random.default_rng(1)
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    x = rng.uniform(1, 9, 30)
    y = 0.8 * x + 1 + rng.normal(0, 0.8, 30)
    axes[0].scatter(x, y, color=BLUE, s=22)
    axes[0].set_title("Regression: the answer is a NUMBER")
    axes[0].set_xlabel("leaf length (cm)")
    axes[0].set_ylabel("leaf area (cm$^2$), a number")
    axes[0].annotate("predict 7.4 for a new leaf", xy=(7, 6.6), xytext=(1.2, 7.8), arrowprops=dict(arrowstyle="->", color=GREY), fontsize=8.5)
    a = rng.normal([2.5, 2.5], 0.9, (25, 2))
    b = rng.normal([6.5, 6.5], 0.9, (25, 2))
    c = rng.normal([6.5, 2.5], 0.9, (25, 2))
    for pts, col, n in [(a, GREEN, "Healthy"), (b, RED, "Anthracnose"), (c, ORANGE, "Sooty Mould")]:
        axes[1].scatter(pts[:, 0], pts[:, 1], color=col, s=22, label=n)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_title("Classification: the answer is a CATEGORY")
    axes[1].set_xlabel("feature 1 (for example % dark pixels)")
    axes[1].set_ylabel("feature 2")
    fig_.tight_layout()
    return save(fig_, "reg_clf.png")


@figure
def f_linreg():
    x = np.array([1.0, 2, 3, 4, 5, 6])
    y = np.array([2.1, 2.9, 4.2, 4.8, 6.3, 6.9])
    slope, icpt = np.polyfit(x, y, 1)
    V["lin_slope"], V["lin_icpt"] = f"{slope:.2f}", f"{icpt:.2f}"
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    ax = axes[0]
    ax.scatter(x, y, color=BLUE, zorder=3)
    xs = np.linspace(0.5, 6.5, 10)
    ax.plot(xs, slope * xs + icpt, color=GREEN, lw=2, label=f"best line: y = {slope:.2f}x + {icpt:.2f}")
    for xi, yi in zip(x, y):
        ax.plot([xi, xi], [yi, slope * xi + icpt], color=RED, lw=1.5)
    ax.set_title("Linear regression: draw the line with the smallest leftovers")
    ax.set_xlabel("x (input)")
    ax.set_ylabel("y (number to predict)")
    ax.legend(frameon=False, loc="upper left")
    ax.text(4.1, 2.3, "red bars = errors (residuals)\nthe fit makes the sum of their\nsquares as small as possible", fontsize=8, color=RED)
    ax = axes[1]
    z = np.linspace(-7, 7, 200)
    ax.plot(z, 1 / (1 + np.exp(-z)), color=GREEN, lw=2.2)
    ax.axhline(0.5, color=GREY, ls=":")
    ax.axvline(0, color=GREY, ls=":")
    ax.set_title("Logistic regression: the sigmoid squeezes any score into 0..1")
    ax.set_xlabel("score z = w1*x1 + w2*x2 + ... + b")
    ax.set_ylabel("probability of class 'yes'")
    for zz in (-4, 0, 3):
        ax.scatter([zz], [1 / (1 + np.exp(-zz))], color=ORANGE, zorder=3)
        ax.text(zz + 0.3, 1 / (1 + np.exp(-zz)) - 0.08, f"{1 / (1 + np.exp(-zz)):.2f}", fontsize=8)
    fig_.tight_layout()
    return save(fig_, "linreg_logreg.png")


@figure
def f_label_types():
    fig_, ax = plt.subplots(figsize=(11, 2.7))
    blank(ax, 110, 27)
    items = [
        ("Binary", "2 possible answers,\npick exactly 1", "sick  or  healthy", GREEN),
        ("Multi-class", "3 or more answers,\npick exactly 1", "one of our 8 classes", BLUE),
        ("Multi-label", "several tags can be\nTRUE at the same time", "leaf has anthracnose\nAND weevil damage", ORANGE),
    ]
    for i, (t, d, e, c) in enumerate(items):
        x = 1 + i * 36.5
        rbox(ax, x, 2, 34, 22, "", fc="white", ec=c, lw=2 if i == 1 else 1.2)
        ax.text(x + 17, 20.5, t + ("   (ours)" if i == 1 else ""), ha="center", fontsize=10.5, fontweight="bold", color=c)
        ax.text(x + 17, 13, d, ha="center", va="center", fontsize=8.6, linespacing=1.4)
        ax.text(x + 17, 6, e, ha="center", va="center", fontsize=8.3, color=GREY, linespacing=1.4)
    return save(fig_, "label_types.png")


@figure
def f_model_fit():
    fig_, ax = plt.subplots(figsize=(11, 2.9))
    blank(ax, 110, 29)
    rbox(ax, 1, 9, 22, 12, f"input\n{N_FEAT} numbers", fc="#fff6e8", ec=ORANGE)
    rbox(ax, 36, 17, 30, 8, "kNN  (classifier)", fc="#eaf2fa", ec=BLUE, bold=True)
    rbox(ax, 36, 5, 30, 8, "XGBoost  (classifier)", fc="#eaf2fa", ec=BLUE, bold=True)
    rbox(ax, 82, 9, 27, 12, "output: ONE of 8\nlabels (a category)", fc=TINT, ec=DARK, bold=True)
    for yy in (21, 9):
        arrow(ax, 23.5, 15, 35.5, yy)
        arrow(ax, 66.5, yy, 81.5, 15)
    ax.text(51, 28, "Both can also do regression (KNeighborsRegressor, XGBRegressor), but here they are used as classifiers.", ha="center", fontsize=8, color=GREY, style="italic")
    return save(fig_, "model_fit.png")


@figure
def f_mse_vs_acc():
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.0))
    ax = axes[0]
    ax.bar(["true\nclass 2", "model says\nclass 3"], [2, 3], color=[GREEN, RED], width=0.5)
    ax.set_title("Labels are names, not quantities", fontsize=9.5)
    ax.text(0.5, 3.3, "'3 is close to 2' means nothing\nwhen 2 = Die Back and 3 = Gall Midge", ha="center", fontsize=8.3, color=RED)
    ax.set_ylim(0, 4.6)
    ax.set_ylabel("arbitrary class number")
    ax = axes[1]
    blank(ax, 10, 6)
    ax.set_title("Classification only asks: right or wrong?", fontsize=9.5)
    for i, (t, ok) in enumerate([("Anthracnose -> Anthracnose", True), ("Gall Midge -> Sooty Mould", False), ("Healthy -> Healthy", True)]):
        rbox(ax, 0.5, 4.2 - i * 1.7, 9, 1.1, ("correct   " if ok else "wrong   ") + t, fc="#e8f4ee" if ok else "#fbe9e7", ec=GREEN if ok else RED, fs=8.5)
    fig_.tight_layout()
    return save(fig_, "mse_vs_acc.png")


# ---- Chapter 5: features ----
@figure
def f_colorspaces():
    import cv2

    img = leaf224("Anthracnose", 1)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    fig_, axes = plt.subplots(2, 4, figsize=(11, 5.5))
    axes[0, 0].imshow(img)
    axes[0, 0].set_title("Photo (RGB)")
    axes[0, 1].imshow(hsv[:, :, 0], cmap="hsv", vmin=0, vmax=180)
    axes[0, 1].set_title("H: hue (which colour)\n0..180 in OpenCV")
    axes[0, 2].imshow(hsv[:, :, 1], cmap="Greens", vmin=0, vmax=255)
    axes[0, 2].set_title("S: saturation\n(how strong the colour)")
    axes[0, 3].imshow(hsv[:, :, 2], cmap="gray", vmin=0, vmax=255)
    axes[0, 3].set_title("V: value (how bright)")
    axes[1, 0].imshow(lab[:, :, 0], cmap="gray")
    axes[1, 0].set_title("Lab: L (lightness)")
    axes[1, 1].imshow(lab[:, :, 1], cmap="PiYG_r")
    axes[1, 1].set_title("Lab: a (green <-> red)")
    axes[1, 2].imshow(lab[:, :, 2], cmap="YlGnBu_r")
    axes[1, 2].set_title("Lab: b (blue <-> yellow)")
    ax = fig_.add_subplot(2, 4, 8, projection="polar")
    axes[1, 3].axis("off")
    th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    import colorsys

    ax.bar(th, np.ones(16), width=2 * np.pi / 16, color=[colorsys.hsv_to_rgb(i / 16, 1, 1) for i in range(16)], edgecolor="white", bottom=0.35)
    ax.set_yticks([])
    ax.set_xticks(th[::4] + np.pi / 16)
    ax.set_xticklabels(["bin 0\n(red)", "bin 4\n(yellow-green)", "bin 8\n(cyan)", "bin 12\n(purple)"], fontsize=7)
    ax.set_title("Hue wheel cut into the\n16 bins we use", fontsize=9, pad=8)
    for a in axes.ravel():
        if a.get_visible():
            a.set_xticks([])
            a.set_yticks([])
    fig_.tight_layout()
    return save(fig_, "colorspaces.png")


def _feat_row(img_pil) -> np.ndarray:
    from src.features import extract_features

    return extract_features(img_pil)[0]


@figure
def f_hue_hist():
    X, df = table_arrays()
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 1.3]})
    import colorsys

    row = _feat_row(leaf("Healthy", 1))[:16]
    axes[0].bar(range(16), row, color=[colorsys.hsv_to_rgb(i / 16 * 0.999, 0.85, 0.9) for i in range(16)], edgecolor="#555", lw=0.4)
    axes[0].set_title("One healthy leaf: share of pixels per hue bin")
    axes[0].set_xlabel("hue bin 0..15 (features hsv_hue_bin_00 ... 15)")
    axes[0].set_ylabel("share of pixels")
    ax = axes[1]
    for c, col in [("Healthy", GREEN), ("Sooty Mould", "#444"), ("Powdery Mildew", BLUE), ("Die Back", ORANGE)]:
        if df is not None:
            v = X[(df.label_name == c).to_numpy(), :16].mean(axis=0)
        else:
            v = _feat_row(leaf(c, 1))[:16]
        ax.plot(range(16), v, marker="o", ms=3.5, color=col, label=c)
    ax.set_title("Average hue histogram per class" + (" (all photos)" if df is not None else " (one leaf each)"))
    ax.set_xlabel("hue bin")
    ax.legend(frameon=False, fontsize=8)
    fig_.tight_layout()
    return save(fig_, "hue_hist.png")


@figure
def f_stats():
    from scipy.stats import skew

    x = np.linspace(-4, 8, 400)
    g = lambda m, s: np.exp(-((x - m) ** 2) / (2 * s * s)) / (s * np.sqrt(2 * np.pi))
    fig_, axes = plt.subplots(1, 3, figsize=(11, 2.9), sharey=True)
    axes[0].plot(x, g(0, 1), color=GREEN, lw=2, label="mean 0")
    axes[0].plot(x, g(3, 1), color=ORANGE, lw=2, label="mean 3")
    axes[0].set_title("Mean: where the middle is")
    axes[1].plot(x, g(1.5, 0.6), color=GREEN, lw=2, label="std 0.6")
    axes[1].plot(x, g(1.5, 1.6), color=ORANGE, lw=2, label="std 1.6")
    axes[1].set_title("Std: how spread out")
    rng = np.random.default_rng(0)
    right = rng.gamma(2.0, 1.0, 20000) - 2
    left = -right
    for d, col, n in [(right, ORANGE, "tail to the right"), (left, GREEN, "tail to the left")]:
        h, e = np.histogram(d, bins=60, range=(-8, 8), density=True)
        axes[2].plot((e[1:] + e[:-1]) / 2, h, color=col, lw=2, label=f"{n}: skew {skew(d):+.1f}")
    axes[2].set_title("Skew: which way it leans")
    for a in axes:
        a.legend(frameon=False, fontsize=8)
        a.set_yticks([])
    fig_.tight_layout()
    return save(fig_, "stats_toy.png")


@figure
def f_veg():
    fig_, axes = plt.subplots(2, 3, figsize=(11, 6.0))
    for r, c in enumerate(["Healthy", "Sooty Mould"]):
        img = leaf224(c, 1).astype(np.float32) / 255.0
        R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        exg = 2 * G - R - B
        ngrdi = (G - R) / (G + R + 1e-6)
        axes[r, 0].imshow(img)
        axes[r, 0].set_title(c)
        im = axes[r, 1].imshow(exg, cmap="YlGn", vmin=-0.2, vmax=0.8)
        axes[r, 1].set_title(f"Excess green = 2G - R - B\nmean {exg.mean():.3f}", fontsize=9)
        axes[r, 2].imshow(ngrdi, cmap="YlGn", vmin=-0.2, vmax=0.5)
        axes[r, 2].set_title(f"NGRDI = (G - R) / (G + R)\nmean {ngrdi.mean():.3f}", fontsize=9)
        for a in axes[r]:
            a.axis("off")
    fig_.tight_layout()
    return save(fig_, "vegetation.png")


def spot_masks(img: np.ndarray):
    import cv2

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return {
        "dark": val < 55,
        "white": (sat < 45) & (val > 180),
        "brown": (hue >= 5) & (hue < 20) & (sat > 70) & (val > 40),
        "yellow": (hue >= 20) & (hue < 35) & (sat > 70) & (val > 80),
        "green": (hue >= 35) & (hue < 90) & (sat > 40),
    }


@figure
def f_spots():
    from src.features import extract_features

    picks = [("dark", "Sooty Mould", "dark_lesion_pct"), ("white", "Powdery Mildew", "white_mildew_pct"), ("brown", "Anthracnose", "brown_spot_pct"),
             ("yellow", "Bacterial Canker", "yellow_pct"), ("green", "Healthy", None)]
    fig_, axes = plt.subplots(2, 5, figsize=(11, 4.6))
    for k, (name, cls, tel) in enumerate(picks):
        pil = leaf(cls, 1)
        img = np.array(pil.convert("RGB").resize((224, 224), Image.BILINEAR))
        m = spot_masks(img)[name]
        if tel:  # the picture must agree with the real feature code
            assert abs(m.mean() * 100 - extract_features(pil)[1][tel]) < 0.02, (name, m.mean() * 100)
        axes[0, k].imshow(img)
        axes[0, k].set_title(cls, fontsize=9)
        ov = img.copy()
        ov[m] = (255, 0, 255) if name != "green" else (255, 0, 255)
        axes[1, k].imshow(ov)
        axes[1, k].set_title(f"{name} pixels: {m.mean() * 100:.1f}%\n(pink = counted)", fontsize=9)
        axes[0, k].axis("off")
        axes[1, k].axis("off")
    fig_.tight_layout()
    return save(fig_, "spots.png")


@figure
def f_edges():
    import cv2

    img = leaf224("Cutting Weevil", 1)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    sob = np.hypot(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    can = cv2.Canny(gray, 80, 180)
    fig_, axes = plt.subplots(1, 4, figsize=(11, 3.1))
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("Grey image")
    axes[1].imshow(sob, cmap="magma")
    axes[1].set_title(f"Sobel: slope strength\nmean {sob.mean() / 255:.3f}", fontsize=9)
    axes[2].imshow(np.abs(lap), cmap="magma", vmax=np.percentile(np.abs(lap), 99))
    axes[2].set_title(f"Laplacian (variance/1000)\n= {lap.var() / 1000:.3f}", fontsize=9)
    axes[3].imshow(can, cmap="gray")
    axes[3].set_title(f"Canny: thin edge lines\nedge pixels {np.mean(can > 0) * 100:.1f}%", fontsize=9)
    for a in axes:
        a.axis("off")
    fig_.tight_layout()
    return save(fig_, "edges.png")


@figure
def f_lbp():
    import cv2
    from src.features import _LBP_TABLE

    nb = np.array([[6, 5, 2], [7, 6, 1], [9, 8, 7]])
    centre = nb[1, 1]
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = [int(nb[1 + dy, 1 + dx] >= centre) for dy, dx in shifts]
    codev = sum(b << i for i, b in enumerate(bits))
    cls = int(_LBP_TABLE[codev])
    V["lbp_bits"] = "".join(str(b) for b in bits[::-1])
    V["lbp_code"] = str(codev)
    V["lbp_class"] = str(cls)
    fig_ = plt.figure(figsize=(11, 3.7))
    gs = fig_.add_gridspec(1, 4, width_ratios=[1, 1, 1.2, 1.3], wspace=0.25)
    ax = fig_.add_subplot(gs[0])
    ax.imshow(np.zeros((3, 3)), cmap="Greys", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(nb):
        ax.text(j, i, v, ha="center", va="center", fontsize=14, color=RED if (i, j) == (1, 1) else INK, fontweight="bold")
    ax.add_patch(Rectangle((0.5, 0.5), 1, 1, fc="#fdecea", ec=RED, lw=2))
    for (i, j), v in np.ndenumerate(nb):
        ax.text(j, i, v, ha="center", va="center", fontsize=14, color=RED if (i, j) == (1, 1) else INK, fontweight="bold")
    ax.set_title("1. 3x3 grey values\n(centre = 6)", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax = fig_.add_subplot(gs[1])
    ax.imshow(np.zeros((3, 3)), cmap="Greys", vmin=0, vmax=1)
    for i, (dy, dx) in enumerate(shifts):
        ax.text(1 + dx, 1 + dy, f"{bits[i]}", ha="center", va="center", fontsize=15, color=GREEN if bits[i] else RED, fontweight="bold")
        ax.text(1 + dx + 0.33, 1 + dy - 0.33, f"b{i}", fontsize=6.5, color=GREY, ha="center")
    ax.text(1, 1, "x", ha="center", va="center", color=GREY)
    ax.set_title("2. neighbour >= centre?\n1 = yes, 0 = no", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax = fig_.add_subplot(gs[2])
    blank(ax, 10, 10)
    ax.text(5, 8.6, "3. Read the bits b7..b0", ha="center", fontsize=9, fontweight="bold")
    ax.text(5, 6.9, V["lbp_bits"], ha="center", fontsize=18, family="DejaVu Sans Mono", color=DARK)
    ax.text(5, 5.0, f"= {codev} (a number 0..255)", ha="center", fontsize=10)
    trans = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
    ax.text(5, 3.2, f"0/1 changes around the ring: {trans}", ha="center", fontsize=9)
    ax.text(5, 1.5, f"-> 'uniform' pattern, class {cls}\n(= number of 1s: {sum(bits)})" if trans <= 2 else f"-> messy pattern, class 9", ha="center", fontsize=9, color=GREEN)
    img = leaf224("Powdery Mildew", 1)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    centre_ = gray[1:-1, 1:-1]
    cd = np.zeros_like(centre_, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(shifts):
        nbh = gray[1 + dy : gray.shape[0] - 1 + dy, 1 + dx : gray.shape[1] - 1 + dx]
        cd |= (nbh >= centre_).astype(np.uint8) << bit
    classes = _LBP_TABLE[cd]
    ax = fig_.add_subplot(gs[3])
    ax.imshow(classes, cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
    ax.set_title("4. Every pixel gets a class\n(0-9); we count them", fontsize=9)
    ax.axis("off")
    return save(fig_, "lbp.png")


@figure
def f_grid():
    import cv2

    img = leaf224("Gall Midge", 1)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1, 1.1]})
    axes[0].imshow(img)
    for k in (1, 2):
        axes[0].axhline(k * 74.67 - 0.5, color="white", lw=2)
        axes[0].axvline(k * 74.67 - 0.5, color="white", lw=2)
    axes[0].set_title("The photo cut into 3 x 3 = 9 tiles")
    axes[0].axis("off")
    step = 224 // 3
    means = np.array([[lab[y * step : (y + 1) * step, x * step : (x + 1) * step, 1].mean() for x in range(3)] for y in range(3)])
    axes[1].imshow(means, cmap="PiYG_r")
    for (i, j), v in np.ndenumerate(means):
        axes[1].text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=12, fontweight="bold")
    axes[1].set_title("Average Lab 'a' (green<->red) per tile\n(+ the same for L and b: 9 x 3 = 27 numbers)", fontsize=9)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    fig_.tight_layout()
    return save(fig_, "grid27.png")


@figure
def f_feature_strip():
    from src.features import get_feature_groups

    groups = get_feature_groups()
    fig_ = plt.figure(figsize=(11, 3.9))
    ax = fig_.add_axes([0.1, 0.78, 0.88, 0.14])
    ax.set_xlim(0, N_FEAT)
    ax.set_ylim(0, 1)
    ax.axis("off")
    x = 0
    for g, n in FEAT["groups"].items():
        ax.add_patch(Rectangle((x, 0.1), n, 0.8, fc=GROUP_COLOURS[g], ec="white", lw=1.5))
        ax.text(x + n / 2, 0.5, f"{g.replace('_', chr(10))}\n{n}" if n > 8 else str(n), ha="center", va="center", color="white", fontsize=6.3 if n > 8 else 7, fontweight="bold")
        x += n
    rows = [_feat_row(leaf(c, 1)) for c in CLASSES]
    A = np.stack(rows)
    X, df = table_arrays()
    ref = X if X is not None else A
    z = (A - ref.mean(0)) / (ref.std(0) + 1e-9)
    ax2 = fig_.add_axes([0.1, 0.06, 0.88, 0.66])
    ax2.imshow(np.clip(z, -3, 3), cmap="PRGn", aspect="auto", vmin=-3, vmax=3, interpolation="nearest")
    ax2.set_yticks(range(8), CLASSES, fontsize=8)
    ax2.set_xticks([0, 15, 31, 47, 63, 79, 95], ["1", "16", "32", "48", "64", "80", "96"], fontsize=7)
    ax2.set_xlabel("feature number (the 96 columns; colour = how unusual the value is, after standardising)", fontsize=8)
    return save(fig_, "feature_strip.png")


@figure
def f_zscore():
    X, df = table_arrays()
    if X is None:
        X = np.stack([_feat_row(leaf(c, i)) for c in CLASSES for i in (1, 2)])
    from src.features import get_feature_names

    sd = X.std(0)
    names = get_feature_names()
    order = np.argsort(sd)
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].bar(range(len(sd)), sd[order], color=[GROUP_COLOURS[g] for g in np.array(__import__("src.features", fromlist=["x"]).get_feature_groups())[order]], width=1.0)
    axes[0].set_yscale("log")
    axes[0].set_title("Before: spread (std) of each of the 96 features\n(log scale; some features are 1000x bigger than others)", fontsize=9)
    axes[0].set_xlabel("features, sorted by spread")
    axes[0].set_ylabel("standard deviation")
    axes[1].bar(range(len(sd)), np.ones(len(sd)), color=GREEN, width=1.0)
    axes[1].set_ylim(0, 1.6)
    axes[1].set_title("After StandardScaler: every feature has std = 1\n(so each one gets a fair say in a distance)", fontsize=9)
    axes[1].set_xlabel("features")
    fig_.tight_layout()
    V["sd_ratio"] = f"{sd.max() / max(sd.min(), 1e-12):,.0f}"
    V["sd_max_name"] = names[int(np.argmax(sd))]
    V["sd_min_name"] = names[int(np.argmin(sd))]
    return save(fig_, "zscore.png")


# ---- Chapter 6: kNN ----
@figure
def f_knn_toy():
    from sklearn.neighbors import KNeighborsClassifier

    rng = np.random.default_rng(4)
    ang = rng.uniform(0, 2 * np.pi, 8)
    rad = rng.uniform(0.7, 1.9, 8)
    A = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    noise_b = np.array([[0.35, -0.2]])
    ang = rng.uniform(0, 2 * np.pi, 40)
    rad = rng.uniform(2.1, 4.2, 40)
    B = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    pts = np.vstack([A, noise_b, B])
    lab = np.array([0] * 8 + [1] * 41)
    q = np.array([[0.0, 0.0]])
    fig_, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    verdicts = []
    for ax, k in zip(axes, [1, 5, 21]):
        knn = KNeighborsClassifier(n_neighbors=k).fit(pts, lab)
        d, idx = knn.kneighbors(q)
        votes = np.bincount(lab[idx[0]], minlength=2)
        verdict = int(np.argmax(votes))
        verdicts.append(verdict)
        ax.scatter(*pts[lab == 0].T, color=GREEN, s=30, label="class A (Healthy)")
        ax.scatter(*pts[lab == 1].T, color=ORANGE, s=30, label="class B (Sooty Mould)")
        ax.scatter(*pts[idx[0]].T, s=110, facecolors="none", edgecolors=INK, lw=1.6)
        ax.add_patch(Circle(q[0], d[0].max(), fc="none", ec=GREY, ls="--"))
        ax.scatter(*q.T, marker="*", s=240, color=RED, zorder=5)
        ax.set_title(f"k = {k}: votes A={votes[0]}, B={votes[1]}\nverdict: class {'AB'[verdict]}", fontsize=9.5, color=GREEN if verdict == 0 else ORANGE)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    V["knn_toy"] = ", ".join(f"k={k}: class {'AB'[v]}" for k, v in zip([1, 5, 21], verdicts))
    fig_.tight_layout()
    return save(fig_, "knn_toy.png")


@figure
def f_distances():
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    P, Q = np.array([1, 2]), np.array([4, 6])
    ax.plot(*zip(P, Q), color=GREEN, lw=2.5, label=f"Euclidean = {np.linalg.norm(P - Q):.1f}  (straight line)")
    ax.plot([1, 4, 4], [2, 2, 6], color=ORANGE, lw=2.5, label=f"Manhattan = {np.abs(P - Q).sum()}  (3 across + 4 up)")
    ax.scatter(*zip(P, Q), color=INK, zorder=3)
    ax.text(0.7, 1.4, "P (1, 2)")
    ax.text(4.1, 6.15, "Q (4, 6)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax.set_xlim(0, 6)
    ax.set_ylim(0.5, 7.3)
    ax.set_title("Two ways to measure 'how far apart'")
    ax.set_aspect("equal")
    ax = axes[1]
    a, b, c = np.array([3, 1]), np.array([6, 2]), np.array([1, 3])
    cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    for v, col, n in [(a, GREEN, "a"), (b, BLUE, "b"), (c, ORANGE, "c")]:
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=2.4))
        ax.text(v[0] + 0.1, v[1] + 0.2, f"{n} {tuple(int(x) for x in v)}", color=col, fontsize=9)
    ax.set_xlim(0, 7.5)
    ax.set_ylim(0, 4)
    ax.set_title(f"Cosine: compare DIRECTIONS only\ncos(a,b) = {cos(a, b):.2f} (same way)   cos(a,c) = {cos(a, c):.2f}", fontsize=9.5)
    V["cos_ab"], V["cos_ac"] = f"{cos(a, b):.2f}", f"{cos(a, c):.2f}"
    fig_.tight_layout()
    return save(fig_, "distances.png")


@figure
def f_bias_variance():
    from sklearn.datasets import make_moons
    from sklearn.neighbors import KNeighborsClassifier

    Xs, ys = make_moons(300, noise=0.32, random_state=3)
    Xt, yt = Xs[:200], ys[:200]
    Xv, yv = Xs[200:], ys[200:]
    fig_, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    gx, gy = np.meshgrid(np.linspace(-1.8, 2.8, 250), np.linspace(-1.5, 2.0, 250))
    for ax, k in zip(axes[:2], [1, 25]):
        m = KNeighborsClassifier(n_neighbors=k).fit(Xt, yt)
        z = m.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        ax.contourf(gx, gy, z, levels=[-0.5, 0.5, 1.5], colors=["#e3f1e9", "#fdebd2"])
        ax.scatter(*Xt[yt == 0].T, color=GREEN, s=14)
        ax.scatter(*Xt[yt == 1].T, color=ORANGE, s=14)
        ax.set_title(f"k = {k}: train {m.score(Xt, yt) * 100:.0f}%, unseen {m.score(Xv, yv) * 100:.0f}%", fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
    ks = list(range(1, 60))
    tr = [KNeighborsClassifier(n_neighbors=k).fit(Xt, yt).score(Xt, yt) for k in ks]
    va = [KNeighborsClassifier(n_neighbors=k).fit(Xt, yt).score(Xv, yv) for k in ks]
    axes[2].plot(ks, np.array(tr) * 100, color=GREEN, label="train accuracy")
    axes[2].plot(ks, np.array(va) * 100, color=BLUE, label="unseen accuracy")
    axes[2].set_xlabel("k")
    axes[2].set_title("Toy data: k = 1 memorises the training set", fontsize=9.5)
    axes[2].legend(frameon=False, fontsize=8)
    fig_.tight_layout()
    return save(fig_, "bias_variance.png")


@figure
def f_knn_curve():
    k = np.array(SW["k"])
    cv, sd, va = np.array(SW["cv_acc"]) * 100, np.array(SW["cv_std"]) * 100, np.array(SW["val_acc"]) * 100
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.fill_between(k, cv - sd, cv + sd, color=ORANGE, alpha=0.18)
    ax.plot(k, cv, color=ORANGE, lw=2, label="cross-validation (training photos, grouped folds)")
    ax.plot(k, va, color=BLUE, lw=2, label="validation split")
    ax.axvline(BEST_K, color=GREY, ls=":")
    ax.text(BEST_K + 0.6, ax.get_ylim()[0] + 0.3, f"chosen k = {BEST_K}", fontsize=8.5, color=GREY)
    ax.set_xlabel("step = k (number of neighbours)")
    ax.set_ylabel("accuracy (%)")
    ax.set_title(f"kNN accuracy at each of the {len(k)} steps")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    axes[1].bar(k, SW["step_sec"], color=GREEN, width=0.8)
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("seconds")
    axes[1].set_title(f"Time per step (about {np.mean(SW['step_sec']):.1f} s each)")
    fig_.tight_layout()
    return save(fig_, "knn_curve.png")


@figure
def f_curse():
    rng = np.random.default_rng(0)
    dims = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500]
    ratio = []
    for d in dims:
        pts = rng.random((400, d))
        q = rng.random((1, d))
        dist = np.linalg.norm(pts - q, axis=1)
        ratio.append(dist.min() / dist.max())
    fig_, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.plot(dims, ratio, marker="o", color=GREEN)
    ax.set_xscale("log")
    ax.set_xlabel("number of features (dimensions)")
    ax.set_ylabel("nearest / farthest distance")
    ax.set_title("Curse of dimensionality: with many features,\nthe nearest point is almost as far as the farthest", fontsize=9)
    ax.axvline(N_FEAT, color=GREY, ls=":")
    ax.text(N_FEAT * 1.08, 0.12, f"our {N_FEAT}", fontsize=8, color=GREY)
    fig_.tight_layout()
    return save(fig_, "curse.png")


@figure
def f_knn_flow():
    fig_, ax = plt.subplots(figsize=(11, 2.4))
    blank(ax, 110, 24)
    steps = ["New leaf:\n96 numbers", "Standardise\n(same z-score as\ntraining photos)", "Distance to every\ntraining photo\n(Manhattan)", f"Keep the k = {BEST_K}\nnearest", "Vote\n-> class +\nprobabilities"]
    for i, t in enumerate(steps):
        x = 1 + i * 21.8
        rbox(ax, x, 4, 18, 16, t, fc="#eaf2fa" if i in (2, 3) else TINT, ec=BLUE if i in (2, 3) else GREEN, fs=8.5)
        if i < 4:
            arrow(ax, x + 18.5, 12, x + 21.3, 12)
    return save(fig_, "knn_flow.png")


# ---- Chapter 7: XGBoost ----
@figure
def f_tree_toy():
    rng = np.random.default_rng(2)
    n = 90
    dark = np.r_[rng.uniform(0.2, 0.6, 30), rng.uniform(0.0, 0.08, 60)]
    white = np.r_[rng.uniform(0.0, 0.08, 30), rng.uniform(0.3, 0.7, 30), rng.uniform(0.0, 0.08, 30)]
    lab = np.r_[[0] * 30, [1] * 30, [2] * 30]
    cols = [RED, BLUE, GREEN]
    names = ["Sooty Mould", "Powdery Mildew", "Healthy"]
    fig_ = plt.figure(figsize=(11, 4.1))
    ax = fig_.add_axes([0.0, 0.0, 0.56, 1.0])
    blank(ax, 60, 44)
    rbox(ax, 17, 33, 26, 8, "dark pixels > 15 %?", fc="#fff6e8", ec=ORANGE, fs=9)
    rbox(ax, 2, 18, 22, 8, "white pixels > 15 %?", fc="#fff6e8", ec=ORANGE, fs=9)
    rbox(ax, 36, 18, 20, 8, "leaf: Sooty Mould", fc="#fbe9e7", ec=RED, fs=9, bold=True)
    rbox(ax, 1.5, 3, 20, 8, "Powdery Mildew", fc="#eaf2fa", ec=BLUE, fs=9, bold=True)
    rbox(ax, 26, 3, 16, 8, "Healthy", fc=TINT, ec=GREEN, fs=9, bold=True)
    arrow(ax, 26, 32.5, 15, 26.8)
    arrow(ax, 34, 32.5, 44, 26.8)
    arrow(ax, 8, 17.5, 10, 11.8)
    arrow(ax, 18, 17.5, 32, 11.8)
    ax.text(18.5, 29, "no", fontsize=8.5, color=GREY)
    ax.text(40.5, 29, "yes", fontsize=8.5, color=GREY)
    ax.text(3, 13.5, "yes", fontsize=8.5, color=GREY)
    ax.text(21, 14.5, "no", fontsize=8.5, color=GREY)
    ax2 = fig_.add_axes([0.62, 0.14, 0.36, 0.74])
    for c in range(3):
        ax2.scatter(dark[lab == c] * 100, white[lab == c] * 100, color=cols[c], s=14, label=names[c])
    ax2.axvline(15, color=ORANGE, ls="--")
    ax2.plot([0, 15], [15, 15], color=ORANGE, ls="--")
    ax2.set_xlabel("dark pixels (%)")
    ax2.set_ylabel("white pixels (%)")
    ax2.set_title("The same questions cut the plane into boxes", fontsize=9)
    ax2.legend(frameon=False, fontsize=7.5, loc="upper right")
    return save(fig_, "tree_toy.png")


def boost_toy():
    """4-point worked example of gradient boosting for a number (squared error), computed here."""
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([3.0, 5.0, 9.0, 11.0])
    lr = 0.5
    pred = np.full(4, y.mean())
    hist = [pred.copy()]
    leaf_vals = []
    for r in range(2):
        resid = y - pred
        left = resid[:2].mean()
        right = resid[2:].mean()
        add = np.array([left, left, right, right])
        leaf_vals.append((resid.copy(), left, right))
        pred = pred + lr * add
        hist.append(pred.copy())
    return x, y, hist, leaf_vals, lr


@figure
def f_boosting():
    x, y, hist, leaf_vals, lr = boost_toy()
    fig_, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (t, p_) in zip(axes, zip(["Start: predict the average", "Round 1: a tiny tree fixes some leftovers", "Round 2: fix what is still left"], hist)):
        ax.scatter(x, y, color=BLUE, s=60, zorder=3, label="true y")
        ax.scatter(x, p_, color=GREEN, marker="s", s=60, zorder=3, label="current prediction")
        for xi, yi, pi in zip(x, y, p_):
            ax.plot([xi, xi], [yi, pi], color=RED, lw=1.5)
            ax.text(xi + 0.08, (yi + pi) / 2, f"{yi - pi:+.2f}", color=RED, fontsize=8)
        ax.set_title(t, fontsize=9)
        ax.set_xticks(x)
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig_.tight_layout()
    return save(fig_, "boosting.png")


@figure
def f_boost_curve():
    from sklearn.tree import DecisionTreeRegressor

    rng = np.random.default_rng(5)
    x = np.sort(rng.uniform(0, 6, 60))
    y = np.sin(x) + rng.normal(0, 0.15, 60)
    xs = np.linspace(0, 6, 300)
    pred, ps = np.full(60, y.mean()), np.full(300, y.mean())
    fig_, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    snaps = {0: "0 trees", 1: "1 tree", 5: "5 trees", 50: "50 trees"}
    n_done = 0
    if 0 in snaps:
        axes[0].plot(xs, ps, color=GREEN, lw=2)
    ai = 1
    for r in range(1, 51):
        t = DecisionTreeRegressor(max_depth=2).fit(x[:, None], y - pred)
        pred = pred + 0.3 * t.predict(x[:, None])
        ps = ps + 0.3 * t.predict(xs[:, None])
        if r in snaps:
            axes[ai].plot(xs, ps, color=GREEN, lw=2)
            ai += 1
    for ax, n in zip(axes, snaps.values()):
        ax.scatter(x, y, color=BLUE, s=10)
        ax.set_title(n, fontsize=9)
        ax.set_xticks([])
    fig_.tight_layout()
    return save(fig_, "boost_curve.png")


@figure
def f_softprob():
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    blank(ax, 30, 20)
    ax.set_title("One boosting round = one tree for EACH class", fontsize=9)
    for i in range(4):
        rbox(ax, 1, 15 - i * 4.2, 9, 3, f"tree for class {i + 1}", fc="#eaf2fa", ec=BLUE, fs=7.5)
        arrow(ax, 10.5, 16.5 - i * 4.2, 14.5, 10)
    ax.text(5.5, 1.0, "... 8 trees in all", ha="center", fontsize=8, color=GREY)
    rbox(ax, 15, 6.5, 14, 7, "8 running\nscores", fc="#fff6e8", ec=ORANGE, fs=9)
    ax = axes[1]
    scores = np.array([2.1, 0.3, -0.6, 4.2, -1.0, 0.1, 1.2, -0.4])
    prob = np.exp(scores) / np.exp(scores).sum()
    short = ["Anthr.", "Bact.", "Weevil", "Die B.", "Gall", "Healthy", "Powd.", "Sooty"]
    xx = np.arange(8)
    ax.bar(xx - 0.2, scores, 0.38, color=ORANGE, label="raw scores (can be negative)")
    ax.bar(xx + 0.2, prob * 10, 0.38, color=GREEN, label=f"softmax probability x 10 (sum = {prob.sum():.0f})")
    for i, pp in enumerate(prob):
        ax.text(i + 0.2, pp * 10 + 0.1, f"{pp:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(xx, short, fontsize=8)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Softmax turns 8 scores into 8 probabilities", fontsize=9)
    fig_.tight_layout()
    return save(fig_, "softprob.png")


@figure
def f_xgb_curve():
    tr, va = np.array(XC["train_mlogloss"]), np.array(XC["val_mlogloss"])
    r = np.arange(1, len(tr) + 1)
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for ax, log in zip(axes, [False, True]):
        ax.plot(r, tr, color=GREEN, lw=2, label="train")
        ax.plot(r, va, color=BLUE, lw=2, label="validation")
        ax.axvline(BEST_ITER + 1, color=GREY, ls=":")
        ax.set_xlabel("boosting round (trees added per class)")
        ax.set_ylabel("log loss (lower = better)")
        if log:
            ax.set_yscale("log")
        ax.legend(frameon=False)
    axes[0].set_title("XGBoost learning curve")
    axes[1].set_title(f"Same curve, log scale: final val {va[-1]:.3f}, best at round {int(va.argmin()) + 1}", fontsize=9)
    fig_.tight_layout()
    V["val_final"], V["train_final"] = f"{va[-1]:.4f}", f"{tr[-1]:.4f}"
    V["val_min_round"] = str(int(va.argmin()) + 1)
    return save(fig_, "xgb_curve.png")


@figure
def f_importance():
    top = IMP["top_20"]
    share = IMP["group_share_pct"]
    fig_, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    ax.barh([t["feature"] for t in top][::-1], [t["importance"] * 100 for t in top][::-1], color=[GROUP_COLOURS[t["group"]] for t in top][::-1])
    ax.set_xlabel("share of total importance (%)")
    ax.set_title("20 most used features")
    ax.tick_params(axis="y", labelsize=7.5)
    ax = axes[1]
    gs_ = GROUP_NAMES
    cnt = np.array([FEAT["groups"][g] for g in gs_]) / N_FEAT * 100
    imp = np.array([share[g] for g in gs_])
    yy = np.arange(len(gs_))
    ax.barh(yy + 0.2, cnt, 0.38, color="#c9d6ce", label="share of the 96 features")
    ax.barh(yy - 0.2, imp, 0.38, color=[GROUP_COLOURS[g] for g in gs_], label="share of XGBoost importance")
    ax.set_yticks(yy, gs_, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("%")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.set_title("Feature groups: how many vs how useful")
    fig_.tight_layout()
    return save(fig_, "importance.png")


# ---- Chapter 8: training and evaluation ----
@figure
def f_overfit():
    rng = np.random.default_rng(8)
    x = np.sort(rng.uniform(0, 1, 18))
    y = np.sin(2 * np.pi * x) + rng.normal(0, 0.25, 18)
    xt = np.sort(rng.uniform(0, 1, 100))
    yt = np.sin(2 * np.pi * xt) + rng.normal(0, 0.25, 100)
    xs = np.linspace(0, 1, 300)
    fig_, axes = plt.subplots(1, 4, figsize=(11, 3.0), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    mse = lambda c, xx, yy: float(np.mean((c(xx) - yy) ** 2))
    fit = lambda d: np.polynomial.Polynomial.fit(x, y, d)
    for ax, d, t in zip(axes[:3], [1, 3, 15], ["Underfit: too simple", "Good fit", "Overfit: memorises noise"]):
        c = fit(d)
        ax.scatter(x, y, color=BLUE, s=14)
        ax.plot(xs, np.clip(c(xs), -2, 2), color=GREEN, lw=2)
        ax.set_ylim(-1.8, 1.8)
        ax.set_title(f"{t}\ntrain err {mse(c, x, y):.2f} | new data {mse(c, xt, yt):.2f}", fontsize=8.3)
        ax.set_xticks([])
        ax.set_yticks([])
    ds = list(range(1, 16))
    tr = [mse(fit(d), x, y) for d in ds]
    te = [mse(fit(d), xt, yt) for d in ds]
    axes[3].plot(ds, tr, color=GREEN, label="train error")
    axes[3].plot(ds, te, color=RED, label="new-data error")
    axes[3].set_ylim(0, 1.0)
    axes[3].set_yticks([0, 0.5, 1.0])
    axes[3].set_xlabel("model complexity")
    axes[3].legend(frameon=False, fontsize=8)
    axes[3].set_title("The gap opens as it memorises", fontsize=8.5)
    fig_.tight_layout()
    return save(fig_, "overfit.png")


@figure
def f_cv():
    fig_, axes = plt.subplots(2, 1, figsize=(11, 4.6))
    for ax in axes:
        blank(ax, 112, 20)
    ax = axes[0]
    ax.set_title("Plain 5-fold cross-validation (the training set is cut into 5 slices)", fontsize=9.5, loc="left")
    for r in range(5):
        for c in range(5):
            ax.add_patch(Rectangle((8 + c * 15.5, 15 - r * 3.4), 14.8, 2.8, fc=ORANGE if c == r else "#cfe3d7", ec="white"))
        ax.text(6, 16.3 - r * 3.4, f"round {r + 1}", ha="right", va="center", fontsize=7.5)
    ax.text(100, 10, "orange = scored,\ngreen = learned from", fontsize=7.5, va="center", ha="center")
    ax = axes[1]
    ax.set_title("Grouped version: photos of one leaf always stay in the same slice", fontsize=9.5, loc="left")
    cols = [GREEN, BLUE, ORANGE, RED, "#7b5ea7", "#4aa3a2", "#8fb339", "#8a6d3b", "#b05d9a", "#555"]
    rng = np.random.default_rng(1)
    for r in range(5):
        for c in range(5):
            x0 = 8 + c * 15.5
            ax.add_patch(Rectangle((x0, 15 - r * 3.4), 14.8, 2.8, fc="white", ec=ORANGE if c == r else "#9db3a6", lw=1.8 if c == r else 0.8))
            for k in range(4):
                ax.add_patch(Circle((x0 + 2.2 + k * 3.4, 16.4 - r * 3.4), 1.0, fc=cols[(c * 2 + (k % 2)) % 10], ec="white"))
    ax.text(100, 10, "same colour = same leaf\n(never split)", fontsize=7.5, va="center", ha="center")
    fig_.tight_layout()
    return save(fig_, "cv.png")


def toy_cm():
    cm = np.array([[8, 1, 1], [2, 7, 1], [0, 1, 9]])
    return cm, ["Healthy", "Anthracnose", "Sooty Mould"]


@figure
def f_cm_toy():
    cm, names = toy_cm()
    fig_, ax = plt.subplots(figsize=(5.4, 4.3))
    ax.imshow(cm, cmap="Greens", vmin=0, vmax=14)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", fontsize=15, fontweight="bold", color="white" if v > 6 else INK)
    ax.add_patch(Rectangle((0.5, -0.5), 1, 3, fc="none", ec=BLUE, lw=2.5))
    ax.add_patch(Rectangle((-0.5, 1.5), 3, 1, fc="none", ec=RED, lw=2.5, ls="--"))
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("what the model PREDICTED")
    ax.set_ylabel("what the leaf REALLY is")
    ax.set_title("Toy confusion matrix, 30 leaves\n(blue column = predicted Anthracnose; red row = truly Sooty Mould)", fontsize=8.5)
    ax.spines[:].set_visible(False)
    return save(fig_, "cm_toy.png")


@figure
def f_conf_real():
    fig_, axes = plt.subplots(1, 2, figsize=(11, 5.0))
    short = [c.replace(" ", "\n") for c in CLASSES]
    for ax, name in zip(axes, ["kNN", "XGBoost"]):
        cm = np.array(M["models"][name]["confusion_matrix"])
        ax.imshow(cm, cmap="Greens", vmin=0, vmax=cm.max())
        for (i, j), v in np.ndenumerate(cm):
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=8.5, color="white" if v > cm.max() / 2 else INK, fontweight="bold" if i != j else "normal")
        ax.set_title(f"{name}: {M['models'][name]['accuracy'] * 100:.2f}% accuracy, {NAME_ERR[name]} mistakes")
        ax.set_xticks(range(8), short, fontsize=7)
        ax.set_yticks(range(8), CLASSES, fontsize=7.5)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
    fig_.tight_layout()
    return save(fig_, "conf_real.png")


@figure
def f_perclass():
    fig_, ax = plt.subplots(figsize=(11, 3.3))
    xx = np.arange(8)
    for off, name, col in [(-0.2, "kNN", ORANGE), (0.2, "XGBoost", GREEN)]:
        ax.bar(xx + off, [M["models"][name]["per_class"][c]["f1"] * 100 for c in CLASSES], 0.38, color=col, label=name)
    lo = min(M["models"][n]["per_class"][c]["f1"] for n in ("kNN", "XGBoost") for c in CLASSES) * 100
    ax.set_ylim(max(0, lo - 4), 101)
    ax.set_xticks(xx, CLASSES, fontsize=8.5)
    ax.set_ylabel("F1 on the test set (%)")
    ax.set_title(f"F1 per class (axis starts at {max(0, lo - 4):.0f}%, so differences look bigger than they are)", fontsize=9.5)
    ax.legend(frameon=False, ncol=2)
    return save(fig_, "perclass.png")


@figure
def f_scores():
    fig_, ax = plt.subplots(figsize=(11, 3.3))
    keys = [("accuracy", "Accuracy"), ("precision_macro", "Precision (macro)"), ("recall_macro", "Recall (macro)"), ("f1_macro", "F1 (macro)"), ("f1_weighted", "F1 (weighted)"), ("roc_auc_macro", "ROC-AUC")]
    xx = np.arange(len(keys))
    for off, name, col in [(-0.2, "kNN", ORANGE), (0.2, "XGBoost", GREEN)]:
        vals = [M["models"][name][k] * 100 for k, _ in keys]
        b = ax.bar(xx + off, vals, 0.38, color=col, label=name)
        ax.bar_label(b, fmt="%.1f", fontsize=7.5, padding=2)
    lo = min(M["models"][n][k] for n in ("kNN", "XGBoost") for k, _ in keys) * 100
    ax.set_ylim(max(0, lo - 5), 101.5)
    ax.set_xticks(xx, [n for _, n in keys], fontsize=8.5)
    ax.set_ylabel("%")
    ax.set_title(f"Test-set scores (axis starts at {max(0, lo - 5):.0f}%)")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    return save(fig_, "scores.png")


@figure
def f_roc():
    fig_, ax = plt.subplots(figsize=(5.4, 4.0))
    for name, col in [("kNN", ORANGE), ("XGBoost", GREEN)]:
        rc = M["models"][name]["roc_curve"]
        ax.plot(rc["fpr"], rc["tpr"], color=col, lw=2, marker="o" if len(rc["fpr"]) < 5 else None, label=f"{name} (macro AUC {M['models'][name]['roc_auc_macro']:.4f})")
    ax.plot([0, 1], [0, 1], color=GREY, ls=":")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("ROC curves (micro-averaged, as stored)", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig_.tight_layout()
    return save(fig_, "roc.png")


@figure
def f_logloss():
    p_ = np.linspace(0.01, 1, 300)
    fig_, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.plot(p_, -np.log(p_), color=GREEN, lw=2)
    for pp in (0.9, 0.5, 0.1):
        ax.scatter([pp], [-np.log(pp)], color=ORANGE, zorder=3)
        ax.text(pp + 0.02, -np.log(pp) + 0.1, f"p={pp}: {-np.log(pp):.2f}", fontsize=8)
    ax.set_xlabel("probability given to the CORRECT class")
    ax.set_ylabel("penalty = -ln(p)")
    ax.set_title("Log loss: confident and wrong hurts a lot", fontsize=9.5)
    fig_.tight_layout()
    return save(fig_, "logloss.png")


@figure
def f_pca():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    X, df = table_arrays()
    cm = plt.get_cmap("tab10")
    fig_, ax = plt.subplots(figsize=(8, 4.8))
    if X is not None and "split" in df:
        te = (df.split == "test").to_numpy()
        tr = (df.split == "train").to_numpy()
        sc = StandardScaler().fit(X[tr])
        pca = PCA(2, random_state=42).fit(sc.transform(X[tr]))
        co = pca.transform(sc.transform(X[te]))
        lab = df.label_name[te].to_numpy()
        for i, c in enumerate(CLASSES):
            ax.scatter(*co[lab == c].T, s=14, color=cm(i), label=c, alpha=0.85)
        ev = pca.explained_variance_ratio_ * 100
        ax.set_xlabel(f"PC1 ({ev[0]:.0f}% of the variation)")
        ax.set_ylabel(f"PC2 ({ev[1]:.0f}% of the variation)")
        ax.set_title(f"The {N_FEAT}-number space squashed to 2D (test photos)")
        ax.legend(frameon=False, fontsize=7.5, ncol=2)
        return save(fig_, "pca.png")
    emb = ROOT / "artifacts" / "embeddings.json"
    if not emb.exists():
        plt.close(fig_)
        return None
    pts = json.loads(emb.read_text())["points"]
    for i, c in enumerate(CLASSES):
        sel = [q for q in pts if q["label"] == c]
        ax.scatter([q["x"] for q in sel], [q["y"] for q in sel], s=14, color=cm(i), label=c)
    ax.set_title("Feature space (first two PCA axes, test photos, from embeddings.json)")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    return save(fig_, "pca.png")


@figure
def f_timings():
    t = {k: v for k, v in TIM.items() if k != "total"}
    labels = {"dataset_scan": "scan dataset", "feature_extraction": "extract features", "duplicate_grouping": "group duplicates", "xgb_tuning": "XGBoost: 3 candidates",
              "xgb_cross_validation": "XGBoost: cross-validation", "xgb_final_fit": "XGBoost: final fit", "knn_grid_search": "kNN: grid search",
              "knn_sweep": "kNN: the 50 steps", "random_split_audit": "random-split audit"}
    names = [labels.get(k, k) for k in t][::-1]
    vals = list(t.values())[::-1]
    fig_, ax = plt.subplots(figsize=(8.5, 3.3))
    b = ax.barh(names, vals, color=[ORANGE if "kNN" in n else GREEN if "XGB" in n else GREY for n in names])
    ax.bar_label(b, fmt="%.0f s", padding=3, fontsize=8)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_title(f"Where the time went (total {TIM.get('total', sum(t.values())) / 60:.1f} min on a CPU-only laptop)")
    fig_.tight_layout()
    return save(fig_, "timings.png")


@figure
def f_audit():
    r, g = AUDIT["random_split_accuracy"], AUDIT["grouped_split_accuracy"]
    fig_, ax = plt.subplots(figsize=(6.2, 3.3))
    xx = np.arange(2)
    ax.bar(xx - 0.2, [r["kNN"] * 100, r["XGBoost"] * 100], 0.38, color=RED, label="random split (twins leak)")
    ax.bar(xx + 0.2, [g["kNN"] * 100, g["XGBoost"] * 100], 0.38, color=GREEN, label="grouped split (honest)")
    for i, n in enumerate(["kNN", "XGBoost"]):
        ax.text(i - 0.2, r[n] * 100 + 0.1, f"{r[n] * 100:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, g[n] * 100 + 0.1, f"{g[n] * 100:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xx, ["kNN", "XGBoost"])
    lo = min(list(r.values()) + list(g.values())) * 100
    ax.set_ylim(lo - 2, 100.8)
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(f"Same models, two ways of splitting (axis starts at {lo - 2:.0f}%)", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig_.tight_layout()
    return save(fig_, "audit.png")


# ---- Chapter 9-11: the app, using the real saved models ----
@figure
def f_app_explain():
    try:
        from src.inference import PlantDiseaseInferenceEngine

        eng = PlantDiseaseInferenceEngine(ROOT / "artifacts")
        pil = leaf("Gall Midge", 1)
        res = eng.predict_image(pil)
        occ = eng.occlusion_map(pil, "XGBoost")
    except Exception as e:  # models missing: skip this figure
        print("f_app_explain skipped:", e)
        return None
    ex_ = res["explain"]
    fig_, axes = plt.subplots(1, 3, figsize=(11, 3.7), gridspec_kw={"width_ratios": [1, 1.25, 1]})
    ax = axes[0]
    cmap = plt.get_cmap("tab10")
    from src.features import extract_features

    sc, kn = eng.knn_model.named_steps["scaler"], eng.knn_model.named_steps["knn"]
    xs_ = sc.transform(extract_features(pil)[0].reshape(1, -1))
    dall, iall = kn.kneighbors(xs_, n_neighbors=len(eng.knn_train_labels))
    labs_ = eng.knn_train_labels[iall[0]]
    nearest = sorted((float(dall[0][labs_ == ci].min()), ci) for ci in range(len(CLASSES)))
    for i, (dd, ci) in enumerate(nearest):
        ax.barh(i, dd, color=cmap(ci))
    ax.set_yticks(range(len(nearest)), [CLASSES[ci] for _, ci in nearest], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("distance to the CLOSEST training photo of that class")
    ax.set_title(f"kNN (k={ex_['knn_k']}): the shortest bar wins", fontsize=9)
    ax = axes[1]
    st = np.array(ex_["xgb_staged"])
    for ci in np.argsort(st[-1])[::-1][:3]:
        ax.plot(ex_["xgb_rounds"], st[:, ci], lw=2, label=CLASSES[ci], color=cmap(ci))
    ax.set_xscale("log")
    ax.set_xlabel("boosting rounds used (log scale)")
    ax.set_ylabel("probability")
    ax.legend(frameon=False, fontsize=7.5)
    ax.set_title("XGBoost: probability as trees are added", fontsize=9)
    ax = axes[2]
    base = np.array(pil.convert("RGB").resize((224, 224)))
    ax.imshow(base)
    ax.imshow(np.ma.masked_less(np.kron(np.array(occ["grid"]), np.ones((32, 32))), 0.005), cmap="YlOrRd", alpha=0.6, extent=(0, 224, 224, 0), vmin=0)
    ax.set_title(f"Occlusion map ({occ['model']}): bright = hiding\nthis area hurts the answer most", fontsize=8.5)
    ax.axis("off")
    V["ex_true"], V["ex_xgb"], V["ex_knn"] = "Gall Midge", res["models"]["XGBoost"]["predicted_class"], res["models"]["kNN"]["predicted_class"]
    V["ex_xgb_conf"] = pct(res["models"]["XGBoost"]["confidence"], 1)
    fig_.tight_layout()
    return save(fig_, "app_explain.png")


@figure
def f_app_flow():
    fig_, ax = plt.subplots(figsize=(11, 3.3))
    blank(ax, 110, 33)
    rbox(ax, 1, 12, 15, 9, "browser sends\nPOST /api/predict", fc="#fff6e8", ec=ORANGE, fs=8)
    rbox(ax, 22, 12, 17, 9, "extract_features\n-> 96 numbers", fc=TINT, ec=GREEN, fs=8)
    rbox(ax, 46, 22, 17, 7, "XGBoost\npredict_proba", fc="#eaf2fa", ec=BLUE, fs=8)
    rbox(ax, 46, 4, 17, 7, "kNN\npredict_proba", fc="#eaf2fa", ec=BLUE, fs=8)
    rbox(ax, 70, 12, 17, 9, "explain():\nneighbours + staged\nXGBoost rounds", fc=TINT, ec=GREEN, fs=8)
    rbox(ax, 93, 12, 16, 9, "JSON answer:\nverdict, tables,\nexplanation", fc="#fff6e8", ec=ORANGE, fs=8)
    arrow(ax, 16.5, 16.5, 21.5, 16.5)
    arrow(ax, 39.5, 18, 45.5, 24)
    arrow(ax, 39.5, 15, 45.5, 8)
    arrow(ax, 63.5, 25, 69.5, 19)
    arrow(ax, 63.5, 8, 69.5, 14)
    arrow(ax, 87.5, 16.5, 92.5, 16.5)
    ax.text(55, 31.5, "the dashboard then draws every step from this one answer; 'occlusion' is a second, separate call", ha="center", fontsize=8, color=GREY, style="italic")
    return save(fig_, "app_flow.png")


@figure
def f_code_map():
    fig_, ax = plt.subplots(figsize=(11, 4.6))
    blank(ax, 110, 46)
    nodes = {
        "dataset": (1, 34, "src/dataset.py\nscan + check images"),
        "features": (29, 34, "src/features.py\nphoto -> 96 numbers"),
        "dedup": (57, 34, "src/dedup.py\ngroups + grouped split"),
        "train": (29, 19, "src/train_pipeline.py\ntrain, tune, evaluate"),
        "art": (57, 19, "artifacts/\nmetrics.json, models"),
        "infer": (85, 19, "src/inference.py\nload models, predict"),
        "app": (85, 4, "app/main.py\nFastAPI endpoints"),
        "js": (57, 4, "app/static/*.js, html\nthe dashboard"),
        "scripts": (1, 4, "scripts/*.py\nreport, slides, figures"),
        "tests": (29, 4, "tests/test_project.py\nthe guarantees"),
    }
    for k, (x, y, t) in nodes.items():
        c = {"dataset": GREEN, "features": GREEN, "dedup": GREEN, "train": BLUE, "art": ORANGE, "infer": BLUE, "app": BLUE, "js": BLUE, "scripts": GREY, "tests": RED}[k]
        rbox(ax, x, y, 25, 9, t, fc="white", ec=c, fs=7.8)
    for a, b in [("dataset", "features"), ("features", "dedup")]:
        arrow(ax, nodes[a][0] + 25.5, 38.5, nodes[b][0] - 0.5, 38.5)
    arrow(ax, 70, 33.5, 45, 28.5, rad=0.1)
    arrow(ax, 54.5, 23.5, 56.5, 23.5)
    arrow(ax, 82.5, 23.5, 84.5, 23.5)
    arrow(ax, 97.5, 18.5, 97.5, 13.5)
    arrow(ax, 84.5, 8.5, 82.5, 8.5)
    arrow(ax, 62, 18.5, 20, 13.5, rad=0.05)
    arrow(ax, 64, 18.5, 43, 13.5)
    return save(fig_, "code_map.png")


@figure
def f_doc_flow():
    fig_, ax = plt.subplots(figsize=(11, 3.0))
    blank(ax, 110, 30)
    rbox(ax, 1, 11, 22, 9, "artifacts/\nmetrics.json", fc="#fff6e8", ec=ORANGE, fs=9, bold=True)
    outs = [("make_figures.py: PNG charts", 21), ("generate_report.py + render_docx.js: Word report", 13), ("generate_slides.py: PowerPoint", 5), ("build_notebook.py: notebook", -3)]
    for t, y in outs:
        rbox(ax, 32, y, 48, 5, t, fc="white", ec=GREEN, fs=8)
        arrow(ax, 23.5, 15.5, 31.5, y + 2.5)
    rbox(ax, 88, 11, 21, 9, "documents\nalways match\nthe results", fc=TINT, ec=DARK, fs=8.5, bold=True)
    for t, y in outs:
        arrow(ax, 80.5, y + 2.5, 87.5, 15.5)
    ax.set_ylim(-6, 28)
    return save(fig_, "doc_flow.png")


# ----------------------------------------------------------------------------------------------
# Values used inside the text (all from metrics.json / the files, never typed in)
# ----------------------------------------------------------------------------------------------
def _fmt(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}"


KNN_LL_CHECK = ERR_K * -np.log(1e-7) / TEST_N
V.update(
    {
        "n_total": f"{DATA['total_images']:,}", "n_classes": str(DATA["num_classes"]), "n_feat": str(N_FEAT),
        "n_train": f"{SPLIT['train']:,}", "n_val": f"{SPLIT['val']:,}", "n_test": f"{SPLIT['test']:,}",
        "n_groups": f"{DATA.get('photo_groups', 0):,}", "test_n": str(TEST_N),
        "knn_acc": pct(KNN["accuracy"]), "xgb_acc": pct(XGB["accuracy"]),
        "knn_f1": pct(KNN["f1_macro"]), "xgb_f1": pct(XGB["f1_macro"]),
        "knn_ll": _fmt(KNN["log_loss"]), "xgb_ll": _fmt(XGB["log_loss"]),
        "knn_auc": _fmt(KNN["roc_auc_macro"]), "xgb_auc": _fmt(XGB["roc_auc_macro"]),
        "knn_cv": f"{pct(KNN['cv_accuracy_mean'])} (+/- {pct(KNN['cv_accuracy_std'])})",
        "xgb_cv": f"{pct(XGB['cv_accuracy_mean'])} (+/- {pct(XGB['cv_accuracy_std'])})",
        "knn_err": str(ERR_K), "xgb_err": str(ERR_X),
        "best_k": str(BEST_K), "k_metric": K_METRIC, "k_weights": K_W, "steps": str(len(SW["k"])),
        "n_rounds": str(N_ROUNDS), "best_iter1": str(BEST_ITER + 1),
        "best_model": BEST_MODEL, "other_model": OTHER_MODEL,
        "leaked": str(AUDIT["leaked_test_images_random_split"]), "audit_n": str(AUDIT["test_size"]),
        "rand_k": pct(AUDIT["random_split_accuracy"]["kNN"]), "rand_x": pct(AUDIT["random_split_accuracy"]["XGBoost"]),
        "grp_k": pct(AUDIT["grouped_split_accuracy"]["kNN"]), "grp_x": pct(AUDIT["grouped_split_accuracy"]["XGBoost"]),
        "knn_lat": f"{KNN['single_latency_ms']:.2f}", "xgb_lat": f"{XGB['single_latency_ms']:.2f}",
        "cpu": MACH["cpu"], "total_min": f"{TIM.get('total', 0) / 60:.1f}", "total_s": f"{TIM.get('total', 0):.0f}",
        "min_inl": str(MIN_INLIERS), "neigh": str(NEIGHBOURS),
        "knn_val_f1": _fmt(XGB.get("val_f1_macro", 0)) if False else _fmt(KNN.get("val_f1_macro", 0)),
        "xgb_val_f1": _fmt(XGB.get("val_f1_macro", 0)),
        "knn_ll_check": f"{KNN_LL_CHECK:.4f}",
        "best_depth": str(BEST_CFG.get("max_depth")), "best_lr": str(BEST_CFG.get("learning_rate")),
        "best_sub": str(BEST_CFG.get("subsample")), "best_col": str(BEST_CFG.get("colsample_bytree")),
        "best_l2": str(BEST_CFG.get("reg_lambda")), "best_l1": str(BEST_CFG.get("reg_alpha")),
        "cand_n": str(CHOSEN_CAND or "?"),
        "knn_cv_k1": pct(SW["cv_acc"][0]), "knn_cv_last": pct(SW["cv_acc"][-1]), "knn_val_k1": pct(SW["val_acc"][0]),
        "knn_val_last": pct(SW["val_acc"][-1]), "last_k": str(SW["k"][-1]),
        "date": time.strftime("%d %B %Y"), "probe_trees": str(PROBE_TREES), "probe_pat": str(PROBE_PAT), "final_cap": str(FINAL_CAP), "final_pat": str(FINAL_PAT), "cv_trees": str(CV_TREES),
        "course": LINKS.get("course", "Machine Learning Theory"),
        "model_time": f"{XGB['train_time_sec']:.0f}",
        "knn_train_time": f"{KNN['train_time_sec']:.0f}",
        "xgb_train_time": f"{XGB['train_time_sec']:.0f}",
    }
)
TOP5 = IMP["top_20"][:5]
V["top5"] = ", ".join(f"<code>{t['feature']}</code>" for t in TOP5)
_top_group = max(IMP["group_share_pct"], key=IMP["group_share_pct"].get)
V["top_group"] = _top_group
V["top_group_pct"] = f"{IMP['group_share_pct'][_top_group]:.0f}%"
_g_by_share = sorted(IMP["group_share_pct"].items(), key=lambda kv: -kv[1])
V["group_rank"] = ", ".join(f"{g} {v:.0f}%" for g, v in _g_by_share)
V["verdict_fewer"] = (
    f"Both models make {ERR_K} mistakes: a tie." if FEWER == "tie"
    else f"{FEWER} makes fewer mistakes ({NAME_ERR[FEWER]} against {NAME_ERR['kNN' if FEWER == 'XGBoost' else 'XGBoost']}) on the {TEST_N} test photos."
)
V["gap_note"] = (
    "A difference this small (a handful of photos on one test set) is within chance, so do not claim one model is truly better."
    if abs(ERR_K - ERR_X) <= 5 else "The gap is large enough to be worth discussing, but it is still one test set."
)
if BEST_K == 1:
    V["k_text"] = (
        f"The search chose <b>k = 1</b>: the single most similar training photo decides, with no vote at all. "
        f"With one neighbour kNN can only say 0% or 100% for each class, so its probabilities are not real confidence values."
    )
else:
    V["k_text"] = f"The search chose <b>k = {BEST_K}</b>: each answer is a vote among {BEST_K} neighbours, so probabilities come in steps of 1/{BEST_K}."
if HIT_CAP:
    V["xgb_rounds_text"] = (
        f"The final fit was allowed up to {FINAL_CAP} rounds and used <b>all of them</b>: early stopping (patience {FINAL_PAT}) never fired, "
        f"because the validation loss kept creeping down. That is honest to report; it also means a higher limit might have helped a little."
    )
else:
    V["xgb_rounds_text"] = (
        f"The final fit was allowed many rounds but stopped early: the best validation loss was at round {BEST_ITER + 1}, "
        f"and training ended {N_ROUNDS - BEST_ITER - 1} rounds later (patience {FINAL_PAT})."
    )

# ----------------------------------------------------------------------------------------------
# Style sheet
# ----------------------------------------------------------------------------------------------
FONT_DIR = (ROOT / "app" / "static" / "fonts").as_uri()
CSS = """
@font-face{font-family:'GeistG';src:url('%(F)s/geist-latin.woff2');font-weight:100 900;font-style:normal}
@font-face{font-family:'GeistM';src:url('%(F)s/geist-mono-latin.woff2');font-weight:100 900;font-style:normal}
@page{size:A4;margin:16mm 15mm 17mm 15mm;
  @top-left{content:"Understanding the Mango Leaf Project";font:8pt GeistG,'DejaVu Sans';color:#6f8a7b;border-bottom:0.6pt solid #cfe3d7;width:100%%;padding-bottom:2mm;vertical-align:bottom}
  @top-right{content:string(chap);font:8pt GeistG,'DejaVu Sans';color:#1f8a5b;border-bottom:0.6pt solid #cfe3d7;padding-bottom:2mm;vertical-align:bottom}
  @bottom-center{content:counter(page);font:9pt GeistG,'DejaVu Sans';color:#14573a}
}
@page:first{margin:0;@top-left{content:none;border:0}@top-right{content:none;border:0}@bottom-center{content:none}}
*{box-sizing:border-box}
html{font-family:GeistG,'DejaVu Sans',sans-serif;font-size:9.2pt;line-height:1.38;color:#1b2a22}
body{margin:0}
code{font-family:GeistM,'DejaVu Sans Mono',monospace;font-size:0.86em;background:#eef4f0;padding:0 2.2pt;border-radius:2pt;color:#14573a}
h1{string-set:chap content();break-before:page;font-size:21pt;line-height:1.15;color:#14573a;margin:0 0 6mm 0;padding-bottom:3mm;border-bottom:2.2pt solid #1f8a5b}
h2{font-size:13pt;color:#1f8a5b;margin:5.5mm 0 2mm;break-after:avoid;line-height:1.25}
h3{font-size:11.2pt;color:#14573a;margin:4.5mm 0 1.5mm;break-after:avoid}
p{margin:0 0 2.2mm;orphans:3;widows:3}
.lead{font-size:11.2pt;color:#35523f;border-left:3pt solid #1f8a5b;padding:1mm 0 1mm 4mm;margin:0 0 5mm;background:#f4f9f6}
ul,ol{margin:0 0 3mm 0;padding-left:6mm}
li{margin-bottom:1.2mm}
a{color:inherit;text-decoration:none}
figure{margin:2mm 0 3mm;text-align:center;break-inside:avoid}
figure img{max-width:100%%;max-height:66mm;height:auto;object-fit:contain}
figcaption{font-size:8.6pt;color:#53675b;margin-top:1.2mm;text-align:left;line-height:1.35}
.card{border:0.8pt solid #bcd8c8;border-radius:2.5mm;margin:3mm 0 3.8mm;break-inside:auto;background:#fff}
.card-head{break-after:avoid;border-radius:2.4mm 2.4mm 0 0;background:#1f8a5b;color:#fff;font-weight:700;font-size:10.8pt;padding:1.6mm 3.5mm;overflow:hidden}
.card-head .tag{float:right;font-size:7.8pt;font-weight:600;background:rgba(255,255,255,.22);border-radius:8pt;padding:0.4mm 2.4mm;margin-top:0.5mm}
.row{break-inside:avoid;padding:1mm 3mm;border-top:0.5pt solid #e1eee6;overflow:hidden;font-size:9.1pt;line-height:1.38}
.row .lab{float:left;width:27mm;font-size:7.8pt;font-weight:700;text-transform:uppercase;letter-spacing:.04em;color:#1f8a5b;padding-top:0.6mm}
.row .val{margin-left:29mm}
.row .val p{margin:0 0 1.2mm}
.row.mistake{background:#fdf2ec}.row.mistake .lab{color:#c0392b}
.row.wide .lab{float:none;width:auto;margin-bottom:0.8mm}.row.wide .val{margin-left:0}
.callout{border-radius:2mm;padding:2mm 3.5mm;margin:3mm 0 3.2mm;break-inside:avoid;font-size:9.2pt;border-left:3.2pt solid}
.callout .co-title{font-weight:700;margin-bottom:0.8mm;font-size:10pt}
.callout p{margin:0 0 1.2mm}
.callout.tip{background:#eaf6ef;border-color:#1f8a5b}.callout.tip .co-title{color:#14573a}
.callout.warn{background:#fef4e6;border-color:#d9831f}.callout.warn .co-title{color:#a45f0e}
.callout.key{background:#eaf2fa;border-color:#2272b4}.callout.key .co-title{color:#1a5a91}
.callout.danger{background:#fbebe8;border-color:#c0392b}.callout.danger .co-title{color:#a02d20}
.story{border:0.8pt solid #bcd8c8;border-radius:2.5mm;margin:4mm 0 5mm;break-inside:avoid;overflow:hidden;background:#fbfdfc}
.story-head{background:#14573a;color:#fff;font-weight:700;font-size:11pt;padding:2mm 3.5mm}
.badge{display:inline-block;background:#fff;color:#14573a;border-radius:50%%;width:5.2mm;height:5.2mm;text-align:center;line-height:5.2mm;font-size:8.5pt;margin-right:2.5mm}
.srow{padding:1.2mm 3mm;border-top:0.5pt solid #e1eee6;overflow:hidden;font-size:9pt;line-height:1.42}
.srow b{float:left;width:27mm;font-size:7.8pt;text-transform:uppercase;letter-spacing:.04em;color:#1f8a5b;padding-top:0.7mm}
.srow div{margin-left:29mm}
.srow.viva{background:#eaf6ef}.srow.viva b{color:#14573a}
table{break-inside:auto;border-collapse:collapse;width:100%%;margin:2mm 0 3.2mm;font-size:8.6pt;line-height:1.35}
th{background:#1f8a5b;color:#fff;text-align:left;padding:1.3mm 2mm;font-weight:600}
td{border-bottom:0.5pt solid #d5e6dc;padding:1.2mm 2mm;vertical-align:top}
tr{break-inside:avoid}tbody tr:nth-child(even) td{background:#f5faf7}
table.num td:not(:first-child){text-align:right}
pre.code{font-family:GeistM,'DejaVu Sans Mono',monospace;font-size:7.4pt;line-height:1.32;background:#f3f7f5;border-left:2.6pt solid #1f8a5b;margin:1mm 0 1.4mm;padding:1.6mm 2.4mm;white-space:pre-wrap;word-break:break-word;color:#1b2a22;border-radius:0 1.5mm 1.5mm 0}
pre.code.outp{background:#edf3f9;border-left-color:#2272b4;position:relative;padding-top:2.6mm}
.out-tag{font-size:6.6pt;font-weight:700;text-transform:uppercase;color:#2272b4;display:block;letter-spacing:.06em;margin-bottom:0.6mm}
.code-label{font-size:8pt;font-weight:700;color:#14573a;margin:2mm 0 0.5mm}
.snippet{margin:3mm 0}
.note-list{font-size:9.4pt}
.note-list li{margin-bottom:1mm}
.cover{height:297mm;width:210mm;position:relative;background:#fff;break-after:page;overflow:hidden}
.cover .top{height:168mm;background:linear-gradient(160deg,#0f3d29 0%%,#1f8a5b 100%%);color:#fff;padding:30mm 20mm 0}
.cover .kick{font-size:10pt;letter-spacing:.2em;text-transform:uppercase;opacity:.85}
.cover h1{border:0;color:#fff;font-size:34pt;line-height:1.12;margin:8mm 0 6mm;padding:0;break-before:auto;string-set:none}
.cover .sub{font-size:13pt;opacity:.92;max-width:150mm;line-height:1.45}
.cover .strip{position:absolute;top:150mm;left:0;width:210mm;height:27mm;overflow:hidden}
.cover .strip img{width:210mm;height:auto;display:block}
.cover .bottom{position:absolute;top:186mm;left:20mm;right:20mm}
.cover .course{font-size:13pt;font-weight:700;color:#14573a;margin-bottom:5mm}
.cover .member{font-size:11.5pt;margin-bottom:1.6mm}
.cover .member span{color:#53675b;font-size:10pt;margin-left:3mm}
.cover .small{position:absolute;bottom:14mm;left:20mm;right:20mm;font-size:8.6pt;color:#53675b;border-top:0.6pt solid #cfe3d7;padding-top:3mm}
.toc-title{font-size:23pt;color:#14573a;margin:0 0 5mm;padding-bottom:3mm;border-bottom:2.2pt solid #1f8a5b;font-weight:700;break-before:page}
.toc-row{display:flex;align-items:baseline;font-size:9.6pt;line-height:1.7}
.toc-row .t{flex:0 1 auto}.toc-row .dots{flex:1 1 auto;border-bottom:0.8pt dotted #9db3a6;margin:0 1.5mm;transform:translateY(-1.1mm)}
.toc-row.l1{font-weight:700;color:#14573a;font-size:10.5pt;margin-top:2.2mm}
.toc-row.l2{padding-left:6mm;color:#2b3f34}
.howto td:first-child{font-weight:700;color:#14573a;white-space:nowrap}
.glossary dt{font-weight:700;color:#14573a;margin-top:1.6mm;break-after:avoid}
.glossary dd{margin:0 0 0.6mm 0;font-size:9.6pt;break-inside:avoid}
.cheat{font-size:9.4pt}
.two{column-count:2;column-gap:7mm}
.two .card,.two .callout,.two figure{break-inside:avoid}
.qa{break-inside:avoid;margin:0 0 2.4mm;border-left:2.4pt solid #1f8a5b;padding:0.6mm 0 0.6mm 3mm}
.qa .q{font-weight:700;color:#14573a;font-size:9.9pt}
.qa .a{font-size:9.6pt}
""" % {"F": FONT_DIR}


# ----------------------------------------------------------------------------------------------
# Assembling the document and printing it
# ----------------------------------------------------------------------------------------------
CHROME = shutil.which("google-chrome") or "/usr/bin/google-chrome"
GS = shutil.which("gs") or "gs"


def cover_html() -> str:
    members = "".join(f'<div class="member">{esc(s["name"])}<span>{esc(s["id"])}</span></div>' for s in LINKS["students"])
    return (
        '<div class="cover"><div class="top"><div class="kick">Study guide for the viva</div>'
        "<h1>Understanding the Mango Leaf Project: a plain-language study guide</h1>"
        '<div class="sub">What we built, why every part is there, and how to explain it in your own words. '
        "kNN and XGBoost on hand-made leaf features (PhytoGuard).</div></div>"
        '<div class="strip"><img src="cover_strip.png"></div>'
        f'<div class="bottom"><div class="course">{esc(V["course"])}, Assignment 3</div>{members}</div>'
        f'<div class="small">Written for the group members. Every result in this guide was read from <code>artifacts/metrics.json</code> '
        f"when the guide was built ({V['date']}); the figures marked as illustrations are toy examples, not project results.</div></div>"
    )


def toc_html(pages: dict | None) -> str:
    rows = ['<div class="toc-title">Contents</div>']
    for level, title, sid in TOC:
        pg = pages.get(sid, "") if pages else "00"
        rows.append(f'<a href="#{sid}"><div class="toc-row l{level}"><span class="t">{esc(title)}</span><span class="dots"></span><span class="pg">{pg}</span></div></a>')
    return '<div class="toc">' + "".join(rows) + "</div>"


def assemble(pages: dict | None) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Understanding the Mango Leaf Project</title>'
        f"<style>{CSS}</style></head><body>{cover_html()}{toc_html(pages)}{''.join(BODY)}</body></html>"
    )


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    cmd = [CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_path.as_uri()]
    subprocess.run(cmd, check=True, capture_output=True, timeout=300)


def page_texts(pdf_path: Path) -> list[str]:
    tmp = Path(tempfile.mkdtemp(prefix="guide_txt_"))
    subprocess.run([GS, "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=txtwrite", f"-sOutputFile={tmp}/p%04d.txt", str(pdf_path)], check=True, capture_output=True)
    files = sorted(tmp.glob("p*.txt"))
    texts = [re.sub(r"\s+", "", f.read_text(errors="ignore")) for f in files]
    shutil.rmtree(tmp, ignore_errors=True)
    return texts


def find_pages(pdf_path: Path) -> tuple[dict, int]:
    texts = page_texts(pdf_path)
    toc_end = max((i for i, t in enumerate(texts) if "Contents" in t[:40] or t.startswith("Contents")), default=1)
    # the contents pages are the pages that list the first heading and the last heading together
    first, last = re.sub(r"\s+", "", TOC[0][1]), re.sub(r"\s+", "", TOC[-1][1])
    toc_end = max((i for i, t in enumerate(texts[:8]) if first in t and last in t), default=toc_end)
    pages, cur = {}, toc_end + 1
    for level, title, sid in TOC:
        key = re.sub(r"\s+", "", title)
        for i in range(cur, len(texts)):
            if key in texts[i]:
                pages[sid] = str(i + 1)
                cur = i
                break
        else:
            print("  (page not found for)", title)
    return pages, len(texts)


def build_pdf() -> int:
    out_pdf = Path(ARGS.out)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    html_path = FIGDIR / "study_guide.html"
    html_path.write_text(assemble(None))
    tmp_pdf = FIGDIR / "_pass1.pdf"
    print_pdf(html_path, tmp_pdf)
    pages, n = find_pages(tmp_pdf)
    html_path.write_text(assemble(pages))
    print_pdf(html_path, out_pdf)
    pages2, n2 = find_pages(out_pdf)
    if pages2 != pages:  # the contents page length did not change, but verify
        html_path.write_text(assemble(pages2))
        print_pdf(html_path, out_pdf)
        n2 = find_pages(out_pdf)[1]
    tmp_pdf.unlink(missing_ok=True)
    return n2


print("Drawing figures...")
for _f in FIGURES:
    _f()
if ARGS.figures_only:
    raise SystemExit(0)

# ==============================================================================================
# CONTENT
# ==============================================================================================
# ---------------------------------------------------------------- 1. How to use + project
chapter("How to use this guide, and the project in one page",
        "This guide is for you, the person who must stand in front of the examiner and explain the project. "
        "Nothing here needs more than basic Python. Every idea is explained in simple words first, then shown on a tiny example.")
section("How to use this guide")
p("You built this project with an AI assistant. That is fine, but in the viva you must be able to say <i>what each part does and why it is there</i>. "
  "This guide gives you the words. Read it in this order:")
table(["Step", "Read", "Why"], [
    ["1", "This chapter and chapters 2 and 3", "The big picture, the kind of problem it is, and the data."],
    ["2", "Chapter 4 (duplicate leaves)", "The most interesting thing we found. Examiners like this story."],
    ["3", "Chapters 7, 8 and 9", "The two models and how we measured them. This is the core of the assignment."],
    ["4", "Chapter 10 (scenarios)", "Ten short stories, each with a sentence to say in the viva."],
    ["5", "Chapter 13 (viva questions) and the cheat sheet", "Practise answering out loud. Do this the day before."],
    ["Anytime", "Chapter 5 (tools) and the A-Z glossary", "Look up a word you do not know."],
], "howto", ["16%", "34%", "50%"])
p("Concepts and tools are explained on <b>cards</b> that always have the same parts. Here is the layout, filled in for a tiny idea:")
card("Example card: a list comprehension", "A short way to build a new list from an old one, written inside square brackets.",
     "A loop squeezed into one line.", ex("""
     squares = [n * n for n in [1, 2, 3, 4]]
     print(squares)
     """), "<code>src/features.py</code> uses it to build the feature names, for example <code>[f\"lbp_{i}\" for i in range(10)]</code>.",
     "Forgetting that the new list is built completely at once; for huge data that uses memory.", "Python")
callout("tip", "Colour code", "<b>Green boxes</b> are tips. <b>Blue boxes</b> are key ideas to remember. <b>Orange boxes</b> are warnings. "
        "<b>Red boxes</b> are things that would be wrong to say. Story boxes in chapter 10 have a green bar at the top; the last line of each is a sentence to use in the viva.")
callout("key", "About the numbers", "Every result in this guide (accuracy, chosen k, number of leaked photos...) was read from <code>artifacts/metrics.json</code> "
        "when the PDF was built. If the models are retrained, run <code>scripts/make_study_guide.py</code> again and the guide updates itself. "
        "Figures called <i>illustration</i> are small made-up examples that show an idea; they are not project results.")

section("The project in one page")
table(["", ""], [
    ["Problem", "A photo of a mango leaf is taken. Is the leaf healthy, or which of 7 diseases or pests has damaged it? "
                "Farmers lose crops when this is noticed late."],
    ["Goal", "Build a program that looks at a leaf photo and names one of [[n_classes]] classes: " + ", ".join(CLASSES) + "."],
    ["Data", "MangoLeafBD from Kaggle: [[n_total]] photos, [[n_classes]] classes, 500 photos per class."],
    ["Assignment", "Machine Learning Theory, Assignment 3: apply <b>kNN</b> and <b>XGBoost</b> on a Plants/Fruits dataset, train kNN for <b>at least 50 epochs</b>, "
                   "and hand in a <b>comparison report and slides</b>."],
    ["What we built", "A program that turns each photo into [[n_feat]] hand-made numbers (colour, spots, edges, texture), trains kNN and XGBoost on those numbers, "
                      "compares them fairly, and shows everything in a small web app."],
    ["Not used", "No neural networks, no CNN, no RNN. An earlier version used a MobileNet CNN and a BiGRU RNN. They were removed because the course has not taught them "
                 "and because the assignment asks for kNN and XGBoost."],
], "howto", ["17%", "83%"])
fig("pipeline.png", "The whole project on one picture. The orange box is the bridge between a photo and the two models.", "68%")
section("Results at a glance")
table(["Model", "Test accuracy", "Macro F1", "Mistakes", "Log loss", "Cross-validation"], [
    ["kNN", "[[knn_acc]]", "[[knn_f1]]", "[[knn_err]] of [[test_n]]", "[[knn_ll]]", "[[knn_cv]]"],
    ["XGBoost", "[[xgb_acc]]", "[[xgb_f1]]", "[[xgb_err]] of [[test_n]]", "[[xgb_ll]]", "[[xgb_cv]]"],
], "", ["14%", "16%", "13%", "19%", "13%", "25%"])
p("[[verdict_fewer]] [[gap_note]] The model chosen as <b>best</b> on the validation set is <b>[[best_model]]</b> (we choose on validation, never on the test set; chapter 9 explains why).")
callout("warn", "Limits to say out loud", "One dataset only. Photos have similar backgrounds and lighting. The program always answers with one of the 8 classes, "
        "even for a photo of something that is not a mango leaf. Accuracy on field photos was not measured.")

# ---------------------------------------------------------------- 2. What kind of problem
chapter("What kind of problem is this?",
        "Before any code: what <i>type</i> of machine-learning problem did we solve? Getting this name right is the first thing a viva examiner checks. "
        "Short answer: <b>supervised, multi-class classification</b>. This chapter explains every word in that sentence.")
section("Three kinds of learning")
fig("ml_types.png", "The three families of machine learning. We use the first one.")
card("Supervised learning", "Learning from examples where every example comes with the correct answer (the label). The model learns the link between input and answer, then predicts answers for new inputs.",
     "A student with an answer key: practise, check, improve.", ex("""
     photo_features = [0.12, 0.80, 0.03]   # 3 of the 96 numbers of one leaf
     label = "Anthracnose"                  # the answer a human gave
     print(len(photo_features), "numbers ->", label)
     """), "Every photo in <code>data/raw/&lt;class&gt;/</code> sits in a folder named after its class. <code>src/dataset.py</code> turns the folder name into the label.", tag="our case")
card("Unsupervised learning", "Learning from data that has no answers. The model looks for structure: groups, patterns, or a simpler view of the data.",
     "Sorting a pile of leaves into piles of similar leaves without anyone telling you the names.", ex("""
     from sklearn.cluster import KMeans
     import numpy as np
     points = np.array([[1, 1], [1.2, 0.8], [8, 8], [8.3, 7.9]])
     print(KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(points))
     """), "Not used for the models. PCA (chapter 9) is an unsupervised trick, and we use it only to <i>draw</i> the feature space.")
card("Reinforcement learning", "An agent takes actions in a world and receives rewards or penalties. It learns a strategy that collects the most reward over time.",
     "Training a dog with treats, or a program learning chess by playing itself.", "",
     "Not used. There are no actions and no rewards in a leaf photo problem; each photo is judged on its own.")
section("Regression or classification?")
fig("reg_clf.png", "Left: the answer is a number on a scale (regression). Right: the answer is one of a few names (classification).")
table(["", "Regression", "Classification"], [
    ["The answer is", "a number on a scale", "a category (a name)"],
    ["Example on leaves", "leaf area in cm<sup>2</sup>, fruit weight in grams", "which of the 8 conditions the leaf has"],
    ["Wrong means", "off by some amount (a little wrong or very wrong)", "right or wrong (or one kind of confusion)"],
    ["How we score it", "MSE, RMSE, MAE, R<sup>2</sup>", "accuracy, precision, recall, F1, confusion matrix"],
], "howto", ["22%", "38%", "40%"])
section("Linear regression")
card("Linear regression", "A method that predicts a number by drawing the best straight line (or flat plane) through the data: <code>y = w x + b</code>. "
     "'Best' means the line that makes the total of the squared leftovers (residuals) smallest.",
     "Connect the dots with one straight ruler line, then read your answer off the line.",
     ex("""
     import numpy as np
     x = np.array([1, 2, 3, 4, 5, 6])                 # leaf length (cm)
     y = np.array([2.1, 2.9, 4.2, 4.8, 6.3, 6.9])     # leaf area (toy units)
     slope, intercept = np.polyfit(x, y, 1)
     print("line: y =", round(slope, 2), "* x +", round(intercept, 2))
     print("prediction for length 7:", round(slope * 7 + intercept, 2))
     """), "Not used. It would be the right family if we wanted to predict a <i>number</i>, such as the percentage of the leaf that is damaged.",
     "Using linear regression to predict class numbers 1..8. The numbers are names, not amounts, so 'class 3 is between 2 and 4' means nothing.", "Regression")
fig("linreg_logreg.png", "Left: linear regression, with the red leftovers it tries to shrink. Right: the sigmoid curve used by logistic regression (next section).")
section("Logistic regression (a classifier, despite the name)")
card("Logistic regression", "A classification method. It computes a score <code>z = w1 x1 + w2 x2 + ... + b</code>, squeezes it into 0..1 with the <b>sigmoid</b> <code>1 / (1 + e<sup>-z</sup>)</code>, "
     "and reads the result as a <b>probability</b> of the 'yes' class. For many classes the generalisation is <b>softmax</b>, which turns one score per class into probabilities that add up to 1.",
     "Like linear regression, but the answer is a probability, so you can choose a class. The name 'regression' is historical; the job is classification.",
     ex("""
     import numpy as np
     sigmoid = lambda z: 1 / (1 + np.exp(-z))
     print("sigmoid of -4, 0, 3:", sigmoid(np.array([-4, 0, 3])).round(2))
     scores = np.array([2.1, 0.3, 4.2])               # one score per class
     print("softmax:", (np.exp(scores) / np.exp(scores).sum()).round(2))
     from sklearn.linear_model import LogisticRegression
     X = [[1, 1], [1, 2], [2, 1], [8, 8], [8, 9], [9, 8]]
     y = [0, 0, 0, 1, 1, 1]
     m = LogisticRegression().fit(X, y)
     print("class of [2,2] and [8,7]:", m.predict([[2, 2], [8, 7]]))
     """), "Not used. XGBoost uses the same softmax idea at its last step (chapter 8); logistic regression itself is not in the repository.",
     "Thinking 'regression' in the name means it predicts numbers. It outputs a probability, then a class.", "Classification")
section("Binary, multi-class and multi-label")
fig("label_types.png", "Three shapes of classification. Ours is the middle one.")
card("Binary vs multi-class vs multi-label", "<b>Binary</b>: exactly two possible answers. <b>Multi-class</b>: three or more possible answers, but exactly one is right. "
     "<b>Multi-label</b>: several labels can be true for the same item at once.",
     "Binary is a yes/no question. Multi-class is a multiple-choice question with one right option. Multi-label is a 'tick all that apply' question.",
     ex("""
     binary      = "healthy"                      # 1 of 2
     multi_class = "Powdery Mildew"               # 1 of 8  (our project)
     multi_label = ["Anthracnose", "Gall Midge"]  # any number of tags
     print(type(binary).__name__, type(multi_class).__name__, type(multi_label).__name__)
     """), "Our task is <b>multi-class</b>: <code>predicted_class</code> in <code>src/inference.py</code> is one name chosen with <code>np.argmax</code> over 8 probabilities.",
     "Calling our project multi-label because a leaf might have two problems. In this dataset each photo has exactly one label, so it is multi-class.")
section("Where kNN and XGBoost fit")
fig("model_fit.png", "Our setting: 96 numbers in, one of 8 labels out.")
card("kNN and XGBoost can do both jobs", "Both are general methods. kNN predicts by looking at neighbours: it takes their <i>majority class</i> (classification) or their <i>average value</i> (regression). "
     "XGBoost adds decision trees whose leaves hold class scores (classification) or numbers (regression).",
     "The method and the job are two different things. A hammer can build a table or a shed.",
     ex("""
     from sklearn.neighbors import KNeighborsRegressor
     X = [[1], [2], [3], [10]]
     y = [10, 12, 14, 50]                # numbers, so this is regression
     r = KNeighborsRegressor(n_neighbors=3).fit(X, y)
     print("kNN regression for x=2.5:", r.predict([[2.5]])[0])
     from xgboost import XGBRegressor
     xr = XGBRegressor(n_estimators=30, max_depth=2, learning_rate=0.3).fit(X, y)
     print("XGBoost regression for x=2.5:", round(float(xr.predict([[2.5]])[0]), 1))
     """),
     "We use <code>KNeighborsClassifier</code> and <code>XGBClassifier</code> (<code>src/train_pipeline.py</code>): input = [[n_feat]] numbers, output = one of [[n_classes]] labels.")
section("Why ours is supervised multi-class classification")
ol("<b>Supervised</b>: every training photo has a known label (its folder name).",
   "<b>Classification</b>: the answer is a name (a category), not a number on a scale.",
   "<b>Multi-class</b>: there are 8 possible names and exactly one is right for each photo.")
section("Why accuracy, F1 and the confusion matrix, not MSE or R2")
fig("mse_vs_acc.png", "Class numbers are only labels. 'Off by one' has no meaning for classes.")
card("MSE and R-squared (the regression scores)", "<b>MSE</b> (mean squared error) is the average of (true - predicted)<sup>2</sup>. <b>R<sup>2</sup></b> says how much better the model is than always guessing the average: 1 is perfect, 0 is no better than the average.",
     "They measure <i>how far off</i> a number is. For classes there is no 'how far', only right or wrong, so we count right and wrong instead.",
     ex("""
     from sklearn.metrics import mean_squared_error, r2_score
     y_true = [3, 5, 7]
     y_pred = [2.5, 5.5, 8]
     print("MSE:", round(mean_squared_error(y_true, y_pred), 2))
     print("R2 :", round(r2_score(y_true, y_pred), 2))
     """), "Not used in this project. We use accuracy, precision, recall, F1, log loss, ROC-AUC and the confusion matrix (chapter 9). "
     "Log loss is the one that looks at probabilities.",
     "Reporting R<sup>2</sup> for a classifier. It is not defined for labels.", "Metrics")
section("Cheat table: if the output is ___ then use ___")
table(["If the output is...", "It is a...", "Typical methods", "Typical scores", "Example here"], [
    ["a number on a scale", "regression", "linear regression, kNN regressor, XGBoost regressor", "MSE, RMSE, MAE, R<sup>2</sup>", "leaf area, fruit weight"],
    ["yes / no", "binary classification", "logistic regression, kNN, XGBoost", "accuracy, precision, recall, F1, ROC-AUC", "sick or healthy"],
    ["one of 3+ names", "multi-class classification", "softmax regression, kNN, XGBoost", "accuracy, macro F1, confusion matrix, log loss", "<b>our 8 classes</b>"],
    ["several tags at once", "multi-label classification", "one yes/no model per tag, or special models", "per-tag F1, Hamming loss", "a leaf with two problems"],
    ["no answer given", "clustering / unsupervised", "k-means, PCA", "silhouette, visual checks", "grouping unlabeled leaves"],
], "", ["20%", "17%", "25%", "22%", "16%"])
QA_PROBLEM = [
    ("Is this a regression or a classification problem?", "Classification. The answer is a category (one of 8 names), not a number on a scale."),
    ("Why is this not logistic regression?", "It could be done with multinomial logistic regression (softmax regression); that is a valid classifier. The assignment asked for kNN and XGBoost, so we used those. "
     "We could add logistic regression as a baseline."),
    ("Is XGBoost a regression method?", "XGBoost is a general method. It has a regressor for numbers and a classifier for categories. We use <code>XGBClassifier</code>, so it classifies. "
     "Inside, its trees still produce numbers (scores), and softmax turns them into class probabilities."),
    ("Why not use MSE or R-squared?", "They measure distance between numbers. Class labels are names, so only right or wrong counts. We use accuracy, F1 and the confusion matrix, plus log loss for the probabilities."),
    ("Is it multi-label?", "No. Each photo has exactly one label in this dataset, so it is multi-class. A real leaf could have two problems; that would need a multi-label setup."),
]
out('<div class="callout key"><div class="co-title">Viva questions for this chapter</div>' + "".join(
    f'<div class="qa"><div class="q">{q}</div><div class="a">{a}</div></div>' for q, a in QA_PROBLEM) + "</div>")


# ---------------------------------------------------------------- 3. The data
from src.disease_info import DISEASE_METADATA  # noqa: E402  (plain dictionary, no heavy imports)

chapter("The data", "A model can only be as good as the data it learns from. This chapter explains what is in the dataset and how we cut it into three sets.")
section("The dataset and its 8 classes")
p("We use <b>MangoLeafBD</b> (Kaggle: <code>aryashah2k/mango-leaf-disease-dataset</code>). It has <b>[[n_total]] colour photos</b> of mango leaves in <b>[[n_classes]] classes</b>, "
  "with exactly 500 photos per class. The photos are small: about " + f"{DATA['avg_width']:.0f} x {DATA['avg_height']:.0f}" + " pixels on average. "
  "Each class has its own folder, and the folder name is the label.")
fig("classes.png", "One real photo of each class (taken from <code>demo_images/</code>, which holds test-set photos).")
rows = []
short_note = {"Healthy": "no problem"}
for c in CLASSES:
    d = DISEASE_METADATA.get(c, {})
    sym = d.get("symptoms", "")
    sym = sym.split(";")[0].split(".")[0]
    rows.append([f"<b>{c}</b>", esc(d.get("scientific_agent", "")), esc(d.get("severity", "")), esc(sym[:110] + ("..." if len(sym) > 110 else ""))])
table(["Class", "Cause (from src/disease_info.py)", "Severity", "What it looks like"], rows, "", ["15%", "28%", "10%", "47%"])
callout("warn", "Careful with the medical words", "The cause, severity and treatment texts in the app come from <code>src/disease_info.py</code>. They are background information for the demo, not something the models learned or measured.")
section("What an image is to a computer")
p("A computer does not see a leaf. It sees a <b>grid of numbers</b>. Each little square of the grid is a <b>pixel</b>, and each pixel has three numbers from 0 to 255: "
  "how much <b>red</b>, <b>green</b> and <b>blue</b> light it has. Colour photos are three grids stacked together, one per colour <b>channel</b>.")
fig("pixels.png", "A real 6 x 6 patch (red square) from a leaf, and the red, green and blue numbers behind it. Low numbers are dark, high numbers are bright.")
fig("channels.png", "The same photo split into its three channels. Healthy tissue is bright in the green channel; damage changes the balance of the three.")
card("Image as a NumPy array", "A NumPy array of shape (height, width, 3) with values 0..255. <code>Image.open</code> from Pillow reads the file; <code>np.array</code> turns it into numbers.",
     "A photo is a 3D table of numbers: rows, columns, colours.", ex("""
     from PIL import Image
     import numpy as np
     img = np.array(Image.open("demo_images/healthy_1.jpg").convert("RGB"))
     print("shape (height, width, channels):", img.shape)
     print("top-left pixel (R, G, B):", img[0, 0])
     print("mean of each channel:", img.reshape(-1, 3).mean(axis=0).round(1))
     """), "<code>src/features.py</code> resizes every photo to 224 x 224 and works on these arrays.",
     "Mixing up the order. Pillow and NumPy give (height, width), OpenCV also gives BGR order when it reads files itself. We convert carefully.", "Data")
section("Balanced classes")
fig("balance.png", "The classes have the same size, so a model cannot score high just by guessing the biggest class.")
p("Every class has 500 photos. This is called a <b>balanced</b> dataset. If one class had 90% of the photos, a lazy model that always says that class would be 90% accurate and useless. "
  "Because ours is balanced, plain accuracy is a fair first number. We still report macro F1, which treats all classes equally.")
section("Train, validation and test: why three sets")
p("We cut the photos into three piles of about 70%, 15% and 15%. A good way to remember why: <b>practice questions, a mock exam, and the final exam</b>.")
fig("splits.png", "The three sets, with the exact photo counts read from the results file.")
table(["Set", "Like...", "What we do with it", "How often we may look"], [
    ["Train ([[n_train]])", "practice questions", "The models learn from these photos (kNN stores them; XGBoost builds its trees from them).", "as often as needed"],
    ["Validation ([[n_val]])", "a mock exam", "Choose settings (for example which XGBoost candidate) and choose the best model.", "many times"],
    ["Test ([[n_test]])", "the final exam", "One honest score at the very end. Never used to choose anything.", "once"],
], "", ["20%", "18%", "42%", "20%"])
callout("key", "Why not just two sets?", "If you tune settings until the test score looks good, the test set has quietly become part of training, and the final number is too optimistic. "
        "A third, untouched set keeps the final score honest. In this project the test set is used only to report results, and the best model is picked on validation.")
card("Stratified split", "A split that keeps the class proportions the same in every part. If a class is 12.5% of all photos, it is about 12.5% of train, validation and test.",
     "Make sure each pile has a fair share of every kind of leaf.", ex("""
     from sklearn.model_selection import train_test_split
     labels = ["a"] * 8 + ["b"] * 4
     train, test = train_test_split(labels, test_size=0.25, stratify=labels, random_state=0)
     print("train:", {c: train.count(c) for c in "ab"}, " test:", {c: test.count(c) for c in "ab"})
     """), "<code>build_manifest</code> in <code>src/dataset.py</code> first made a stratified 70/15/15 split with <code>train_test_split</code>. "
     "The final split is made by <code>grouped_split</code> in <code>src/dedup.py</code>, which does the same per class but keeps duplicate photos together (next chapter).",
     "Forgetting <code>random_state</code>. Without it the split changes every run and results cannot be repeated.", "scikit-learn")

# ---------------------------------------------------------------- 4. Duplicates and leakage
chapter("The big scenario: duplicate leaves and data leakage",
        "The most important thing we learned in this project is that a high test score can be a lie. This chapter tells that story step by step.")
section("What is data leakage?")
p("<b>Data leakage</b> means information from the test set sneaks into training, so the model is tested on things it has effectively already seen. "
  "The score then looks great, but it does not tell you how the model will do on new data.")
callout("tip", "Analogy", "Imagine the final exam contains the exact same questions as the practice sheet. Everybody scores 100%, but nobody has shown they understand the subject. "
        "A leaked test set is a final exam with the practice questions in it.")
section("The dataset has duplicate leaves")
p("MangoLeafBD contains several photos of the <b>same leaf</b>: byte-identical copies, burst shots taken a moment apart, zoomed versions and rotated versions. "
  "If we split the photos at random, one version lands in training and another in the test set. kNN is hurt the most: it simply looks for the most similar stored photo, and the twin is almost the same picture.")
fig("orb_matches.png", "Two different photo files of one real leaf, rotated and zoomed. Green lines join keypoints that ORB matched and that agree on one rotate/zoom/shift.", kind="wide")
fig("leak_toy.png", "Illustration. Colours are leaves, circles are photos. A random split separates twins; a grouped split keeps each leaf on one side.")
section("How we found the twins")
fig("dedup_flow.png", "The duplicate finder in five steps (<code>find_photo_groups</code> in <code>src/dedup.py</code>).")
p(f"Comparing every photo with every other photo with the careful method would take far too long. So we do it in two stages: a <b>cheap guess</b> and a <b>careful check</b>.")
card("Cosine similarity and nearest neighbours (the cheap guess)", "Cosine similarity measures the angle between two lists of numbers: 1 means they point the same way, 0 means unrelated. "
     "The <i>nearest neighbours</i> of a photo are the photos with the highest similarity.",
     "Two photos of the same leaf have almost the same 96 numbers, so they point the same way. We only look at the [[neigh]] most similar photos of each photo, not all 4,000.",
     ex("""
     import numpy as np
     a, b, c = np.array([3, 1]), np.array([6, 2]), np.array([1, 3])
     cos = lambda u, v: u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
     print("a vs b:", round(cos(a, b), 2), "  a vs c:", round(cos(a, c), 2))
     """), "<code>find_photo_groups</code> standardises the features, divides each row by its length, and multiplies the matrix by its transpose: <code>similarity = unit @ unit.T</code> gives all the cosine similarities at once. "
     "<code>NEIGHBOURS = [[neigh]]</code>. Only pairs from the same class are checked.",
     "Trusting similarity alone. Two different leaves can be similar; that is why a second check exists.", "Idea")
card("md5 hash (exact copies)", "A short fingerprint of a file's bytes. If two files have the same md5, they are byte-for-byte identical.",
     "A quick way to find exact copies without looking at the pictures.", ex("""
     import hashlib
     print(hashlib.md5(b"leaf photo").hexdigest() == hashlib.md5(b"leaf photo").hexdigest())
     print(hashlib.md5(b"leaf photo").hexdigest() == hashlib.md5(b"leaf photo!").hexdigest())
     """), "<code>digests = [hashlib.md5(Path(p).read_bytes()).hexdigest() for p in paths]</code> in <code>src/dedup.py</code>. Identical digests are joined without any further check.")
card("ORB keypoints", "ORB finds <b>keypoints</b> (corners and blobs that are easy to find again) in a photo and describes each with a short binary code. "
     "The same spot on the same leaf gets a similar code even if the photo is rotated or zoomed.",
     "Pick out the distinctive dots on a leaf, such as spots and vein corners, and write a note for each so you can find them in another photo.",
     ex("""
     import cv2
     img = cv2.imread("demo_images/healthy_1.jpg", cv2.IMREAD_GRAYSCALE)
     orb = cv2.ORB_create(1500)
     keypoints, descriptors = orb.detectAndCompute(img, None)
     print("keypoints found:", len(keypoints), " descriptor shape:", descriptors.shape)
     """), "<code>orb = cv2.ORB_create(1500)</code> and <code>orb.detectAndCompute(...)</code> in <code>src/dedup.py</code>.")
card("Matching and the ratio test", "A brute-force matcher (<code>BFMatcher</code>) compares every descriptor of photo 1 with every descriptor of photo 2 (Hamming distance for binary codes). "
     "The <b>ratio test</b> keeps a match only if the best candidate is clearly better than the second best (distance &lt; 0.75 x second distance).",
     "Only trust a match when one candidate stands out. If two candidates look the same, the match is probably a coincidence.", "",
     "<code>matcher.knnMatch(d1, d2, k=2)</code> and <code>pair[0].distance &lt; 0.75 * pair[1].distance</code>. At least 12 good matches are needed to continue.")
card("RANSAC", "Random Sample Consensus. Repeat many times: pick a few matches at random, fit a simple transformation (here rotate + zoom + shift), and count how many other matches agree. Keep the transformation with the most agreeing matches (the <b>inliers</b>).",
     "A crowd of witnesses where some lie. RANSAC finds the story most of them agree on and ignores the liars.",
     ex("""
     import numpy as np
     rng = np.random.default_rng(0)
     x = np.arange(10.0); y = 2 * x + 1
     y[[2, 7]] = [30, -20]                   # two wrong matches
     best = 0
     for _ in range(50):
         i, j = rng.choice(10, 2, replace=False)
         a = (y[j] - y[i]) / (x[j] - x[i]); b = y[i] - a * x[i]
         best = max(best, int((abs(y - (a * x + b)) < 1).sum()))
     print("most points that agree on one line:", best, "of 10")
     """), "<code>cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)</code>. Two photos are the same leaf when at least <code>MIN_INLIERS = [[min_inl]]</code> matches agree.",
     "Thinking the matches are all correct. Most wrong matches are thrown away by RANSAC, which is exactly its job.")
p("Here is the real check, written as a tiny experiment on a real photo and a rotated copy of it:")
out('<div class="snippet">' + ex('''
import cv2, numpy as np
a = cv2.imread("demo_images/healthy_1.jpg", cv2.IMREAD_GRAYSCALE)
h, w = a.shape
M = cv2.getRotationMatrix2D((w / 2, h / 2), 25, 1.15)        # rotate 25 degrees, zoom 15%
b = cv2.warpAffine(a, M, (w, h))
orb, bf = cv2.ORB_create(1500), cv2.BFMatcher(cv2.NORM_HAMMING)
(k1, d1), (k2, d2) = orb.detectAndCompute(a, None), orb.detectAndCompute(b, None)
good = [m[0] for m in bf.knnMatch(d1, d2, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
src = np.float32([k1[m.queryIdx].pt for m in good]); dst = np.float32([k2[m.trainIdx].pt for m in good])
_, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
print("good matches:", len(good), " inliers:", int(mask.sum()))
''') + "</div>")
card("Union-find (disjoint set)", "A tiny data structure that keeps track of groups. <code>find</code> says which group an item is in; <code>union</code> merges two groups.",
     "Start with everyone alone. Each time two photos are verified as the same leaf, merge their groups. At the end, each group is one leaf.",
     ex("""
     parent = list(range(6))                      # photos 0..5, each in its own group
     def root(a):
         while parent[a] != a:
             parent[a] = parent[parent[a]]        # shortcut to speed up later searches
             a = parent[a]
         return a
     for a, b in [(0, 1), (1, 2), (3, 4)]:         # verified pairs
         parent[root(a)] = root(b)
     print([root(i) for i in range(6)])
     """), "<code>parent = list(range(len(df)))</code>, <code>root(a)</code> and <code>parent[root(i)] = root(j)</code> in <code>find_photo_groups</code>. "
     "It is why a chain A-B, B-C puts all three photos in one group even if A and C were never compared directly.", tag="Algorithm")
fig("unionfind.png", "Illustration of union-find: verified pairs become connected groups.")
card("StratifiedGroupKFold", "A cross-validation splitter that (1) keeps all members of a group in the same fold and (2) tries to keep class proportions similar in every fold.",
     "Cross-validation that respects the 'same leaf stays together' rule.", ex("""
     from sklearn.model_selection import StratifiedGroupKFold
     import numpy as np
     y = np.array([0, 1] * 6)
     groups = np.repeat(np.arange(6), 2)           # 6 leaves, 2 photos each
     for tr, te in StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0).split(y, y, groups):
         print("test leaves:", sorted(set(groups[te])), " overlap with train:", set(groups[te]) & set(groups[tr]))
     """), "<code>skf5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)</code> in <code>src/train_pipeline.py</code>, used for XGBoost cross-validation and for the kNN grid search.", tag="scikit-learn")
section("What we did about it")
ol("Extract the [[n_feat]] features for all photos (this is needed anyway).",
   "For every photo, take the [[neigh]] most similar photos of the same class (cosine similarity) as <i>candidates</i>.",
   "Join two photos if their files are identical (md5) or if ORB + RANSAC finds at least [[min_inl]] agreeing keypoints.",
   "Union-find turns all joined pairs into <b>groups</b>: [[n_groups]] groups for [[n_total]] photos.",
   "<code>grouped_split</code> then deals out <i>whole groups</i> to train, validation and test, class by class, aiming for 70/15/15.")
fig("group_sizes.png", "How many photos each leaf has. Most leaves appear once; some appear many times (this is the real grouping from the training run).", "72%")
p("<b>Honest limit:</b> the detection is automatic. A few twins may remain undetected, and a few different-but-similar leaves may have been grouped together. The groups are good, not perfect.")
section("The numbers")
table(["Question", "Answer (from metrics.json)"], [
    ["Test photos in the old random 70/15/15 split", "[[audit_n]]"],
    ["How many had a twin in train or validation?", "<b>[[leaked]]</b>"],
    ["kNN accuracy, random split vs grouped split", "[[rand_k]] vs [[grp_k]]"],
    ["XGBoost accuracy, random split vs grouped split", "[[rand_x]] vs [[grp_x]]"],
    ["Final sizes (grouped split)", "[[n_train]] train, [[n_val]] validation, [[n_test]] test"],
], "howto", ["58%", "42%"])
fig("audit.png", "The same two models scored on a random split and on the grouped split.", "50%")
callout("warn", "Read this number carefully", "The random-split test set and the grouped test set are <b>different</b> sets of photos, so the difference between the two scores is not entirely caused by leakage. "
        "What is solid is the count: [[leaked]] of [[audit_n]] random-split test photos had a twin in the other sets. That alone shows the random test was not a fresh exam.")
callout("key", "The lesson", "Always ask: <i>can the test set contain near-copies of training data?</i> If yes, group first, then split. "
        "A slightly lower honest score is worth more than a high score that cannot be trusted.")


# ---------------------------------------------------------------- 5. Tools and libraries
chapter("Tools and libraries glossary",
        "Every library in this project, in the order you meet them. Each card says what it is, what it is used for, and shows a tiny example that was really run. "
        "Only things that are really used in the repository are listed.")
section("Python itself")
card("pathlib.Path", "A class for file and folder paths. It handles slashes for you and has handy methods like <code>.read_text()</code>, <code>.exists()</code>, <code>.glob()</code> and the <code>/</code> operator to join paths.",
     "Treat a file path as an object, not as a plain string.", ex("""
     from pathlib import Path
     p = Path("demo_images") / "healthy_1.jpg"
     print(p.name, "|", p.suffix, "|", p.exists())
     """), "Everywhere: <code>raw_dir = data_dir / \"raw\"</code> in <code>src/dataset.py</code>, <code>Path(__file__).resolve().parent.parent</code> to find the project folder.",
     "Building paths by joining strings with '/'. That breaks on other operating systems.", "Python")
card("json", "A standard format for saving simple data (numbers, text, lists, dictionaries) as text. Python's <code>json</code> module converts between JSON text and Python objects.",
     "A way to save results so another program (or you later) can read them.", ex("""
     import json
     data = {"best_k": 1, "classes": ["Healthy", "Die Back"]}
     text = json.dumps(data)
     print(text)
     print(json.loads(text)["classes"][0])
     """), "<code>artifacts/metrics.json</code> holds every result; <code>json.loads(path.read_text())</code> reads it back. <code>links.json</code> holds the group members.", tag="Python")
card("f-strings", "Strings that start with <code>f</code> and can contain Python expressions inside <code>{}</code>. They are the easiest way to put numbers into text.",
     "A sentence with blanks that Python fills in.", ex("""
     acc = 0.98166
     k = 1
     print(f"accuracy {acc * 100:.2f}% with k={k}")
     """), "<code>print(f\"[Pipeline] Loaded {len(df)} images across {len(class_names)} classes\")</code> in <code>src/train_pipeline.py</code>.",
     "Forgetting the <code>f</code> in front, so the braces print as plain text.", "Python")
card("Comprehensions, dict and list", "Short one-line ways to build a list (<code>[...]</code>) or a dictionary (<code>{key: value ...}</code>) from a loop. A <b>dict</b> maps keys to values.",
     "A loop and a collection in one line. A dict is a phone book: look up by name, get the number.", ex("""
     classes = ["Healthy", "Die Back"]
     class_to_idx = {name: i for i, name in enumerate(classes)}
     print(class_to_idx)
     print([c.lower() for c in classes])
     """), "<code>class_to_idx = {name: idx for idx, name in enumerate(class_names)}</code> in <code>build_manifest</code>.", tag="Python")
card("Type hints and <code>from __future__ import annotations</code>", "Notes in the code that say what type a function takes and returns, like <code>def pct(v: float) -&gt; str</code>. Python does not enforce them; they help readers and editors. "
     "The <code>__future__</code> line lets annotations be written in newer style on older Python versions.",
     "Labels on the boxes: 'this function wants a float and gives back text'.", ex("""
     def pct(value: float, digits: int = 2) -> str:
         return f"{value * 100:.{digits}f}%"
     print(pct(0.985))
     """), "Every file in <code>src/</code> starts with <code>from __future__ import annotations</code> and uses hints such as <code>Dict[str, Any]</code> and <code>List[str]</code>.", tag="Python")
card("Functions and classes", "A <b>function</b> is a named block of code you can call. A <b>class</b> bundles data and the functions that use it; an <b>object</b> is one instance of a class.",
     "A function is a recipe. A class is a kitchen with its tools already set up.", ex("""
     class Counter:
         def __init__(self):
             self.n = 0
         def add(self):
             self.n += 1
     c = Counter(); c.add(); c.add()
     print(c.n)
     """), "<code>PlantDiseaseInferenceEngine</code> in <code>src/inference.py</code> loads the two models once in <code>__init__</code> and has methods <code>predict_image</code>, <code>explain</code> and <code>occlusion_map</code>.", tag="Python")
card("try / except and raise", "<code>try</code> runs code that might fail; <code>except</code> handles the failure instead of crashing; <code>raise</code> reports an error on purpose.",
     "Plan B for when something goes wrong, such as a damaged image file.", ex("""
     try:
         int("not a number")
     except ValueError as e:
         print("caught:", e)
     """), "<code>build_manifest</code> skips unreadable image files; <code>app/main.py</code> raises <code>HTTPException(400)</code> when an upload is not an image.", tag="Python")
card("with-statement", "<code>with</code> opens something, runs a block, and <b>always closes it afterwards</b>, even if an error happens.",
     "Borrow a tool and be sure it is returned.", ex("""
     from pathlib import Path
     with open("demo_images/demo_manifest.json") as f:
         first_line = f.readline().strip()
     print(first_line, "| file closed:", f.closed)
     """), "<code>with Image.open(path) as im:</code> in <code>src/dataset.py</code>, <code>with Pool(...) as pool:</code> in <code>src/features.py</code>, <code>with inference_lock:</code> in <code>app/main.py</code>.", tag="Python")
card("time.perf_counter", "A very precise stopwatch. Call it before and after some code and subtract to get the seconds.",
     "Start the timer, run, stop the timer.", ex("""
     import time
     t0 = time.perf_counter()
     total = sum(range(1_000_000))
     print("took less than a second:", time.perf_counter() - t0 < 1.0)
     """), "All the timings in <code>metrics.json</code> (feature extraction, training, latency per leaf).", tag="Python")
card("multiprocessing.Pool", "Runs the same function on many items at the same time using several CPU cores.",
     "Instead of one person washing 4,000 leaves, eight people wash 500 each.", ex("""
     from multiprocessing import Pool
     def square(n):
         return n * n
     if __name__ == "__main__":
         with Pool(2) as pool:
             print(pool.map(square, [1, 2, 3, 4]))
     """), "<code>extract_batch_paths</code> in <code>src/features.py</code> computes the 96 features of all photos in parallel with <code>pool.map</code>.",
     "Forgetting the <code>if __name__ == \"__main__\":</code> guard on some systems. The function must also be defined at the top level.", "Python")

section("NumPy")
card("NumPy: what it is", "The library for fast arithmetic on arrays of numbers. Almost every other tool here (pandas, OpenCV, scikit-learn, XGBoost) stores data as NumPy arrays.",
     "A very fast spreadsheet of numbers where one command works on a whole column at once, with no loop.", ex("""
     import numpy as np
     a = np.array([1.0, 2.0, 3.0])
     print(a * 2, a.sum(), a.mean())
     """), "A photo is an array of shape (224, 224, 3). The feature table is an array of shape (4000, 96). A single leaf's features are an array of shape (96,).",
     "Using a Python loop over a big array. NumPy functions are hundreds of times faster.", "NumPy")
card("Arrays, shapes and reshape", "<code>np.array</code> makes an array. <code>.shape</code> says its size per dimension. <code>.reshape</code> reorganises the same numbers into another shape, <code>-1</code> meaning 'work it out'.",
     "The same cards, arranged in different rows and columns.", ex("""
     import numpy as np
     row = np.arange(6)
     print(row.shape, "->", row.reshape(2, 3).shape, "->", row.reshape(1, -1).shape)
     """), "<code>features.reshape(1, -1)</code> in <code>src/inference.py</code> turns one leaf's 96 numbers into a table of one row, because scikit-learn always wants a table.",
     "Giving scikit-learn a 1D array for one sample. It needs 2D: rows are samples.", "NumPy")
card("mean, std and axis", "<code>mean</code> is the average, <code>std</code> the spread. <code>axis=0</code> works down each column; <code>axis=1</code> works across each row.",
     "'axis=0' means: collapse the rows, keep one answer per column.", ex("""
     import numpy as np
     X = np.array([[1.0, 10], [3, 30], [5, 50]])
     print(X.mean(axis=0), X.std(axis=0).round(2))
     """), "<code>features.mean(axis=0)</code> and <code>features.std(axis=0)</code> in <code>find_photo_groups</code>; <code>v.mean()</code>, <code>v.std()</code> for colour statistics.", tag="NumPy")
card("argmax, argsort and sorting", "<code>np.argmax</code> returns the <i>position</i> of the largest value. <code>np.argsort</code> returns the positions that would sort the array; <code>[::-1]</code> reverses it.",
     "Not 'what is the biggest?' but 'where is the biggest?'.", ex("""
     import numpy as np
     probs = np.array([0.1, 0.7, 0.2])
     print(np.argmax(probs), np.argsort(probs)[::-1])
     """), "<code>top_idx = int(np.argmax(probs))</code> picks the predicted class in <code>src/inference.py</code>; <code>np.argsort(similarity[i])[::-1][:NEIGHBOURS]</code> picks the most similar photos in <code>src/dedup.py</code>.", tag="NumPy")
card("np.bincount", "Counts how many times each whole number 0, 1, 2, ... appears.",
     "A tally chart.", ex("""
     import numpy as np
     print(np.bincount([0, 2, 2, 1, 2], minlength=4))
     """), "Local binary patterns: <code>np.bincount(_LBP_TABLE[code].ravel(), minlength=10)</code> counts how many pixels fall in each of the 10 texture classes.", tag="NumPy")
card("concatenate, stack", "<code>np.concatenate</code> glues arrays end to end; <code>np.stack</code> piles equal-sized arrays into a new dimension.",
     "Putting the eight groups of numbers side by side to make one row of 96.", ex("""
     import numpy as np
     a, b = np.array([1, 2]), np.array([3, 4, 5])
     print(np.concatenate([a, b]), np.stack([a, a]).shape)
     """), "<code>vec = np.concatenate([color_hsv, color_lab, ..., grid])</code> in <code>extract_features</code>; <code>np.stack(rows)</code> in <code>extract_batch_paths</code>.", tag="NumPy")
card("Broadcasting and boolean masks", "<b>Broadcasting</b>: arithmetic between arrays of different shapes, where the smaller one is repeated automatically. "
     "A <b>boolean mask</b> is an array of True/False; its mean is the fraction of True.",
     "'Subtract this one row from every row' and 'what fraction of pixels satisfy this rule?'", ex("""
     import numpy as np
     X = np.array([[1.0, 10], [3, 30], [5, 50]])
     print((X - X.mean(axis=0)) / X.std(axis=0))     # z-score: row minus column means
     brightness = np.array([10, 200, 30, 250])
     print("share of dark pixels:", np.mean(brightness < 55))
     """), "Standardising features in <code>find_photo_groups</code>; <code>dark = float(np.mean(val &lt; 55))</code> in <code>extract_features</code>.",
     "Using <code>and</code> instead of <code>&amp;</code> for combining masks. Use <code>(a &amp; b)</code> with brackets.", "NumPy")

section("pandas")
card("pandas DataFrame, read_csv, groupby", "pandas holds table data. A <b>DataFrame</b> is a table with named columns. <code>read_csv</code> loads a CSV file; <code>groupby</code> splits rows by a column and lets you count or average each group; "
     "a boolean mask like <code>df[df.split == \"test\"]</code> keeps only some rows.",
     "Excel inside Python.", ex("""
     import pandas as pd
     df = pd.DataFrame({"label": ["a", "a", "b"], "split": ["train", "test", "train"]})
     print(df.groupby("label").size().to_dict())
     print(df[df.split == "test"].shape)
     """), "<code>build_manifest</code> builds a DataFrame of every photo and saves <code>dataset_manifest.csv</code>; <code>app/main.py</code> reads it with <code>pd.read_csv</code>; "
     "<code>export_demo_images</code> uses <code>groupby(\"label_name\")</code>.", "Writing <code>df[df.a == 1 and df.b == 2]</code>. Use <code>&amp;</code> with brackets.", "pandas")

section("Pillow (PIL)")
card("Pillow: Image.open, convert, resize", "The standard Python library for reading and saving image files. <code>Image.open</code> opens a file, <code>.convert(\"RGB\")</code> makes sure it has 3 colour channels, <code>.resize</code> changes its size.",
     "The photo lab: open, fix the format, resize.", ex("""
     from PIL import Image
     im = Image.open("demo_images/healthy_1.jpg")
     print(im.size, im.mode, "->", im.convert("RGB").resize((224, 224)).size)
     """), "<code>extract_features</code> does <code>np.array(pil_img.convert(\"RGB\").resize((224, 224), Image.BILINEAR))</code>, so every photo has the same size before measuring.",
     "Forgetting <code>convert(\"RGB\")</code>: a PNG with a transparency channel has 4 channels and breaks the 3-channel code.", "Pillow")

section("OpenCV (cv2)")
card("OpenCV: cvtColor and calcHist", "OpenCV is a large library for image processing. <code>cv2.cvtColor</code> changes colour space (RGB to HSV, Lab, grey). <code>cv2.calcHist</code> counts pixels per intensity bin (a histogram).",
     "A set of image filters and measuring tools.", ex("""
     import cv2, numpy as np
     rgb = np.array(__import__("PIL.Image", fromlist=["x"]).open("demo_images/healthy_1.jpg").convert("RGB"))
     hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
     hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel()
     print("hue histogram has", len(hist), "bins; they sum to", int(hist.sum()), "pixels")
     """), "<code>src/features.py</code>: HSV, Lab and grey conversions, and the 16 + 8 + 8 histogram bins.",
     "OpenCV's <b>hue runs 0 to 180, not 0 to 360</b> (so it fits in one byte). The histogram range <code>[0, 180]</code> in the code is correct for that reason. Also, <code>cv2.imread</code> returns BGR, not RGB.", "OpenCV")
card("OpenCV: Sobel, Laplacian, Canny", "Edge detectors. <b>Sobel</b> measures how fast brightness changes (slope). <b>Laplacian</b> measures sharp changes; its variance is a sharpness score. <b>Canny</b> draws thin lines along strong edges.",
     "Three ways to ask: 'where does the picture change suddenly?'", ex("""
     import cv2, numpy as np
     gray = np.zeros((20, 20), np.uint8); gray[:, 10:] = 200      # left dark, right bright
     sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
     print("max slope at the border:", float(abs(sobel_x).max()))
     print("canny edge pixels:", int((cv2.Canny(gray, 80, 180) > 0).sum()))
     """), "The 4 edge features: Laplacian variance, Sobel mean and spread, Canny edge density.", tag="OpenCV")
card("OpenCV: ORB, BFMatcher, estimateAffinePartial2D", "ORB finds keypoints; <code>BFMatcher</code> matches their descriptors; <code>estimateAffinePartial2D</code> with RANSAC finds the best rotate + zoom + shift between two point sets.",
     "The three tools of the duplicate finder, used together.", "", "<code>src/dedup.py</code> (see chapter 4 for each one explained and a working example).", tag="OpenCV")

section("SciPy")
card("scipy.stats.skew", "SciPy is a library of scientific functions. <code>skew</code> measures whether a distribution leans to one side: 0 is symmetric, positive has a long tail to the right.",
     "Is the data balanced around the average, or stretched out to one side?", ex("""
     from scipy.stats import skew
     print(round(float(skew([1, 2, 2, 3, 3, 3, 10])), 2), round(float(skew([1, 2, 3, 4, 5])), 2))
     """), "<code>float(skew(v))</code> for the L, a and b colour channels in <code>extract_features</code>.", tag="SciPy")

section("scikit-learn")
card("StandardScaler", "Rescales every feature so its average is 0 and its spread (std) is 1: <code>(x - mean) / std</code>. It <b>learns mean and std on training data only</b> and then applies them to any data.",
     "Convert every feature to the same ruler.", ex("""
     from sklearn.preprocessing import StandardScaler
     X = [[1, 100], [2, 200], [3, 300]]
     print(StandardScaler().fit_transform(X).round(2).tolist())
     """), "The first step of the kNN pipeline. Chapter 6 shows why kNN needs it.", "Fitting the scaler on all the data, including the test set. That is a small leak.", "scikit-learn")
card("Pipeline", "Chains steps so that data flows through them in order and the whole chain behaves like one model with <code>fit</code> and <code>predict</code>.",
     "A conveyor belt: scale, then classify.", ex("""
     from sklearn.pipeline import Pipeline
     from sklearn.preprocessing import StandardScaler
     from sklearn.neighbors import KNeighborsClassifier
     pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=1))])
     pipe.fit([[0, 0], [10, 1000]], ["a", "b"])
     print(pipe.predict([[1, 100]]), list(pipe.named_steps))
     """), "<code>make_knn</code> in <code>src/train_pipeline.py</code>. Inside a cross-validation, the pipeline refits the scaler for every fold, so there is no leak.", tag="scikit-learn")
card("KNeighborsClassifier", "The kNN model. Settings: <code>n_neighbors</code> (k), <code>weights</code> (<code>uniform</code> or <code>distance</code>), <code>metric</code> (<code>euclidean</code>, <code>manhattan</code>, <code>cosine</code>).",
     "Ask the k closest known examples.", ex("""
     from sklearn.neighbors import KNeighborsClassifier
     knn = KNeighborsClassifier(n_neighbors=3).fit([[0], [1], [2], [10]], ["a", "a", "b", "b"])
     print(knn.predict([[1.4]]), knn.predict_proba([[1.4]]).round(2))
     """), "Chapter 7 explains kNN in full.", tag="scikit-learn")
card("GridSearchCV", "Tries every combination of the settings you list, scores each with cross-validation, and keeps the best.",
     "A tasting competition between all the recipes.", ex("""
     from sklearn.model_selection import GridSearchCV
     from sklearn.neighbors import KNeighborsClassifier
     X = [[i] for i in range(12)]; y = [0] * 6 + [1] * 6
     g = GridSearchCV(KNeighborsClassifier(), {"n_neighbors": [1, 3, 5], "weights": ["uniform", "distance"]}, cv=3).fit(X, y)
     print(len(g.cv_results_["params"]), "combinations tried; best:", g.best_params_)
     """), "kNN search: 50 values of k x 2 weightings x 3 metrics = " + str(50 * 2 * 3) + " combinations, each with grouped 5-fold cross-validation, in <code>run_training_pipeline</code>.", tag="scikit-learn")
card("cross_val_score", "Runs cross-validation and returns one score per fold.",
     "Test the model 5 times on 5 different slices.", ex("""
     from sklearn.model_selection import cross_val_score
     from sklearn.neighbors import KNeighborsClassifier
     X = [[i] for i in range(20)]; y = [0] * 10 + [1] * 10
     print(cross_val_score(KNeighborsClassifier(3), X, y, cv=4).round(2))
     """), "XGBoost cross-validation and each of the 50 kNN steps use it with <code>groups=g_tr</code> and the grouped splitter.", tag="scikit-learn")
card("PCA", "Principal component analysis. Finds new axes along which the data varies most, so you can keep just the first 2 or 3 and draw the data on a flat picture.",
     "Squash 96 dimensions into 2 so people can see them, losing some detail.", ex("""
     import numpy as np
     from sklearn.decomposition import PCA
     rng = np.random.default_rng(0)
     X = rng.normal(size=(50, 5)); X[:, 1] = X[:, 0] * 2
     print(PCA(2).fit(X).explained_variance_ratio_.round(2))
     """), "The feature-space plot in the app and in this guide. PCA is only for drawing; the models use all 96 features.", tag="scikit-learn")
card("label_binarize", "Turns class numbers into a 0/1 table with one column per class (one-hot).",
     "Class 2 of 3 becomes [0, 0, 1].", ex("""
     from sklearn.preprocessing import label_binarize
     print(label_binarize([0, 2, 1], classes=[0, 1, 2]).tolist())
     """), "<code>evaluate_predictions</code> uses it so <code>roc_auc_score</code> can compare each class against the rest.", tag="scikit-learn")
card("Metrics: accuracy, precision, recall, f1, log_loss, roc_auc, confusion_matrix, classification_report", "Functions in <code>sklearn.metrics</code> that score a model's answers. Chapter 9 explains each one with pictures.",
     "The marking scheme.", ex("""
     from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, log_loss
     y_true = [0, 0, 1, 1, 2, 2]
     y_pred = [0, 1, 1, 1, 2, 0]
     print("accuracy:", round(accuracy_score(y_true, y_pred), 3), " macro F1:", round(f1_score(y_true, y_pred, average="macro"), 3))
     print(confusion_matrix(y_true, y_pred).tolist())
     print("log loss:", round(log_loss([0, 1], [[0.9, 0.1], [0.3, 0.7]]), 3))
     """), "<code>evaluate_predictions</code> in <code>src/train_pipeline.py</code> computes all of them and stores them in <code>metrics.json</code>.", tag="scikit-learn")

section("XGBoost")
card("XGBClassifier and the parameters we use", "The XGBoost model for classification. Our settings (see <code>make_xgb</code>): <code>tree_method=\"hist\"</code> (fast, bins the feature values), <code>objective=\"multi:softprob\"</code> (8 probabilities per photo), "
     "<code>eval_metric=\"mlogloss\"</code> (the loss we watch), <code>max_depth</code>, <code>learning_rate</code>, <code>subsample</code>, <code>colsample_bytree</code>, <code>reg_lambda</code> (L2), <code>reg_alpha</code> (L1), <code>n_estimators</code> (rounds), <code>early_stopping_rounds</code>.",
     "A team of small decision trees that fix each other's mistakes. Chapter 8 explains every one of those settings.", ex("""
     from xgboost import XGBClassifier
     X = [[0], [1], [2], [3], [10], [11], [12], [13]]; y = [0, 0, 0, 0, 1, 1, 1, 1]
     m = XGBClassifier(n_estimators=20, max_depth=2, learning_rate=0.3).fit(X, y)
     print(m.predict([[2.5], [11.5]]), m.predict_proba([[2.5]]).round(2))
     """), "<code>make_xgb</code> and the final fit in <code>src/train_pipeline.py</code>.", tag="XGBoost")

section("Saving and drawing, and getting the data")
card("joblib", "Saves Python objects (like a trained model) to a file and loads them back.", "'Save game' for a trained model.", ex("""
     import joblib
     from sklearn.neighbors import KNeighborsClassifier
     m = KNeighborsClassifier(1).fit([[0], [1]], [0, 1])
     joblib.dump(m, "/tmp/guide_demo_model.joblib")
     print(joblib.load("/tmp/guide_demo_model.joblib").predict([[0.9]]))
     """), "<code>artifacts/knn_model.joblib</code> and <code>artifacts/xgb_model.joblib</code> are written by training and loaded by <code>PlantDiseaseInferenceEngine</code>.",
     "Loading a model saved with a different library version. That is why <code>requirements.txt</code> pins xgboost and scikit-learn.", "joblib")
card("matplotlib and seaborn", "<b>matplotlib</b> draws plots (lines, bars, images). <b>seaborn</b> sits on top of it and makes nicer statistical charts; we use its <code>heatmap</code> for confusion matrices.",
     "The pen and the stencil set.", ex("""
     import matplotlib
     matplotlib.use("Agg")                   # draw to files, no window
     import matplotlib.pyplot as plt
     fig, ax = plt.subplots(); ax.plot([1, 2, 3], [1, 4, 9])
     print(type(fig).__name__, len(ax.lines), "line drawn")
     """), "<code>generate_plots</code> in <code>src/train_pipeline.py</code> draws the plots (<code>sns.heatmap</code> for the confusion matrices); <code>scripts/make_figures.py</code> redraws them for the report. This guide's figures also use matplotlib.", tag="plots")
card("kagglehub", "A small library that downloads Kaggle datasets by name.", "A download button written as code.", "",
     "<code>kagglehub.dataset_download(\"aryashah2k/mango-leaf-disease-dataset\")</code> in <code>download_dataset</code>, only when <code>data/raw</code> is not already there.", tag="data")

section("The web app")
card("FastAPI and uvicorn", "<b>FastAPI</b> is a Python framework for web servers: you write functions and mark which web address (endpoint) and method (GET, POST) triggers each one. <b>uvicorn</b> is the program that actually runs the server and listens on a port.",
     "FastAPI is the menu; uvicorn is the waiter who takes orders from the browser.", ex("""
     from fastapi import FastAPI
     from fastapi.testclient import TestClient
     app = FastAPI()
     @app.get("/hello")
     def hello():
         return {"msg": "hi"}
     print(TestClient(app).get("/hello").json())
     """), "<code>app/main.py</code>. Start it with <code>./run_dashboard.sh</code>, which runs <code>uvicorn app.main:app</code> on http://127.0.0.1:8000.", tag="web")
card("UploadFile and endpoints", "<code>UploadFile</code> is how FastAPI receives a file sent by the browser. An <b>endpoint</b> is one web address that does one job, for example <code>POST /api/predict</code> takes a photo and returns the diagnosis.",
     "The dropbox where the browser leaves the leaf photo.", "", "<code>def predict_uploaded_image(file: UploadFile = File(...))</code>; <code>_read_image</code> checks the size (10 MB limit) and that the file really is an image.", tag="web")
card("HTML, CSS, JavaScript and Plotly", "The three languages of web pages: <b>HTML</b> is the structure, <b>CSS</b> the look, <b>JavaScript</b> the behaviour (clicks, requests to the server). <b>Plotly</b> is a JavaScript library that draws interactive charts.",
     "HTML is the skeleton, CSS the clothes, JavaScript the muscles.", "", "<code>app/static/index.html</code>, <code>styles.css</code>, <code>app.js</code>, <code>flow.js</code>, <code>lab.js</code>; Plotly (<code>vendor/plotly-2.35.2.min.js</code>) draws the confusion matrix, curves and the 3D feature space.", tag="web")

section("Notebook, report and slides")
card("Jupyter, nbformat, nbconvert", "A <b>Jupyter notebook</b> mixes text, code and results in cells. <b>nbformat</b> is the Python library that builds notebook files from code; <b>nbconvert</b> converts or runs notebooks.",
     "A lab notebook that can run itself.", "", "<code>scripts/build_notebook.py</code> uses <code>nbformat</code> to build <code>Plant_Disease_ML_Pipeline.ipynb</code>, which writes the exact <code>src/</code> files and runs the training. "
     "<code>nbconvert</code> and <code>jupyter</code> are listed in <code>requirements.txt</code> but not called by our own scripts.", tag="notebook")
card("python-pptx and the docx builder", "<b>python-pptx</b> creates PowerPoint files from Python. The Word report is built in two steps: <code>scripts/generate_report.py</code> writes the content as a list of blocks, and <code>scripts/render_docx.js</code> (Node.js with the <code>docx</code> package) writes the .docx file.",
     "Robots that type the report and draw the slides, so numbers are copied from the results file instead of by hand.", "",
     "<code>scripts/generate_slides.py</code> and <code>scripts/generate_report.py</code>; both read <code>artifacts/metrics.json</code> through <code>scripts/content.py</code>.", tag="report")

section("Developer tools")
card("unittest", "Python's built-in testing framework. A test is a function that checks something and fails loudly if it is wrong.", "Automatic checks that the project still keeps its promises.", ex("""
     import unittest
     class T(unittest.TestCase):
         def test_sum(self):
             self.assertEqual(1 + 1, 2)
     r = unittest.TextTestRunner(stream=open("/dev/null", "w")).run(unittest.defaultTestLoader.loadTestsFromTestCase(T))
     print("tests run:", r.testsRun, " failures:", len(r.failures))
     """), "<code>tests/test_project.py</code> (chapter 10 lists what it guarantees). Run with <code>.venv/bin/python -m unittest discover -s tests -v</code>.", tag="dev")
card("git", "Version control: it records every saved version of the project with a message, so you can go back, compare, and share. GitHub is a website that hosts a git repository.",
     "'Track changes' for a whole folder.", "", "The project is a git repository; <code>links.json</code> holds the GitHub address of the code and notebook. Useful commands: <code>git status</code>, <code>git add</code>, <code>git commit -m \"message\"</code>, <code>git log</code>.",
     "Committing big data or secret keys. <code>.gitignore</code> keeps <code>data/</code>, <code>.venv/</code> and caches out.", "dev")
card("venv, pip and requirements.txt", "<b>venv</b> makes a private Python environment for this project. <b>pip</b> installs libraries into it. <b>requirements.txt</b> lists the libraries so anyone can recreate the same environment.",
     "A separate toolbox for each project, with a shopping list.", "", "<code>python3 -m venv .venv</code> then <code>.venv/bin/pip install -r requirements.txt</code>. xgboost and scikit-learn are <b>pinned</b> to exact versions because the saved models only load with the version that wrote them.", tag="dev")


# ---------------------------------------------------------------- 6. Features
chapter("Features, step by step",
        "A model cannot read a photo. It reads numbers. This chapter explains how one photo becomes exactly [[n_feat]] numbers, and why each group of numbers is there.")
section("What is a feature?")
card("Feature", "One measurable property of an example, written as a number. A <b>feature vector</b> is the list of all the features of one example (here, 96 numbers for one photo).",
     "The questions you ask about a leaf. 'How much of it is dark?' is a question; '3.2%' is the answer, the feature.",
     ex("""
     leaf = {"dark_ratio": 0.032, "white_ratio": 0.001, "green_ratio": 0.88}
     vector = list(leaf.values())
     print(vector)
     """), "<code>extract_features</code> in <code>src/features.py</code> turns one photo into a vector of [[n_feat]] numbers. The table of all photos has shape (4000, [[n_feat]]).", tag="Concept")
callout("key", "Hand-made features, on purpose", "Instead of letting a neural network learn what to look at, we decided ourselves what to measure: colour, spots, edges and texture. "
        "kNN and XGBoost then work on that table. We did it this way for three reasons: (1) the course has not taught neural networks and the assignment asks for kNN and XGBoost; "
        "(2) it runs on a plain laptop CPU in minutes; (3) every number has a meaning you can explain (&lsquo;this leaf has 12% dark pixels&rsquo;).")
section("The eight groups at a glance")
rows = [
    ["color_hsv", FEAT["groups"]["color_hsv"], "Histograms of hue, saturation and brightness", "Which colours, how strong, how bright. Yellowing, browning and dark patches move the histogram."],
    ["color_lab", FEAT["groups"]["color_lab"], "Mean, spread and skew of L, a, b", "A second colour view where distances match what the eye sees."],
    ["color_rgb", FEAT["groups"]["color_rgb"], "Mean and spread of red, green, blue", "Overall colour balance of the leaf."],
    ["vegetation", FEAT["groups"]["vegetation"], "Excess green and NGRDI", "How green and healthy the tissue is."],
    ["spots", FEAT["groups"]["spots"], "Share of dark, white, brown, yellow, green pixels", "Direct disease signs: sooty (dark), mildew (white), lesions (brown), canker halo (yellow)."],
    ["edges", FEAT["groups"]["edges"], "Sobel, Laplacian, Canny", "Rough or torn outline, holes, many small lesions."],
    ["texture_lbp", FEAT["groups"]["texture_lbp"], "Local binary pattern histogram", "Fine surface texture: smooth, powdery, speckled."],
    ["layout_grid", FEAT["groups"]["layout_grid"], "L, a, b means in a 3 x 3 grid", "WHERE on the leaf the colours sit (centre vs edge)."],
]
table(["Group", "Count", "What is measured", "What it says about disease"], [[f"<code>{a}</code>", str(b), c, d] for a, b, c, d in rows], "", ["15%", "8%", "34%", "43%"])
fig("feature_strip.png", "The real [[n_feat]] numbers of one leaf per class (rows), after standardising. The coloured bar on top shows the groups; purple and green cells are unusually low or high values.")
section("Colour spaces: RGB, HSV and Lab")
p("The same colour can be written in different ways. Each way makes some questions easy.")
table(["Space", "Three numbers", "Good for"], [
    ["RGB", "red, green, blue (0 to 255)", "how cameras and screens store colour"],
    ["HSV", "hue (which colour), saturation (how vivid), value (how bright)", "separating colour from brightness: a leaf in shade has the same hue but lower value"],
    ["Lab", "L lightness, a (green to red), b (blue to yellow)", "distances that match human perception; 'a' is a direct green-versus-red axis, useful for browning"],
], "howto", ["12%", "44%", "44%"])
fig("colorspaces.png", "One real leaf in HSV and Lab. In OpenCV, hue goes 0..180 (not 0..360) and 8-bit Lab values are shifted so that 128 means 'neutral'.")
section("Histograms, mean, std and skew")
card("Histogram", "A count of how many pixels fall in each range of values. We divide by the total, so each bin becomes a share (they add up to 1) and photo size does not matter.",
     "Sorting all the pixels into buckets by colour and counting each bucket.", ex("""
     import numpy as np
     pixels = np.array([10, 20, 30, 200, 210, 220, 230, 240])
     counts, _ = np.histogram(pixels, bins=2, range=(0, 256))
     print(counts, (counts / counts.sum()).round(3))
     """), "Hue: 16 bins, saturation: 8 bins, value: 8 bins = 32 features (<code>hsv_hue_bin_00</code> ... <code>hsv_val_bin_07</code>).", tag="Feature")
fig("hue_hist.png", "Left: one real leaf's hue histogram. Right: the average hue histogram of whole classes (real data). The shapes differ between classes; that is what the models use.")
card("Mean, std and skew", "<b>Mean</b>: the average. <b>Std</b> (standard deviation): how spread out the values are. <b>Skew</b>: whether the values have a longer tail to one side. Together they describe the shape of a distribution with three numbers.",
     "Where is the middle, how wide is it, and does it lean?", ex("""
     import numpy as np
     from scipy.stats import skew
     v = np.array([100, 102, 98, 101, 99, 180.0])      # one bright spot among normal pixels
     print(round(v.mean(), 1), round(v.std(), 1), round(float(skew(v)), 2))
     """), "Lab channels: mean, std, skew each (9 features). RGB channels: mean and std each (6 features). RGB values are divided by 255 first.", tag="Feature")
fig("stats_toy.png", "Illustration: what mean, std and skew describe.")
section("Vegetation indices")
p("Plant scientists measure how green a plant is with simple formulas on the colour channels. We use two. Here R, G, B are each divided by 255.")
code_html = code(block("src/features.py", "# vegetation indices", 5), label="from src/features.py")
out(code_html)
ul("<b>Excess green</b>: <code>ExG = 2G - R - B</code>. High when green clearly beats red and blue. We keep its mean and its spread.",
   "<b>NGRDI</b> (normalised green-red difference): <code>(G - R) / (G + R)</code>. Close to +1 for green tissue, falls towards 0 or below when the leaf turns yellow or brown. We keep its mean.")
fig("vegetation.png", "Real leaves: a healthy leaf (top) is greener on both indices than a sooty-mould leaf (bottom). The means are printed above each map.")
section("Spot ratios")
p("The most direct disease clues: what <i>share of the pixels</i> is dark, white, brown, yellow or green? Each is a simple rule on HSV values (hue in OpenCV's 0..180 scale).")
table(["Feature", "Rule on a pixel", "Looks like"], [
    ["spot_dark_ratio", "brightness V &lt; 55", "sooty mould, burnt lesions, deep shadow"],
    ["spot_white_ratio", "saturation S &lt; 45 and V &gt; 180", "powdery mildew (also bright background)"],
    ["spot_brown_ratio", "hue 5 to 20, S &gt; 70, V &gt; 40", "anthracnose spots, die-back tissue"],
    ["spot_yellow_ratio", "hue 20 to 35, S &gt; 70, V &gt; 80", "bacterial canker halo, yellowing"],
    ["spot_green_ratio", "hue 35 to 90, S &gt; 40", "healthy green tissue"],
], "howto", ["25%", "40%", "35%"])
fig("spots.png", "Top: real leaves. Bottom: the pixels each rule counts (pink). The percentages are computed with the same rules as <code>extract_features</code> (the code checks they agree).")
callout("warn", "These are simple rules, not magic", "The thresholds (55, 45, 180, ...) were chosen by hand. A white wall behind the leaf also counts as 'white'. That is one reason the models can be fooled by backgrounds, and a reason to be modest about field use.")
section("Edges")
fig("edges.png", "Real leaf. Edge filters respond where brightness changes quickly: the outline, holes and spots.")
ul("<b>Sobel</b>: how steep the brightness change is at each pixel (we keep the mean and spread of the slope).",
   "<b>Laplacian variance</b>: how much the 'second change' varies; large for sharp, detailed images, small for smooth blurry ones.",
   "<b>Canny edge density</b>: the share of pixels that are on a thin detected edge line.")
section("Local binary patterns (LBP): texture")
p("Texture is about <i>patterns of small bumps</i>. LBP looks at each pixel and its 8 neighbours. A neighbour gets a 1 if it is at least as bright as the centre, and a 0 if not. "
  "Reading the eight 0/1 values as a binary number gives a code from 0 to 255.")
fig("lbp.png", "Worked example with real code. The centre pixel is 6. Neighbours 6, 7, 9, 8, 7 are at least 6, so they become 1. The code is [[lbp_code]], a 'uniform' pattern of class [[lbp_class]].")
p("There are 256 possible codes, too many to be useful. So we group them: a code with at most two 0/1 changes around the ring is a <b>uniform</b> pattern (a clean edge, spot or flat area) and goes to the class equal to its number of 1s (0 to 8). "
  "All other messy codes go to class 9. That gives <b>10 classes</b>. The feature is the share of pixels in each class. These codes do not change if the photo is rotated.")
out(code(func_src("src/features.py", "_lbp_lookup"), label="from src/features.py: the 256 to 10 lookup"))
section("The 3 x 3 colour grid: where the colours sit")
fig("grid27.png", "The photo is cut into 9 tiles. For each tile we average L, a and b: 9 x 3 = 27 numbers. They tell the model where the colours are (centre or edge).")
section("All together")
p("<code>extract_features</code> computes all eight groups and glues them with <code>np.concatenate</code> into one vector of [[n_feat]] numbers. It also returns a few readable measurements (the 'botanical telemetry') that the app shows to the user. "
  "The order of the columns is fixed and named by <code>get_feature_names()</code>, which is how the app and this guide can say <i>which</i> feature XGBoost used most.")
out(code(block("src/features.py", "vec = np.concatenate", 5), label="from src/features.py"))
section("Standardisation (z-score) and why kNN needs it")
p("The 96 numbers live on very different scales. A colour share is between 0 and 1; a Lab 'a' average is around 128. If you measure distances on raw numbers, the big-scale features shout and the small-scale ones whisper.")
card("Standardisation (z-score)", "For each feature, subtract its average and divide by its standard deviation: <code>z = (x - mean) / std</code>. After this every feature has average 0 and spread 1, so a value of +2 means 'two spreads above normal' for any feature.",
     "Put every measurement on the same ruler before comparing them.", ex("""
     import numpy as np
     # features: [lab_a_mean (about 128 +/- 5), dark_ratio (about 0.03 +/- 0.05)]
     mean, std = np.array([128.0, 0.03]), np.array([5.0, 0.05])
     q, P, R = np.array([130, 0.02]), np.array([128, 0.15]), np.array([134, 0.02])
     dist = lambda a, b: round(float(np.linalg.norm(a - b)), 2)
     print("raw    : q-P", dist(q, P), " q-R", dist(q, R))
     z = lambda v: (v - mean) / std
     print("z-score: q-P", dist(z(q), z(P)), " q-R", dist(z(q), z(R)))
     """), "<code>StandardScaler</code> is the first step of the kNN pipeline. Photo P has a very different dark share (0.15 against 0.02), the strongest disease clue. Raw distances call P the nearer neighbour because the dark share is tiny in raw units. After standardising, R is the nearer, which is the right way round.",
     "Fitting the scaler on the test data. We fit it on training photos only (inside the pipeline).", "Concept")
fig("zscore.png", "Real spreads of the 96 features. The biggest is about [[sd_ratio]] times the smallest (<code>[[sd_max_name]]</code> against <code>[[sd_min_name]]</code>). After standardising they are all 1.")
callout("tip", "XGBoost does not need it", "Trees ask questions like 'is the dark share above 0.15?'. That question gives the same answer whatever the scale. So only kNN (which adds up distances) needs standardised features. We still give XGBoost the raw numbers.")
section("Why hand-made features and not a CNN?")
table(["Question", "Hand-made features (ours)", "CNN (earlier version)"], [
    ["Taught in the course?", "yes: colour, histograms, distances", "no"],
    ["Fits the assignment (kNN + XGBoost)?", "yes: they need a table of numbers", "extra component that did most of the work"],
    ["Runs on a CPU laptop?", f"yes: all features in about {TIM.get('feature_extraction', 0):.0f} s" if "feature_extraction" in TIM else "yes: feature extraction takes seconds", "needs a pretrained network and more setup"],
    ["Can you explain a number?", "yes: 'share of dark pixels'", "no: 576 abstract averages"],
    ["Accuracy ceiling", "limited by what we thought to measure", "usually higher on photos"],
], "", ["30%", "35%", "35%"])


# ---------------------------------------------------------------- 7. kNN
chapter("kNN in depth", "The simplest model in machine learning, and one of our two assigned models.")
section("The idea: ask the neighbours")
p("To classify a new leaf, kNN (<b>k-nearest neighbours</b>) finds the <b>k</b> training leaves whose numbers are most similar to the new leaf, and lets them <b>vote</b>. The class with the most votes wins. "
  "That is all. There is no formula to learn.")
callout("tip", "Analogy", "You move to a new street and want to know if it is quiet. You ask the k houses nearest to yours. If most say 'quiet', you believe 'quiet'. "
        "If you ask only the single nearest house (k = 1), you trust one neighbour, who may be unusual.")
fig("knn_toy.png", "Illustration (made-up points). The red star is a new leaf. With k = 1 one odd neighbour decides; with k = 5 the nearby cluster wins; with k = 21 the big far-away class swamps it. Verdicts: [[knn_toy]].")
card("kNN (k-nearest neighbours)", "A classifier that stores all training examples and, for a new example, finds the k closest ones (by a distance measure) and takes a majority vote of their classes (or averages their values for regression).",
     "'Tell me who your neighbours are and I will tell you who you are.'", ex("""
     from sklearn.neighbors import KNeighborsClassifier
     X = [[1, 1], [1, 2], [2, 1], [8, 8], [8, 9], [9, 8]]
     y = ["healthy"] * 3 + ["sick"] * 3
     knn = KNeighborsClassifier(n_neighbors=3).fit(X, y)
     print(knn.predict([[2, 2], [7, 8]]), knn.predict_proba([[2, 2]]).tolist())
     """), "<code>KNeighborsClassifier</code> inside <code>make_knn</code> in <code>src/train_pipeline.py</code>, on the standardised 96 features.",
     "Forgetting to standardise the features first (chapter 6).", "Model")
section("Distance: what 'nearest' means")
fig("distances.png", "Left: Euclidean and Manhattan distance between two points. Right: cosine looks only at direction (a and b point the same way, so cosine = [[cos_ab]]; a and c: [[cos_ac]]).")
card("Euclidean, Manhattan and cosine distance", "<b>Euclidean</b>: straight-line distance, <code>sqrt(sum of squared differences)</code>. <b>Manhattan</b>: add up the absolute differences along each axis, like walking along city blocks. "
     "<b>Cosine</b>: compares the angle between two vectors; cosine distance = 1 - cosine similarity.",
     "Crow's flight, taxi route, and 'are we facing the same direction?'", ex("""
     import numpy as np
     p, q = np.array([1, 2]), np.array([4, 6])
     print("Euclidean:", np.sqrt(((p - q) ** 2).sum()))
     print("Manhattan:", np.abs(p - q).sum())
     a, b = np.array([3, 1]), np.array([6, 2])
     print("cosine similarity of a and b:", round(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), 2))
     """), "<code>make_knn</code> accepts <code>metric=\"euclidean\"</code>, <code>\"manhattan\"</code> or <code>\"cosine\"</code>; the grid search tried all three and chose <b>[[k_metric]]</b>. "
     "(Cosine also appears in the duplicate finder, chapter 4.)",
     "Believing the 'best' metric is known in advance. We let cross-validation choose.", "Concept")
section("Voting: uniform or distance-weighted")
card("Weighted vs uniform voting", "<b>Uniform</b>: every neighbour has one vote. <b>Distance-weighted</b>: closer neighbours get a bigger vote, usually <code>1 / distance</code>.",
     "Should the next-door neighbour count more than someone ten doors away?", ex("""
     dist  = [1.0, 2.0, 4.0]
     label = ["A", "B", "B"]
     uniform = {c: label.count(c) for c in "AB"}
     weighted = {c: sum(1 / d for d, l in zip(dist, label) if l == c) for c in "AB"}
     print("uniform votes:", uniform)
     print("weighted votes:", weighted)
     """), "Our grid search chose <b>[[k_weights]]</b>. " + ("With k = 1 the two options are identical, because there is only one neighbour (so 'uniform' is then just a tie-break). " if BEST_K == 1 else "") +
     "The app's <code>explain()</code> uses the same rule to show the votes.", tag="Concept")
section("Choosing k: bias and variance")
fig("bias_variance.png", "Illustration on made-up data. Small k draws a jagged boundary that memorises noise (perfect on training data, worse on new data); larger k draws a smoother boundary.")
table(["k is...", "Boundary", "Risk", "Name"], [
    ["small (1, 3)", "jagged, follows every point", "learns noise, changes a lot with the data", "high variance (overfitting)"],
    ["large (30, 50)", "smooth", "ignores small local groups, big classes swamp small ones", "high bias (underfitting)"],
], "", ["18%", "25%", "35%", "22%"])
p("<b>Bias</b> is error from a model that is too simple. <b>Variance</b> is error from a model that is too sensitive to the exact training data. k is the dial between them. "
  "We do not guess: we try k = 1 to 50 and measure with cross-validation.")
section("Lazy learner, strengths and weaknesses")
card("Lazy learner", "A model that does no real work during training: <code>fit</code> just stores the data. All the work happens at prediction time, when it compares the new example with every stored one.",
     "A student who does not study, but looks up the answer book for every question.", ex("""
     import numpy as np
     from sklearn.neighbors import KNeighborsClassifier
     X = np.random.default_rng(0).random((4000, 96)); y = np.arange(4000) % 8
     knn = KNeighborsClassifier(3).fit(X, y)
     print("stored examples:", knn.n_samples_fit_, " learned weights: none")
     """), "<code>knn_model.joblib</code> contains all training photos' scaled features, which is why it is bigger than you may expect.", tag="Concept")
table(["Strengths", "Weaknesses"], [
    ["Very simple; easy to explain with real examples (&lsquo;it looks like these 3 leaves&rsquo;)", "Needs all training data at prediction time (memory and time)"],
    ["No training time, no assumptions about the shape of the classes", "Sensitive to feature scale and to useless features"],
    ["Can show its neighbours, so the answer is explainable", "Slow with huge datasets; poor in very high dimensions"],
    ["Works well when classes form tight clusters", "Duplicates in the data make it look better than it is (chapter 4)"],
], "", ["50%", "50%"])
card("Curse of dimensionality", "In many dimensions, all points are far from each other and distances become almost equal. 'Nearest' then stops meaning much.",
     "In a big empty room it is hard to say who is 'close'.", "", "Why we avoided adding 144 more same-weight features (the HOG experiment, chapter 10): more dimensions made kNN worse.", tag="Concept")
fig("curse.png", "Real simulation with random points: the ratio of the nearest to the farthest distance creeps toward 1 as features are added.", "62%")
section("Our kNN")
fig("knn_flow.png", "What our kNN does for one photo.")
out(code(func_src("src/train_pipeline.py", "make_knn"), label="src/train_pipeline.py: the kNN model is a Pipeline"))
p("The scaler and the classifier are chained in a scikit-learn <b>Pipeline</b>, so the scaler is always fitted on training data only. Then we let <b>GridSearchCV</b> try every combination of three settings:")
out(code(block("src/train_pipeline.py", "knn_grid = GridSearchCV(", 12), label="src/train_pipeline.py: the search"))
ul("k from 1 to 50 (50 values), weights <code>uniform</code> or <code>distance</code> (2), metric <code>euclidean</code>, <code>manhattan</code> or <code>cosine</code> (3): <b>300 combinations</b>.",
   "Each is scored with 5-fold <b>StratifiedGroupKFold</b> cross-validation on the <b>training</b> photos, so duplicate photos never sit on both sides of a fold, and the validation and test sets are not used for this choice.")
table(["Result", "Value"], [
    ["Chosen settings", "k = [[best_k]], weights = [[k_weights]], metric = [[k_metric]]"],
    ["Cross-validation accuracy (training photos)", "[[knn_cv]]"],
    ["Validation macro F1", "[[knn_val_f1]]"],
    ["Test accuracy / macro F1", "[[knn_acc]] / [[knn_f1]]  ([[knn_err]] mistakes in [[test_n]] photos)"],
    ["Time to classify one leaf (model only)", "[[knn_lat]] ms"],
], "howto", ["52%", "48%"])
section("The k = 1 question and the accuracy-versus-k curve")
p("[[k_text]]")
fig("knn_curve.png", "Real result. Left: accuracy at each of the [[steps]] steps (k = 1 ... [[last_k]]); the orange band is the spread between folds. Right: time per step.")
p("At k = 1, cross-validation accuracy was [[knn_cv_k1]] and validation accuracy [[knn_val_k1]]. At k = [[last_k]] they were [[knn_cv_last]] and [[knn_val_last]].")
if BEST_K == 1:
    p("Accuracy mostly falls as k grows. A plausible reason is that photos of one class look very alike (similar background, lighting and leaf), so the single nearest photo is nearly always from the correct class, and averaging in more distant photos only brings in other classes. <b>We did not test this explanation</b>, so say 'plausible', not 'proved'.")
    callout("warn", "What k = 1 does to the other scores", "With one neighbour, kNN's probabilities are only 0 or 1. So its <b>log loss</b> and <b>ROC-AUC</b> are <b>not comparable</b> with XGBoost's, which are computed from smooth probabilities. "
            "Accuracy, precision, recall and F1 are comparable.")
    if abs(KNN_LL_CHECK - KNN["log_loss"]) < 0.005:
        p("You can even reproduce kNN's log loss by hand. scikit-learn clips probabilities at 1e-7, so each wrong answer costs <code>-ln(1e-7) = 16.118</code> and each right answer costs about 0:")
        out(ex(f"""
        import numpy as np
        mistakes, n = {ERR_K}, {TEST_N}
        print("log loss =", round(mistakes * -np.log(1e-7) / n, 4))
        """))
        p(f"That matches the stored value {KNN['log_loss']:.4f}. It shows that kNN's log loss here is just 'number of mistakes x 16.118 / photos', not a measure of calibrated confidence.")
section("kNN has no epochs: how we met the '50 epochs' requirement")
callout("key", "The facts", "An <b>epoch</b> is one full pass over the training data by a model that learns step by step (like a neural network). kNN does not learn step by step: <code>fit</code> only stores the photos. "
        "So kNN has <b>no epochs</b> to count. The honest question is: what repeated process does kNN have? Answer: <b>trying different values of k</b>.")
p("We therefore ran kNN for <b>[[steps]] steps, k = 1 ... [[last_k]]</b>. Each step builds the model with that k (using the chosen weights and metric), scores it with grouped 5-fold cross-validation and on the validation set, and records accuracy, F1 and the time taken. "
  "This is the curve above. The test <code>test_knn_ran_at_least_50_steps</code> checks that it really has at least 50 steps.")
out(code(block("src/train_pipeline.py", "for k in range(1, KNN_STEPS + 1):", 12), label="src/train_pipeline.py: the 50 steps"))
callout("tip", "What to say to the teacher", "&ldquo;kNN has no training epochs, because it only stores the data. To satisfy the 50-epoch requirement honestly, we treated each value of k from 1 to 50 as one step and "
        "evaluated each step with cross-validation and on the validation set. The curve shows accuracy at every step. We say clearly in the report that these are steps, not neural-network epochs.&rdquo;")
callout("danger", "Do not say", "&ldquo;kNN trained for 50 epochs.&rdquo; That would be false, and an examiner who knows kNN will notice.")

# ---------------------------------------------------------------- 8. XGBoost
chapter("XGBoost in depth", "The second assigned model. It sounds harder than kNN, but it is built from one simple piece: a small decision tree.")
section("Decision trees")
card("Decision tree", "A flowchart of yes/no questions about the features. You start at the top, answer each question, follow the arrow, and end at a leaf of the tree that gives the prediction.",
     "Twenty Questions, but the computer chooses the best questions by itself from the training data.", ex("""
     from sklearn.tree import DecisionTreeClassifier, export_text
     X = [[0.40, 0.01], [0.50, 0.02], [0.01, 0.50], [0.02, 0.60], [0.01, 0.02], [0.02, 0.01]]
     y = ["sooty", "sooty", "mildew", "mildew", "healthy", "healthy"]
     tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
     print(export_text(tree, feature_names=["dark_ratio", "white_ratio"]))
     """), "Each XGBoost model is a team of many small trees (depth about [[best_depth]]). A single big tree overfits easily; a team of small ones is much stronger.", tag="Model")
fig("tree_toy.png", "Illustration. Left: a tiny tree. Right: the same questions cut the plane into boxes, one class per box.")
section("Ensembles, bagging and boosting")
p("An <b>ensemble</b> combines many weak models into one strong model. There are two main ways:")
table(["", "Random forest (bagging)", "XGBoost (boosting)"], [
    ["How trees are built", "all at the same time, independently, each on a random sample", "one after another; each new tree focuses on what the previous ones got wrong"],
    ["How they are combined", "vote or average", "add up their small corrections"],
    ["Typical tree", "deep", "shallow (a few questions)"],
    ["Main risk", "less accurate if trees are too similar", "overfits if too many rounds or too high learning rate"],
], "", ["22%", "39%", "39%"])
section("Boosting, with numbers")
p("Here is boosting on four numbers. We want to predict y = 3, 5, 9, 11 for x = 1, 2, 3, 4. Start with the <b>average</b> (7). Each round fits a tiny tree to the <b>leftovers</b> (residuals = true - predicted) and adds a fraction of it (the learning rate).")
fig("boosting.png", "Illustration with a real calculation (below). Red numbers are what is still wrong; they shrink each round.")
out(ex("""
import numpy as np
y = np.array([3.0, 5.0, 9.0, 11.0]); lr = 0.5
pred = np.full(4, y.mean())
for r in (1, 2):
    resid = y - pred
    fix = np.r_[[resid[:2].mean()] * 2, [resid[2:].mean()] * 2]   # a one-question tree: x <= 2 or not
    pred = pred + lr * fix
    print("round", r, "| leftovers were", resid, "| new predictions", pred)
"""))
fig("boost_curve.png", "Illustration: boosting a smooth curve with tiny depth-2 trees. More rounds fit the shape better; too many would start to fit the noise.")
card("Gradient boosting", "Boosting where each new tree is fitted to the <b>gradient</b> (the direction of steepest improvement) of the loss function. For squared error the gradient is simply the leftover; for classification it is a similar 'how wrong, in which direction' signal for each class.",
     "Keep adding small corrections in the direction that reduces the mistakes the most.", "", "<code>XGBClassifier</code> in <code>make_xgb</code>. XGBoost (eXtreme Gradient Boosting) adds speed tricks and built-in regularisation to this idea.", tag="Concept")
section("The settings (hyperparameters) and what they do")
bc = BEST_CFG
table(["Setting", "Plain meaning", "Our chosen value"], [
    ["<code>max_depth</code>", "how many questions deep each tree may go. Deeper = more detail, more overfitting", str(bc.get("max_depth"))],
    ["<code>learning_rate</code>", "how big a step each tree takes. Small = careful but needs more trees", str(bc.get("learning_rate"))],
    ["<code>n_estimators</code>", "the maximum number of boosting rounds", f"at most {FINAL_CAP} in the final fit"],
    ["<code>subsample</code>", "share of training photos each tree sees (random). Adds variety, reduces overfitting", str(bc.get("subsample"))],
    ["<code>colsample_bytree</code>", "share of features each tree may use (random)", str(bc.get("colsample_bytree"))],
    ["<code>reg_lambda</code> (L2)", "penalty on big leaf scores: keeps individual trees from shouting", str(bc.get("reg_lambda"))],
    ["<code>reg_alpha</code> (L1)", "penalty that pushes small leaf scores to exactly 0: simpler trees", str(bc.get("reg_alpha"))],
    ["<code>early_stopping_rounds</code>", "stop if the validation loss has not improved for this many rounds", "[[final_pat]] in the final fit, [[probe_pat]] while comparing candidates"],
    ["<code>tree_method=\"hist\"</code>", "bins feature values into histograms: much faster, little accuracy loss", "hist"],
    ["<code>objective=\"multi:softprob\"</code>", "8 classes: output one probability per class", "multi:softprob"],
], "", ["27%", "50%", "23%"])
card("Regularisation (L1 and L2)", "Extra penalty terms added to the training goal that punish complicated models. L2 (<code>reg_lambda</code>) shrinks leaf values; L1 (<code>reg_alpha</code>) can set some to zero.",
     "A tax on complexity: the model only gets complicated if it really pays off.", "", "Part of every candidate in <code>xgb_candidates</code> in <code>src/train_pipeline.py</code>.", tag="Concept")
card("Early stopping", "Watch the loss on a validation set while training. If it has not improved for a set number of rounds (patience), stop and keep the best round.",
     "Stop studying when the mock-exam score stops improving.", "", "<code>early_stopping_rounds=[[final_pat]]</code> with <code>eval_set=[(X_tr, y_tr), (X_va, y_va)]</code>. [[xgb_rounds_text]]", "Using the test set as the early-stopping set. We used validation.", "Concept")
section("Many classes: one tree per class per round")
fig("softprob.png", "Left: with 8 classes, each round adds 8 trees. Right (illustration with made-up scores): softmax turns 8 scores into 8 probabilities that add up to 1.")
p("XGBoost cannot output 'Healthy' directly. For every class it keeps a running <b>score</b>; every round adds one new small tree per class. At the end, <b>softmax</b> converts the 8 scores to 8 probabilities, "
  "and <code>np.argmax</code> picks the largest. That is what <code>objective=\"multi:softprob\"</code> means.")
section("Our configuration")
p("<code>run_training_pipeline</code> tries <b>three candidate settings</b>, each trained for up to [[probe_trees]] trees with early stopping (patience [[probe_pat]]), and keeps the one with the highest <b>validation accuracy</b>:")
rows = []
for i, c in enumerate(CANDS, 1):
    rows.append([("<b>" if i == CHOSEN_CAND else "") + f"Candidate {i}" + (" (chosen)</b>" if i == CHOSEN_CAND else "")] + [str(c[k]) for k in ("max_depth", "learning_rate", "subsample", "colsample_bytree", "reg_lambda", "reg_alpha")])
table(["", "max_depth", "learning_rate", "subsample", "colsample", "L2", "L1"], rows, "num", ["22%", "13%", "15%", "13%", "13%", "12%", "12%"])
p("The chosen setting is then cross-validated (5 grouped folds, [[cv_trees]] trees) and refitted for the final model with up to [[final_cap]] rounds and patience [[final_pat]]. [[xgb_rounds_text]]")
table(["Result", "Value"], [
    ["Cross-validation accuracy (training photos)", "[[xgb_cv]]"],
    ["Validation macro F1", "[[xgb_val_f1]]"],
    ["Test accuracy / macro F1", "[[xgb_acc]] / [[xgb_f1]]  ([[xgb_err]] mistakes in [[test_n]] photos)"],
    ["Log loss / ROC-AUC (test)", "[[xgb_ll]] / [[xgb_auc]]"],
    ["Rounds in the final model", "[[best_iter1]] (best round); [[n_rounds]] rounds trained"],
    ["Time to classify one leaf (model only)", "[[xgb_lat]] ms"],
], "howto", ["52%", "48%"])
fig("xgb_curve.png", "Real learning curve. Both losses fall as trees are added; the gap between train and validation is the amount of overfitting.")
section("What XGBoost relied on")
p("XGBoost can report how much each feature contributed (its <b>importance</b>, here the share of total <i>gain</i>: how much the splits using that feature reduced the loss). The five most used features were [[top5]]. By group: [[group_rank]].")
fig("importance.png", "Real importances. Right: a group can be a big share of the features but a smaller share of the importance, or the other way round. Group <code>[[top_group]]</code> carries the most ([[top_group_pct]]).")
callout("warn", "Importance is not causation", "A feature can be used a lot because it is a good <i>clue</i>, not because it <i>causes</i> the disease. It also depends on which correlated features were available. Say 'XGBoost relied on', not 'the disease is caused by'.")


# ---------------------------------------------------------------- 9. Training and evaluation
chapter("Training and evaluation", "How we taught the models, how we chose settings without cheating, and how we measured the result.")
section("Overfitting and underfitting")
fig("overfit.png", "Illustration with made-up data. Too simple a model misses the pattern (underfit). Too flexible a model memorises the noise: perfect on the points it saw, bad on new ones (overfit).")
card("Overfitting and underfitting", "<b>Underfitting</b>: the model is too simple to capture the pattern; it is bad on training data and new data. <b>Overfitting</b>: the model memorises the training data, including its noise; it is great on training data but worse on new data.",
     "Underfitting is not studying enough. Overfitting is memorising last year's answers word for word.", "",
     "The gap between the train and validation curves of XGBoost, the jagged boundary of kNN at small k, and the reason we keep a separate test set.",
     "Judging a model by its training score. Always judge on data the model has not seen.", "Concept")
section("Parameters, hyperparameters and grid search")
table(["", "Parameters", "Hyperparameters"], [
    ["Set by", "the training algorithm", "us, before training"],
    ["Examples here", "the questions and leaf scores inside XGBoost's trees", "k, weights, metric; max_depth, learning_rate, subsample..."],
    ["kNN has...", "none (it just stores data)", "k, weights, metric"],
], "", ["22%", "39%", "39%"])
p("<b>Grid search</b> tries a list of hyperparameter combinations and keeps the best. For kNN we ran <code>GridSearchCV</code> over 300 combinations. For XGBoost we compared three hand-chosen candidates, which is a tiny grid.")
section("Cross-validation")
fig("cv.png", "Illustration. 5-fold cross-validation scores the model five times, each time on a different slice. The grouped version keeps every leaf's photos in one slice.")
card("Cross-validation (k-fold)", "Cut the training data into k slices. Train on k-1 slices, score on the remaining one; repeat so each slice is the scoring slice once. Average the k scores.",
     "Five mini-exams instead of one: a more reliable score, plus a sense of how much it wobbles.", "",
     "<code>StratifiedGroupKFold(n_splits=5)</code> for XGBoost (<code>cross_val_score</code>) and for every kNN step. The score is written as mean (+/- std), for example kNN [[knn_cv]].",
     "Using normal folds when photos have twins: twins in both train and score slices inflate the score. That is why ours is grouped.", "Concept")
section("Choosing the model on validation, not on test")
callout("key", "Rule", "Every choice (kNN settings, XGBoost candidate, which model is best) is made with training cross-validation or the validation set. The test set is used <b>only to report</b> the final numbers. "
        "If you pick the best model by looking at test scores, the test score is no longer an honest estimate.")
p("The app's primary answer comes from <b>[[best_model]]</b>, because it had the higher macro F1 on validation (kNN [[knn_val_f1]], XGBoost [[xgb_val_f1]]). The test <code>test_best_model_is_chosen_on_validation</code> checks this rule. "
  "(The project's own review notes say an earlier version chose the best model on test F1; it was fixed.)")
section("The metrics, with a worked example")
p("Imagine a tiny 3-class test of 30 leaves. The <b>confusion matrix</b> has one row per <i>true</i> class and one column per <i>predicted</i> class. The diagonal is correct answers.")
cm_toy, cm_names = toy_cm()
tp_ = np.diag(cm_toy)
prec_ = tp_ / cm_toy.sum(0)
rec_ = tp_ / cm_toy.sum(1)
f1_ = 2 * prec_ * rec_ / (prec_ + rec_)
V["toy_acc"] = f"{tp_.sum() / cm_toy.sum():.2f}"
V["toy_f1m"] = f"{f1_.mean():.3f}"
V["toy_f1w"] = f"{(f1_ * cm_toy.sum(1)).sum() / cm_toy.sum():.3f}"
fig("cm_toy.png", "Illustration: a made-up 3 x 3 confusion matrix. Read a <i>column</i> for precision, a <i>row</i> for recall.", "58%")
out(ex("""
import numpy as np
cm = np.array([[8, 1, 1],    # truly Healthy
               [2, 7, 1],    # truly Anthracnose
               [0, 1, 9]])   # truly Sooty Mould
tp = np.diag(cm)
precision = tp / cm.sum(axis=0)      # of the leaves I CALLED this class, how many really were?
recall    = tp / cm.sum(axis=1)      # of the leaves that REALLY are this class, how many did I find?
f1 = 2 * precision * recall / (precision + recall)
print("accuracy :", round(tp.sum() / cm.sum(), 3))
print("precision:", precision.round(2), " recall:", recall.round(2))
print("F1       :", f1.round(2), " macro F1:", round(f1.mean(), 3))
"""))
table(["Metric", "Plain meaning", "Use it when"], [
    ["Accuracy", "share of all answers that are right", "classes are balanced (ours are)"],
    ["Precision", "of the leaves I labelled X, the share that really are X", "a false alarm is costly"],
    ["Recall", "of the leaves that really are X, the share I found", "missing a case is costly (a sick leaf called healthy)"],
    ["F1", "one number mixing precision and recall (their harmonic mean: low if either is low)", "you want a single balanced score"],
    ["Macro F1", "average of the per-class F1, all classes count equally", "classes matter equally (ours)"],
    ["Weighted F1", "average of per-class F1, weighted by class size", "classes have very different sizes"],
    ["Log loss", "penalty for the probability given to the true class: -ln(p). Confident and wrong is expensive", "you care about probabilities, not just the winner"],
    ["ROC-AUC", "how well the probabilities rank the right class above the others (1.0 = perfect ranking, 0.5 = chance)", "you want a threshold-free view"],
], "", ["16%", "50%", "34%"])
fig("logloss.png", "Log loss penalty. Giving the true class 0.9 costs 0.11; giving it 0.1 costs 2.30.", "55%")
callout("tip", "Macro vs weighted F1", "Because all our classes have the same size, macro and weighted F1 are the same number (both are [[knn_f1]] for kNN and [[xgb_f1]] for XGBoost). They only differ when classes are unbalanced.")
section("Our real results")
fig("scores.png", "Real test-set scores. Note the axis starts above zero, which makes small differences look larger.")
fig("conf_real.png", "Real confusion matrices on the [[test_n]] test photos. Numbers off the diagonal are mistakes. [[verdict_fewer]]")
fig("perclass.png", "Real per-class F1. The hardest classes are the ones with the lowest bars; look at the matrices to see what each is confused with.")
hard = sorted(CLASSES, key=lambda c: min(KNN["per_class"][c]["f1"], XGB["per_class"][c]["f1"]))[:2]
p(f"In this run the two classes with the lowest F1 (for the weaker model) are <b>{hard[0]}</b> and <b>{hard[1]}</b>. [[gap_note]]")
card("ROC curve and AUC", "A ROC curve plots the true-positive rate against the false-positive rate as you change the probability threshold. The area under it (AUC) is 1.0 for a perfect ranking.",
     "How well do the probabilities put the right answer on top?", "",
     "<code>roc_auc_score(..., average=\"macro\", multi_class=\"ovr\")</code> compares each class against all the others and averages. The stored <b>curve</b> in <code>metrics.json</code> is micro-averaged (all classes pooled), so the curve and the AUC number are computed differently. " +
     ("kNN with k = 1 has only three points on its curve, because its probabilities are only 0 and 1." if BEST_K == 1 else "kNN's probabilities come in steps of 1/k, so its curve has few points."), ("Comparing kNN's and XGBoost's log loss or AUC when kNN uses k = 1 (see chapter 7)." if BEST_K == 1 else "Comparing the curves without checking how each model's probabilities are made (chapter 7)."), "Metric")
fig("roc.png", "Real ROC curves as stored in metrics.json.", "55%")
card("Latency", "How long one prediction takes. We measure the median time of the model alone for one leaf (feature extraction excluded).",
     "How fast does the answer come back?", "", "kNN [[knn_lat]] ms, XGBoost [[xgb_lat]] ms per leaf for the model alone. Feature extraction is measured separately by the app for each photo. All timings were measured on [[cpu]], CPU only.", tag="Metric")
fig("timings.png", "Real timings of each stage (total [[total_s]] s).", "78%")
section("The feature-space picture (PCA)")
fig("pca.png", "The [[n_feat]] numbers squashed to 2 dimensions with PCA (real data). Classes form clouds; where clouds overlap, models make mistakes. 2D loses a lot of information, so overlap here does not mean overlap in 96 dimensions.", "78%")
section("The random-split audit")
p("To show what the leak was worth, the pipeline also refits both models on the old <b>random</b> split and compares: kNN [[rand_k]] (random) against [[grp_k]] (grouped); XGBoost [[rand_x]] against [[grp_x]]. "
  "See chapter 4 for how to read this carefully: the two test sets are different, so the main evidence is the count of [[leaked]] test photos that had twins.")

# ---------------------------------------------------------------- 10. Scenarios
chapter("Scenarios from this project", "Ten real situations, each with what we did and a sentence you can use in the viva. They are the stories behind the design.")
story("a", "The assignment changed: from RNN to kNN and XGBoost",
      "An earlier version compared a BiGRU (a type of RNN) with XGBoost and used a MobileNet CNN to read photos. Then the assignment was made clear: <b>kNN and XGBoost</b>, and the teacher has not taught CNNs or RNNs.",
      "We removed the CNN and the RNN completely (a test, <code>test_no_neural_network_code</code>, checks that no torch or MobileNet code is left in <code>src/</code>). We rebuilt the input as [[n_feat]] hand-made colour, spot, edge and texture features.",
      "The work now matches what was asked and what was taught, runs on a laptop CPU, and every feature can be explained.",
      "&ldquo;The assignment asked for kNN and XGBoost, and we have not been taught CNNs, so we measured the leaf ourselves: colour, spots, edges and texture. Both models read the same 96 numbers, so the comparison is fair.&rdquo;")
story("b", "kNN has no epochs", "The assignment says kNN must be trained for at least 50 epochs, but kNN only stores data.",
      "We treated each value of k from 1 to [[last_k]] as one step, and scored every step with grouped cross-validation and on the validation set.",
      "A real, repeated, measured process that gives the curve of accuracy against k, and an honest answer to the requirement.",
      "&ldquo;kNN has no epochs. We ran [[steps]] steps, k = 1 to [[last_k]], and say so clearly in the report.&rdquo;")
story("c", "Testing a HOG feature group (a design experiment)",
      "We wondered whether adding HOG (histogram of oriented gradients, a shape/edge descriptor) would help. This was an experiment on an <b>earlier split</b> of the data, not part of the final run, and these numbers are not stored in the repository.",
      "On validation, XGBoost stayed at about 99.2% but kNN dropped from about 96% to about 89%. HOG made 240 features instead of 96, and 144 same-weight dimensions drowned the colour signal for kNN's distance.",
      "We dropped HOG. It showed that for kNN, adding features is not free (curse of dimensionality) and that the two models react differently to the same input.",
      "&ldquo;We tried HOG. XGBoost did not mind, but kNN lost about seven points because 144 extra equally weighted features drowned the colour signal. So we kept the 96 features. That experiment was on an earlier split.&rdquo;")
story("d", "Duplicate leaves, and rebuilding the duplicate finder without the CNN",
      "MangoLeafBD has several photos of the same leaf. The first duplicate finder used CNN embeddings to propose look-alikes; the CNN was removed.",
      "We rebuilt it: propose the [[neigh]] nearest photos in the 96-feature space (cosine similarity), verify each candidate with ORB keypoints + RANSAC (at least [[min_inl]] agreeing keypoints) or an md5 match, join verified pairs with union-find, then split whole groups.",
      "[[leaked]] of [[audit_n]] random-split test photos had a twin elsewhere. Now no group crosses train, validation and test (a test checks this on the saved manifest).",
      "&ldquo;A random split leaks: twins of test photos were in training. We group photos by source leaf first, then split groups, so the test set is really unseen. The detection is automatic, so a few twins may remain.&rdquo;")
story("e", "The k = 1 result" if BEST_K == 1 else "The choice of k", "The search for k chose k = [[best_k]] (weights [[k_weights]], metric [[k_metric]]).",
      "We reported it as it is, explained what it means for probabilities, and added the accuracy-versus-k curve for all [[steps]] steps.",
      ("A reader can see that k was chosen from evidence, and knows not to compare kNN's log loss and ROC-AUC with XGBoost's when k = 1." if BEST_K == 1 else "A reader can see that k was chosen from evidence, not guessed."),
      ("&ldquo;With k = 1 there is no vote, so kNN's probabilities are only 0 or 1. That is why we compare the models on accuracy and F1, and treat log loss and AUC as not comparable for kNN.&rdquo;" if BEST_K == 1 else "&ldquo;We tried every k from 1 to 50 with grouped cross-validation and took the best, so k is chosen from evidence.&rdquo;"))
story("f", "Choosing the best model on validation", "Choosing the winner by test score would quietly use the test set for selection.",
      "<code>best_model</code> is the model with the higher macro F1 on <b>validation</b> (<code>val_f1_macro</code>). The app's primary answer comes from it. A unit test enforces this.",
      "The test set stays an honest final exam. The chosen model here is <b>[[best_model]]</b>.",
      "&ldquo;We chose on validation. The test set was opened once at the end to report scores.&rdquo;")
story("g", "The random-split audit", "How much did the leak inflate the scores?",
      "<code>run_training_pipeline</code> refits both models on the old random split and stores both accuracies next to the grouped-split ones in <code>split_audit</code>.",
      "It gives the dashboard and report a measured comparison: kNN [[rand_k]] vs [[grp_k]], XGBoost [[rand_x]] vs [[grp_x]].",
      "&ldquo;The two test sets differ, so small gaps are not all leakage. The solid fact is that [[leaked]] of [[audit_n]] random-split test photos had twins.&rdquo;")
story("h", "The live app: one photo, start to finish", "We wanted the examiner to see what happens inside, not just a label.",
      "One upload goes to <code>POST /api/predict</code>. <code>extract_features</code> makes the 96 numbers once; both models give probabilities; <code>explain()</code> adds the kNN neighbours and XGBoost's staged probabilities; <code>occlusion_map</code> (a separate call) hides patches of the leaf to see what matters.",
      "Both models are shown with the same input, and the dashboard draws each step from one real answer.",
      "&ldquo;Features are computed once and shared. kNN's explanation is its nearest training photos; XGBoost's is how its probability grows as trees are added.&rdquo;")
fig("app_flow.png", "What happens when a photo is sent to the app.")
fig("app_explain.png", "Real output for one test leaf (true class [[ex_true]]; XGBoost says [[ex_xgb]] with confidence [[ex_xgb_conf]]; kNN says [[ex_knn]]). Left: the shortest distance per class. Middle: XGBoost's probability as trees are added. Right: the occlusion map.")
story("i", "Tests that protect the guarantees", "Promises such as 'at least 50 steps' or 'no photo group crosses splits' can silently break after a change.",
      "<code>tests/test_project.py</code> checks them automatically (list below).",
      "If someone retrains or edits the code and a promise breaks, a test fails loudly.",
      "&ldquo;We wrote tests for the promises we make in the report.&rdquo;")
table(["Test", "What it protects"], [
    ["<code>test_knn_ran_at_least_50_steps</code>", "the kNN sweep has at least 50 steps, starting k = 1, 2, 3, with matching score lists"],
    ["<code>test_only_the_two_assigned_models</code>", "metrics contain exactly kNN and XGBoost"],
    ["<code>test_no_neural_network_code</code>", "no torch, torchvision, MobileNet or GRU text in <code>src/</code>"],
    ["<code>test_no_photo_group_crosses_splits</code>", "every group has exactly one split in the manifest"],
    ["<code>test_demo_leaves_come_from_the_test_split</code>", "the demo photos in the app are test-set photos (matched by file size)"],
    ["<code>test_best_model_is_chosen_on_validation</code>", "best_model has the highest validation F1"],
    ["<code>test_demo_prediction_includes_explanations</code>", "the API returns both models, k neighbours with sorted distances, votes adding up to 1, staged XGBoost probabilities that end at the final answer"],
    ["<code>test_occlusion_returns_7x7_grid</code>", "the occlusion map is a 7 x 7 grid"],
    ["<code>test_bad_uploads_are_rejected</code>", "empty file and non-image return 400 without a traceback; a file over 10 MB returns 413"],
    ["<code>test_unknown_names_are_rejected</code>", "unknown demo id returns 404, unknown model returns 422"],
], "", ["42%", "58%"])
story("j", "Report and slides that cannot drift", "Numbers typed by hand into a report or slides go out of date the moment the models are retrained.",
      "<code>scripts/content.py</code> reads <code>artifacts/metrics.json</code>; <code>make_figures.py</code>, <code>generate_report.py</code> (+ <code>render_docx.js</code>) and <code>generate_slides.py</code> use it. <code>make_docs.sh</code> reruns everything. This guide does the same.",
      "After a retrain, one command refreshes every document, and the words (such as the k = 1 note) change with the numbers.",
      "&ldquo;Every number in our report and slides is generated from metrics.json, so they always match the results.&rdquo;")
fig("doc_flow.png", "One results file feeds every document.", "80%")


# ---------------------------------------------------------------- 11. Code walk-through
chapter("Code walk-through, file by file",
        "Short quotes from the real code (copied from the files when this guide was built), each followed by what it means in plain English. You do not need to memorise code; you need to be able to say what each file is for.")
fig("code_map.png", "How the files fit together. Green: data and features. Blue: models and app. Orange: saved results. Grey and red: scripts and tests.")


def walk(title: str, src: str, notes: list[tuple[str, str]]) -> None:
    out(f'<div class="snippet">{code(src, label=title)}</div>')
    out('<ul class="note-list">' + "".join(f"<li><code>{esc(a)}</code>: {b}</li>" for a, b in notes) + "</ul>")


section("src/dataset.py: getting and checking the data")
p("Downloads the dataset (only if <code>data/raw</code> is missing), checks every image can be opened, and writes <code>dataset_manifest.csv</code> (one row per photo: path, label, size). The first version of the split also lives here.")
walk("build_manifest: reading every image", block("src/dataset.py", "for cls_name in class_names:", 22, 0), [
    ("sorted(cls_dir.rglob(\"*\"))", "list every file under the class folder in a fixed order, so runs are repeatable."),
    ("with Image.open(img_path) as im", "open the file just to read its size and mode; the <code>with</code> closes it again."),
    ("except Exception: corrupted += 1", "a damaged file is counted and skipped instead of crashing the whole run."),
    ("records.append({...})", "one dictionary per photo; the list becomes the DataFrame (the manifest table)."),
])
section("src/dedup.py: finding twin photos and splitting safely")
walk("find_photo_groups: the careful check of one pair", block("src/dedup.py", "def inliers(i: int, j: int)", 15), [
    ("knnMatch(d1, d2, k=2)", "for every keypoint in photo i, find its two best matches in photo j."),
    ("distance < 0.75 * pair[1].distance", "the ratio test: keep a match only if clearly better than the runner-up."),
    ("len(good) < 12: return 0", "too few matches: not the same leaf."),
    ("estimateAffinePartial2D(... RANSAC ...)", "find the rotate + zoom + shift that most matches agree on."),
    ("int(mask.sum())", "the number of agreeing matches (inliers). The caller compares it with <code>MIN_INLIERS</code> = [[min_inl]]."),
])
walk("find_photo_groups: candidates and union-find", block("src/dedup.py", "verified = 0", 10), [
    ("np.argsort(similarity[i])[::-1][:NEIGHBOURS]", "the [[neigh]] most similar photos (by cosine similarity of the standardised features)."),
    ("labels[i] != labels[j]", "photos of different classes are never compared."),
    ("digests[i] == digests[j] or inliers(i, j) >= MIN_INLIERS", "identical file, or enough agreeing keypoints, means same leaf."),
    ("parent[root(i)] = root(j)", "union: merge the two groups."),
])
walk("grouped_split: dealing out whole groups", func_src("src/dedup.py", "grouped_split"), [
    ("for label in np.unique(labels)", "do it separately for each class, so every class keeps about 70/15/15."),
    ("rng.permutation(np.unique(groups[idx]))", "shuffle the <i>groups</i> (not the photos)."),
    ("filled[name] + len(members) <= target[name]", "put the whole group in test (then validation) while there is room; everything else is training."),
])
section("src/features.py: photo to 96 numbers")
p("Quoted in chapter 6. Two pieces are worth knowing by heart: the HSV spot rules and the LBP loop.")
walk("extract_features: the spot rules", block("src/features.py", "# coloured spots", 9), [
    ("hue, sat, val = hsv[:, :, 0], ...", "split the HSV image into its three channels."),
    ("np.mean(val < 55)", "the mean of True/False values is the share of pixels that satisfy the rule."),
    ("hue >= 5 & hue < 20", "OpenCV hue runs 0..180, so these are small numbers."),
])
walk("extract_features: local binary patterns", block("src/features.py", "# local binary patterns", 9), [
    ("shifts = [(-1, -1), ...]", "the 8 neighbour positions around a pixel."),
    ("(neighbour >= centre) << bit", "1 if the neighbour is at least as bright, placed at bit position <code>bit</code>."),
    ("code |= ...", "combine the 8 bits into one number 0..255 for every pixel at once (no pixel loop)."),
    ("_LBP_TABLE[code]", "map 256 codes to the 10 uniform classes; <code>bincount</code> then counts them."),
])
section("src/train_pipeline.py: the whole experiment")
p("<code>run_training_pipeline</code> is one long function that runs in this order: scan data, features (cached in <code>extracted_features.npz</code>), group duplicates and split, XGBoost (3 candidates, cross-validation, final fit), kNN (grid search then the 50 steps), the random-split audit, choose the best model on validation, write <code>metrics.json</code> and plots.")
walk("XGBoost: choosing a candidate on validation", block("src/train_pipeline.py", "for cfg in xgb_candidates:", 7), [
    ("make_xgb(num_classes, cfg, n_estimators=..., early_stopping_rounds=...)", "a short trial run of each candidate."),
    ("eval_set=[(X_va, y_va)]", "the validation set tells early stopping when to stop."),
    ("val_acc > best_xgb_val_acc", "keep the candidate with the best validation accuracy. The test set is not used."),
])
walk("Choosing the best model on validation", block("src/train_pipeline.py", "best_model_name = max", 1), [
    ("val_f1", "a dictionary with each model's macro F1 on the validation set."),
    ("max(val_f1, key=val_f1.get)", "the name with the highest value."),
])
section("src/inference.py: using the trained models")
walk("PlantDiseaseInferenceEngine.predict_image", trim(func_src("src/inference.py", "PlantDiseaseInferenceEngine.predict_image"), 22), [
    ("extract_features(pil_img)", "photo to 96 numbers, once."),
    ("features.reshape(1, -1)", "scikit-learn wants a table, so one row."),
    ("model.predict_proba(X)[0]", "each model returns 8 probabilities."),
    ("self.best_model_name", "the primary answer comes from the model that won on validation."),
])
walk("explain(): how the app shows kNN and XGBoost thinking", block("src/inference.py", "distances, indices = knn.kneighbors", 12), [
    ("knn.kneighbors(scaler.transform(X))", "the nearest training photos and their distances."),
    ("self.knn_train_labels[i]", "turns a neighbour's index into its class name."),
    ("iteration_range=(0, r)", "XGBoost's prediction using only the first r rounds: this makes the 'trees growing' animation."),
])
p("<code>occlusion_map</code> hides a 3 x 3-tile patch around each tile of a 7 x 7 grid, recomputes the 96 features for each variant, and measures how much the predicted class's probability drops. A big drop means that area mattered.")
section("app/main.py: the web server")
table(["Endpoint", "Method", "What it does"], [
    ["<code>/</code>", "GET", "serves <code>app/static/index.html</code> (the dashboard)"],
    ["<code>/api/health</code>", "GET", "status, version, number of demo images and projection points"],
    ["<code>/api/metrics</code>", "GET", "the whole <code>metrics.json</code>"],
    ["<code>/api/embeddings</code>", "GET", "3D PCA coordinates of the test photos, with each model's prediction"],
    ["<code>/api/diseases</code>", "GET", "the disease information from <code>src/disease_info.py</code>"],
    ["<code>/api/demo-images</code>", "GET", "the list of demo test leaves"],
    ["<code>/api/predict</code>", "POST", "upload a photo (<code>UploadFile</code>); returns both models' predictions and the explanation"],
    ["<code>/api/predict-demo/{demo_id}</code>", "POST", "same, for one of the demo leaves"],
    ["<code>/api/occlusion</code>", "POST", "upload a photo and a model name; returns the 7 x 7 occlusion grid"],
    ["<code>/static</code>, <code>/demo</code>, <code>/plots</code>", "GET", "static files: JavaScript/CSS, demo photos, saved plots"],
], "", ["34%", "10%", "56%"])
walk("Reading an upload safely", func_src("app/main.py", "_read_image"), [
    ("file.file.read(MAX_UPLOAD_BYTES + 1)", "read at most 10 MB plus one byte, so a too-big file is detected without loading all of it."),
    ("HTTPException(status_code=413 ...)", "error code 413: payload too large. 400 means bad request."),
    ("except (OSError, ValueError, ...)", "a file that is not a real image gives a clean 400 message, not a crash with a traceback."),
])
p("Handlers use plain <code>def</code> (not <code>async def</code>) so FastAPI runs the heavy computation in a worker thread, and a <code>threading.Lock</code> (<code>inference_lock</code>) lets only one prediction use the shared models at a time.")
section("The front end, scripts and tests")
table(["File", "What it is for"], [
    ["<code>app/static/index.html</code>", "the page structure: header, five tabs, the model graph, the Guided demo"],
    ["<code>app/static/styles.css</code>", "colours, layout, light and dark themes"],
    ["<code>app/static/app.js</code>", "main logic: loads metrics and demo data, uploads photos, paints and re-diagnoses, draws the charts with Plotly (results, confusion matrix, feature space)"],
    ["<code>app/static/flow.js</code>", "the model graph: replays one real prediction step by step (photo, features, models, verdict)"],
    ["<code>app/static/lab.js</code>", "the experiments in 'Inside the models': kNN voting, XGBoost growing tree by tree, occlusion heatmap"],
    ["<code>app/static/vendor/plotly-2.35.2.min.js</code>, <code>fonts/</code>", "third-party chart library and fonts, served locally so the app works offline"],
], "", ["38%", "62%"])
table(["Script", "What it does"], [
    ["<code>scripts/content.py</code>", "reads <code>metrics.json</code> and <code>links.json</code>; builds comparison tables and sentences shared by the report and slides"],
    ["<code>scripts/make_figures.py</code>", "draws print-friendly figures (curves, confusion matrices, timings, samples, duplicate pair)"],
    ["<code>scripts/generate_report.py</code> + <code>render_docx.js</code>", "writes the Word comparison report"],
    ["<code>scripts/generate_slides.py</code>", "writes the PowerPoint slides"],
    ["<code>scripts/build_notebook.py</code>", "builds the self-contained notebook that trains everything"],
    ["<code>scripts/export_embeddings.py</code>", "saves the feature-space projection so the app works without the large training files"],
    ["<code>scripts/package_code.py</code>", "zips the source for submission"],
    ["<code>scripts/make_study_guide.py</code>", "builds this PDF"],
    ["<code>make_docs.sh</code>", "runs the document scripts in order"],
], "", ["38%", "62%"])
p("<b>Tests</b> are in <code>tests/test_project.py</code> and were listed in chapter 10. Run them with <code>.venv/bin/python -m unittest discover -s tests -v</code> after training.")

# ---------------------------------------------------------------- 12. The web app
chapter("The web app", "The app is not part of the assignment's grading code, but it is the best way to <i>show</i> what the models do. Know what each tab demonstrates.")
section("How to run it")
ol("Open a terminal in the project folder (the one with <code>run_dashboard.sh</code>).",
   "Run <code>./run_dashboard.sh</code>. It runs <code>.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000</code>.",
   "Open <b>http://127.0.0.1:8000</b> in a browser. Press <b>Guided demo</b> for a walk-through; keys 1 to 5 switch tabs.")
p("The trained models are in <code>artifacts/</code>, so nothing needs to be trained to run the app. The server loads both models once at start-up (<code>lifespan</code> in <code>app/main.py</code>).")
section("The five tabs and the idea each one shows")
table(["Tab", "What you see", "ML idea it demonstrates"], [
    ["1. Live diagnosis", "pick a test leaf, a random leaf, or upload a photo; the model graph lights up step by step; probabilities per class; leaf measurements and field advice; paint over a lesion and re-diagnose; session history",
     "the whole pipeline on one input; features are shared by both models; how a change in the photo changes the features and the verdict"],
    ["2. Inside the models", "kNN 'Play vote' (neighbours voting one by one); XGBoost 'Grow forest' (probability changing as trees are added); occlusion heatmap",
     "how kNN decides (nearest examples) and how boosting accumulates small corrections; which part of the photo matters"],
    ["3. Training & results", "training replay (kNN accuracy over steps, XGBoost loss over rounds), time per stage, the leak audit, test scores, ROC curves, leaderboard with chosen settings",
     "learning curves, overfitting, the 50 kNN steps, honest evaluation, leakage"],
    ["4. Errors", "confusion matrix (counts or row percent) with drill-down, per-class precision, recall and F1",
     "where the models make mistakes and which classes are confused"],
    ["5. Feature space", "3D or 2D PCA map of the test leaves coloured by disease or by each model's errors; XGBoost's feature importance; disease reference cards",
     "feature space, why kNN works (clusters), why some leaves are hard (overlap), what XGBoost relied on"],
], "", ["16%", "42%", "42%"])
SHOT_NOTE = ""
for _name, _title in [("app_diagnosis.png", "Tab 1, Live diagnosis"), ("app_inside.png", "Tab 2, Inside the models"), ("app_results.png", "Tab 3, Training and results"), ("app_errors.png", "Tab 4, Errors"), ("app_space.png", "Tab 5, Feature space")]:
    fig(_name, f"Screenshot of the running app: {_title}. (Captured when this guide was written; the app may look slightly different later.)", "88%")
callout("tip", "A good 2-minute demo", "(1) Tab 1: pick a test leaf, watch the graph, say 'both models read the same 96 numbers'. (2) Tab 2: play the kNN vote, then grow the forest. "
        "(3) Tab 3: show the leak audit and say 'we split by leaf, not by photo'. (4) Tab 4: open the confusion matrix and name the most confused pair.")

# ---------------------------------------------------------------- 13. Viva prep
chapter("Viva preparation", "Questions an examiner is likely to ask, with short, correct answers. Say them in your own words; do not read them out. Numbers in the answers come from the results file.")
VIVA = [
    ("The project and the problem", QA_PROBLEM + [
        ("What did you build, in one sentence?", "A program that classifies a mango leaf photo into one of 8 conditions using kNN and XGBoost on 96 hand-made colour, spot, edge and texture features, with an honest leak-free evaluation and a web app."),
        ("Why not a CNN?", "The course has not taught CNNs, the assignment asks for kNN and XGBoost, and hand-made features run on a laptop CPU and can each be explained. An earlier version used a CNN and an RNN; we removed them."),
    ]),
    ("Data and leakage", [
        ("What is data leakage?", "Information from the test set reaching the model during training, so the test no longer measures performance on new data. Here: twin photos of one leaf sitting on both sides of a random split."),
        ("Why three sets instead of two?", "Train to learn, validation to choose settings and the best model, test only to report. If you choose using the test set, it is no longer an honest final exam."),
        ("What is a stratified split?", "A split that keeps the class proportions equal in every part. Ours also keeps duplicate photos together (grouped)."),
        ("How did you find the duplicates?", "Cheap guess: the [[neigh]] most similar photos by cosine similarity of the features. Careful check: identical md5 or ORB keypoints plus RANSAC with at least [[min_inl]] agreeing matches. Union-find turns pairs into groups, and we split whole groups."),
        ("How many leaked, and are your groups perfect?", "[[leaked]] of [[audit_n]] test photos in a random split had a twin elsewhere. The detection is automatic, so a few twins may remain or different leaves may be grouped."),
    ]),
    ("Features", [
        ("What is a feature, and what are yours?", "A number that describes the example. Ours: 96 numbers in 8 groups: HSV histograms, Lab and RGB statistics, vegetation indices, spot ratios, edges, LBP texture and a 3 x 3 colour grid."),
        ("Why standardise?", "kNN adds up distances, so features with big numbers would dominate. Standardising gives each feature spread 1. XGBoost does not need it, since trees only compare a feature with a threshold."),
        ("Why HSV or Lab and not only RGB?", "HSV separates colour from brightness; Lab gives a green-to-red axis that matches perception. Together they make yellowing and browning easier to measure."),
        ("What does LBP measure?", "Fine texture: for each pixel, which neighbours are brighter; the share of each of 10 uniform pattern classes."),
    ]),
    ("kNN", [
        ("How does kNN work?", "It stores the training photos. For a new photo it finds the k nearest in the standardised feature space and takes a vote."),
        ("Why does kNN have no epochs, and how did you reach 50?", "It does not learn step by step, it only stores data. We ran [[steps]] steps, k = 1 to [[last_k]], each scored by grouped cross-validation and on validation, and we say so in the report."),
        ("Why is the chosen k = [[best_k]]? What does it mean?", "Grid search over k, weights and metric with grouped cross-validation chose k = [[best_k]], [[k_weights]], [[k_metric]]. " + ("With k = 1 there is no vote, so probabilities are 0 or 1 and log loss and AUC are not comparable with XGBoost's. " if BEST_K == 1 else "")),
        ("What is the curse of dimensionality?", "With many features, all points become almost equally far apart, so 'nearest' means less. Our HOG experiment showed it: kNN lost accuracy when 144 equal-weight features were added."),
        ("Euclidean vs Manhattan vs cosine?", "Straight-line distance, sum of absolute differences, and angle between vectors. We let cross-validation choose; it picked [[k_metric]]."),
    ]),
    ("XGBoost and trees", [
        ("How does XGBoost work?", "It builds small decision trees one after another. Each new tree is fitted to the mistakes (gradient of the loss) of the trees so far, and a fraction of it (the learning rate) is added. For 8 classes each round adds 8 trees and softmax turns the 8 scores into probabilities."),
        ("How is XGBoost different from a random forest?", "A random forest grows deep trees independently and averages them. XGBoost grows shallow trees in sequence, each correcting the previous ones, and has built-in regularisation."),
        ("How do you prevent overfitting in XGBoost?", "Shallow trees (max_depth [[best_depth]]), a small learning rate ([[best_lr]]), subsampling of rows ([[best_sub]]) and columns ([[best_col]]), L1/L2 penalties, and early stopping on the validation set."),
        ("Did early stopping stop training?", "[[xgb_rounds_text]]"),
        ("What did XGBoost use most?", "The top features were [[top5]]. By group: [[group_rank]]. Importance means 'used a lot', not 'causes'."),
    ]),
    ("Training and evaluation", [
        ("What is overfitting?", "Memorising the training data including its noise, so training scores are high and new-data scores are lower. We detect it with validation data and cross-validation."),
        ("What is cross-validation, and why grouped?", "Split the training data into 5 slices, score on each slice while learning from the others, average. Grouped keeps all photos of one leaf in the same slice, so twins cannot inflate the score."),
        ("Explain precision, recall and F1.", "Precision: of the leaves I called X, how many were X. Recall: of the real X leaves, how many I found. F1 is their harmonic mean. Macro F1 averages classes equally; our classes are balanced, so macro and weighted F1 are the same."),
        ("Why log loss as well as accuracy?", "Accuracy only checks the winner. Log loss also checks the probabilities: confident and wrong is penalised heavily. XGBoost's log loss is [[xgb_ll]]; kNN's [[knn_ll]] is not comparable when k = 1."),
        ("Which model is better?", "[[verdict_fewer]] [[gap_note]] We chose [[best_model]] as primary on validation F1 (not on test)."),
        ("Why not choose on the test set?", "Then the test set is part of the selection and the final score is optimistic. We use validation for every choice."),
    ]),
    ("Limits and next steps", [
        ("What are the limitations?", "One dataset; similar backgrounds and lighting; hand-made thresholds (a white wall counts as white); the model always answers one of 8 classes, even for a non-leaf; a few twin photos may remain; accuracy on field photos was not measured."),
        ("What would you do next?", "Test on new photos taken in the field, add 'unknown' handling (a confidence threshold), try more models once they are taught, calibrate the probabilities, and package the app in Docker for deployment."),
        ("Why is the model so confident on a leaf of another species?", "Softmax and kNN always produce probabilities that sum to 1 over the 8 known classes; they have no 'none of these' option unless we add one."),
    ]),
]
n_q = 0
for group, qs in VIVA:
    section(group)
    out("".join(f'<div class="qa"><div class="q">{q}</div><div class="a">{a}</div></div>' for q, a in qs))
    n_q += len(qs)
V["n_q"] = str(n_q)


# ---------------------------------------------------------------- Appendix A: cheat sheet
appendix("A", "One-page cheat sheet", "Key numbers and sentences. Numbers are read from the results file when the guide is built.")
out('<div class="cheat">')
table(["Fact", "Value"], [
    ["Dataset", "MangoLeafBD, [[n_total]] photos, [[n_classes]] classes, 500 each (balanced)"],
    ["Split (grouped by source leaf)", "[[n_train]] train / [[n_val]] validation / [[n_test]] test; [[n_groups]] photo groups"],
    ["Features", "[[n_feat]] hand-made numbers in 8 groups (HSV 32, Lab 9, RGB 6, vegetation 3, spots 5, edges 4, LBP 10, grid 27)"],
    ["kNN", "k = [[best_k]], [[k_weights]], [[k_metric]]; steps run: [[steps]] (k = 1 ... [[last_k]]); test acc [[knn_acc]], macro F1 [[knn_f1]], [[knn_err]] mistakes"],
    ["XGBoost", "depth [[best_depth]], learning rate [[best_lr]], subsample [[best_sub]], colsample [[best_col]], L2 [[best_l2]], L1 [[best_l1]]; [[best_iter1]] rounds; test acc [[xgb_acc]], macro F1 [[xgb_f1]], [[xgb_err]] mistakes"],
    ["Cross-validation (5 grouped folds)", "kNN [[knn_cv]]; XGBoost [[xgb_cv]]"],
    ["Log loss / AUC", "kNN [[knn_ll]] / [[knn_auc]] (not comparable if k = 1); XGBoost [[xgb_ll]] / [[xgb_auc]]"],
    ["Best model on validation", "[[best_model]] (macro F1: kNN [[knn_val_f1]], XGBoost [[xgb_val_f1]])"],
    ["Leak audit", "[[leaked]] of [[audit_n]] random-split test photos had a twin; accuracy random vs grouped: kNN [[rand_k]] vs [[grp_k]], XGBoost [[rand_x]] vs [[grp_x]]"],
    ["Latency (model only, per leaf)", "kNN [[knn_lat]] ms, XGBoost [[xgb_lat]] ms; whole run [[total_min]] min on [[cpu]], CPU only"],
], "howto", ["26%", "74%"])
table(["Say this", "Not this"], [
    ["kNN has no epochs; we ran [[steps]] steps of k.", "kNN trained for 50 epochs."],
    ["We split by source leaf to avoid leakage.", "We removed all duplicates."],
    ["We chose the model on validation.", "We chose the best test score."],
    ["Both models read the same 96 hand-made features.", "A neural network found the features."],
    ["The difference is small and within chance for one test set (if only a few photos).", "XGBoost/kNN is clearly better."],
    ["Accuracy on field photos was not measured.", "It works on any mango leaf photo."],
], "", ["50%", "50%"])
out("</div>")
p("<b>Key terms in 10 words each:</b> overfitting: memorises training; leakage: test info reaches training; stratified: same class mix; grouped: twins stay together; "
  "standardise: same ruler for every feature; k: how many neighbours vote; boosting: trees fix the previous mistakes; softmax: scores to probabilities; "
  "F1: balance of precision and recall; log loss: punishes confident mistakes.")

# ---------------------------------------------------------------- Appendix B: glossary
appendix("B", "Glossary, A to Z", "One line each. Look here when a word in a question sounds unfamiliar.")
GLOSS = {
    "Accuracy": "the share of answers that are correct.",
    "AUC (ROC-AUC)": "area under the ROC curve; 1 is perfect ranking, 0.5 is chance.",
    "Bias": "error from a model that is too simple to fit the pattern.",
    "Binary classification": "a classification problem with two possible answers.",
    "Boosting": "building trees one after another, each fixing the previous mistakes.",
    "Canny": "an edge detector that draws thin lines along strong edges.",
    "Channel": "one colour layer of an image (red, green or blue).",
    "Classification": "predicting a category.",
    "Confusion matrix": "table of true class against predicted class; the diagonal is correct.",
    "Cosine similarity": "how closely two vectors point in the same direction (1 = same).",
    "Cross-validation": "scoring a model on several different held-out slices of the training data.",
    "Curse of dimensionality": "in many dimensions all points look equally far apart.",
    "Decision tree": "a flowchart of yes/no questions that ends in a prediction.",
    "Early stopping": "stop training when the validation loss stops improving.",
    "Edge": "a place where brightness changes quickly.",
    "Ensemble": "many models combined into one.",
    "Epoch": "one full pass over the training data (for models that learn step by step).",
    "F1 score": "the harmonic mean of precision and recall.",
    "Feature": "one measured number describing an example.",
    "Feature importance": "how much a feature was used (here, share of total gain).",
    "Gradient boosting": "boosting that fits each tree to the gradient of the loss.",
    "Grid search": "trying every combination of a list of settings.",
    "Hyperparameter": "a setting chosen by us before training (k, max_depth, ...).",
    "Histogram": "counts of values in ranges (bins).",
    "HSV": "hue, saturation, value colour space.",
    "Inlier": "a match that agrees with the best RANSAC transformation.",
    "k (in kNN)": "the number of neighbours that vote.",
    "Keypoint": "a distinctive spot in an image (corner or blob) found by ORB.",
    "Lab": "a colour space with lightness and two colour axes (green-red, blue-yellow).",
    "Lazy learner": "a model that only stores data and does its work at prediction time.",
    "Leakage": "test information reaching the model during training.",
    "Learning rate": "how big a step each new tree takes.",
    "LBP": "local binary pattern: a texture descriptor from neighbour comparisons.",
    "Log loss": "penalty -ln(p) on the probability given to the true class.",
    "Macro average": "average over classes, each class counting equally.",
    "md5": "a fingerprint of a file's bytes; same md5 means identical file.",
    "MSE": "mean squared error, a regression score.",
    "Multi-class": "three or more classes, exactly one is right.",
    "Multi-label": "several labels may be true at once.",
    "NGRDI": "(G - R) / (G + R), a greenness index.",
    "ORB": "a fast keypoint detector and descriptor.",
    "Overfitting": "memorising training data; bad on new data.",
    "Parameter": "something the model learns during training.",
    "PCA": "a way to squash many dimensions into a few for drawing.",
    "Pipeline": "chained steps (scale, then classify) acting as one model.",
    "Precision": "of the items called X, the share that really are X.",
    "RANSAC": "robust fitting that ignores wrong matches.",
    "Recall": "of the real X items, the share found.",
    "Regression": "predicting a number.",
    "Regularisation": "a penalty on complexity (L1, L2).",
    "ROC curve": "true-positive rate against false-positive rate across thresholds.",
    "Softmax": "turns scores into probabilities that sum to 1.",
    "Stratified": "keeping class proportions the same in each part.",
    "Supervised learning": "learning from examples that have labels.",
    "Standardisation (z-score)": "subtract the mean, divide by the std.",
    "Test set": "data used once, at the end, for the final score.",
    "Train set": "data the model learns from.",
    "Underfitting": "a model too simple to capture the pattern.",
    "Union-find": "a structure that merges items into groups.",
    "Validation set": "data used to choose settings and the best model.",
    "Variance": "error from a model that is too sensitive to the training data.",
    "XGBoost": "an efficient gradient-boosting library of decision trees.",
}
out('<dl class="glossary two">' + "".join(f"<dt>{esc(k)}</dt><dd>{v}</dd>" for k, v in sorted(GLOSS.items(), key=lambda kv: kv[0].lower())) + "</dl>")

# ----------------------------------------------------------------------------------------------
if __name__ == "__main__" or True:
    pages = build_pdf()
    print(f"Study guide written: {ARGS.out} ({pages} pages, {len(TOC)} headings, {_counters['fig']} figures, {V['n_q']} viva questions)")
