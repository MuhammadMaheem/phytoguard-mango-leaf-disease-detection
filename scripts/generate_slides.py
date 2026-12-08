"""Assignment 3 presentation, built from scratch with native (editable) charts, transitions and animations."""

from __future__ import annotations

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

import content as c

OUT = c.ROOT / "Assignment3_Presentation.pptx"
FONT = "Calibri"
INK = RGBColor(0x0F, 0x23, 0x1A)
MUTED = RGBColor(0x55, 0x6B, 0x5F)
PAPER = RGBColor(0xF6, 0xF8, 0xF4)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FOREST = RGBColor(0x0C, 0x2A, 0x1E)
GREEN = RGBColor(0x1F, 0x8A, 0x5B)
MINT = RGBColor(0x8F, 0xE0, 0xB5)
BLUE = RGBColor(0x22, 0x72, 0xB4)
ORANGE = RGBColor(0xD9, 0x83, 0x1F)
RED = RGBColor(0xC0, 0x39, 0x2B)
LINE = RGBColor(0xD6, 0xE0, 0xD8)
TINT = RGBColor(0xE4, 0xF1, 0xE8)
YELLOW = RGBColor(0xFF, 0xE9, 0x8A)
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


# ---------------------------------------------------------------- helpers
def style(run, size, color, bold=False):
    run.font.name, run.font.size, run.font.bold = FONT, Pt(size), bold
    run.font.color.rgb = color


def text(slide, value, x, y, w, h, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(value.split("\n")):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        run = para.add_run()
        run.text = line
        style(run, size, color, bold)
    return box


def new_slide(title: str | None = None, kicker: str = "", dark: bool = False):
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # "Title Only": keeps real slide titles
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = FOREST if dark else PAPER
    holder = slide.shapes.title
    if title is None:
        holder._element.getparent().remove(holder._element)
        return slide
    holder.left, holder.top, holder.width, holder.height = Inches(0.6), Inches(0.55), Inches(12.1), Inches(0.8)
    holder.text = title
    tf = holder.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = 0
    para = tf.paragraphs[0]
    para.alignment = PP_ALIGN.LEFT
    style(para.runs[0], 32, WHITE if dark else INK, bold=True)
    text(slide, kicker, 0.6, 0.28, 9, 0.3, 13, MINT if dark else GREEN, bold=True)
    text(slide, str(len(prs.slides)), 12.2, 7.02, 0.6, 0.3, 11, MUTED, align=PP_ALIGN.RIGHT)
    return slide


def bullet_list(slide, items, x, y, w, h, size=17, color=INK, gap=11):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(gap)
        pPr = para._p.get_or_add_pPr()
        pPr.set("marL", "228600")
        pPr.set("indent", "-228600")
        etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
        run = para.add_run()
        run.text = item
        style(run, size, color)
    return box


def card(slide, x, y, w, h, fill=WHITE, border=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    box = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = border
    box.shadow.inherit = False
    return box


def labelled_card(slide, x, y, w, h, head, body="", fill=WHITE, head_color=INK, body_color=MUTED,
                  head_size=18, body_size=13):
    box = card(slide, x, y, w, h, fill=fill, border=LINE if fill == WHITE else fill)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.12)
    parts = [(head, head_size, head_color, True)] + ([(body, body_size, body_color, False)] if body else [])
    for i, (value, size, color, bold) in enumerate(parts):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = PP_ALIGN.CENTER
        run = para.add_run()
        run.text = value
        style(run, size, color, bold)
    return box


def picture(slide, path, x, y, w, h):
    """Place an image inside a box without distorting it."""
    if not path.exists():
        return labelled_card(slide, x, y, w, h, "Image missing", path.name)
    with Image.open(path) as im:
        ratio = im.width / im.height
    pw, ph = (w, w / ratio) if w / h < ratio else (h * ratio, h)
    return slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                                    Inches(pw), Inches(ph))


def grid_table(slide, rows, x, y, w, col_widths, row_h=0.4, size=14, highlight=None):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shape.table
    for i, frac in enumerate(col_widths):
        tbl.columns[i].width = Emu(int(Inches(w) * frac))
    for r, row in enumerate(rows):
        for col, value in enumerate(row):
            cell = tbl.cell(r, col)
            cell.fill.solid()
            marked = bool(highlight and highlight(r, col))
            cell.fill.fore_color.rgb = FOREST if r == 0 else (TINT if marked else WHITE)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.text = str(value)
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if col == 0 else PP_ALIGN.CENTER
            if para.runs:
                style(para.runs[0], size, WHITE if r == 0 else INK, bold=r == 0 or marked)
    return shape


def chart(slide, kind, categories, series, x, y, w, h, colors, title="", value_range=None,
          labels=False, number_format="0.00", legend=True, size=12):
    is_line = kind == XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS
    data = XyChartData() if is_line else CategoryChartData()
    if is_line:  # categories are the x values
        for name, values in series:
            points = data.add_series(name)
            for x_value, y_value in zip(categories, values):
                points.add_data_point(float(x_value), y_value)
    else:
        data.categories = categories
        for name, values in series:
            data.add_series(name, values)
    frame = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data)
    ch = frame.chart
    ch.font.name, ch.font.size = FONT, Pt(size)
    ch.font.color.rgb = INK
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        style(ch.chart_title.text_frame.paragraphs[0].runs[0], size + 2, INK, bold=True)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
    for series_obj, color in zip(ch.plots[0].series, colors):
        if is_line:
            series_obj.smooth = False
            series_obj.marker.style = XL_MARKER_STYLE.NONE
            series_obj.format.line.color.rgb = color
            series_obj.format.line.width = Pt(2.25)
        else:
            series_obj.format.fill.solid()
            series_obj.format.fill.fore_color.rgb = color
            series_obj.invert_if_negative = False
    axis = ch.value_axis
    axis.has_major_gridlines = True
    axis.major_gridlines.format.line.color.rgb = LINE
    axis.tick_labels.number_format = number_format
    axis.tick_labels.number_format_is_linked = False
    if value_range:
        axis.minimum_scale, axis.maximum_scale = value_range
    if is_line:
        x_axis = ch.category_axis
        x_axis.minimum_scale, x_axis.maximum_scale = 0, float(categories[-1])
        x_axis.major_unit = 10 if len(categories) <= 60 else 100
        x_axis.has_major_gridlines = False
    if labels:
        plot = ch.plots[0]
        plot.has_data_labels = True
        plot.data_labels.number_format = number_format
        plot.data_labels.number_format_is_linked = False
        plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    return frame


def notes(slide, value: str) -> None:
    slide.notes_slide.notes_text_frame.text = value


def link_line(slide, label, key_or_url, x, y, w, dark=False, size=15):
    value, real = (key_or_url, True) if key_or_url.startswith("http") else c.link(key_or_url)
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.35))
    para = box.text_frame.paragraphs[0]
    head = para.add_run()
    head.text = f"{label}:  "
    style(head, size, WHITE if dark else INK, bold=True)
    run = para.add_run()
    run.text = value.removeprefix("https://")
    normal = MINT if dark else BLUE
    style(run, size, normal if real else (YELLOW if dark else RED), bold=not real)
    if real:
        run.hyperlink.address = value
        keep_run_colour(run)
    return box


def keep_run_colour(run) -> None:
    """Stop the theme's dark hyperlink blue from replacing the run colour (unreadable on dark slides)."""
    link = run._r.find(qn("a:rPr")).find(qn("a:hlinkClick"))
    ext_list = etree.SubElement(link, qn("a:extLst"))
    ext = etree.SubElement(ext_list, qn("a:ext"))
    ext.set("uri", "{A12FA001-AC4F-418D-AE19-62706E023703}")
    ns = "http://schemas.microsoft.com/office/drawing/2018/hyperlinkcolor"
    etree.SubElement(ext, f"{{{ns}}}hlinkClr", nsmap={"ahyp": ns}).set("val", "tx")


# ---------------------------------------------------------------- motion
def add_motion(slide, shapes, transition: str = "fade") -> None:
    """Slide transition plus an automatic staggered fade-in of `shapes` (no clicks needed)."""
    root = slide._element
    trans = etree.SubElement(root, qn("p:transition"))
    trans.set("spd", "med")
    effect = etree.SubElement(trans, qn(f"p:{transition}"))
    if transition == "push":
        effect.set("dir", "l")
    if not shapes:
        return

    next_id = iter(range(5, 5000))
    step = min(160, 1600 // len(shapes))
    effects = []
    for i, shape in enumerate(shapes):
        spid = shape.shape_id
        effects.append(
            f'<p:par><p:cTn id="{next(next_id)}" presetID="10" presetClass="entr" presetSubtype="0" fill="hold" '
            f'nodeType="{"afterEffect" if i == 0 else "withEffect"}">'
            f'<p:stCondLst><p:cond delay="{i * step}"/></p:stCondLst><p:childTnLst>'
            f'<p:set><p:cBhvr><p:cTn id="{next(next_id)}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
            f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst>'
            f'</p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set>'
            f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{next(next_id)}" dur="500"/>'
            f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect>'
            f"</p:childTnLst></p:cTn></p:par>"
        )
    timing = (
        f'<p:timing xmlns:p="{P_NS}"><p:tnLst><p:par>'
        '<p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
        '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
        '<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/>'
        '<p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>'
        '<p:par><p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
        + "".join(effects)
        + "</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn>"
        '<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
        '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst>'
        "</p:seq></p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>"
    )
    root.append(etree.fromstring(timing))


# ---------------------------------------------------------------- slides
def build() -> None:
    d, a = c.DATA, c.AUDIT
    split = d["split_counts"]

    # 1 title
    s = new_slide(dark=True)
    k = text(s, f"{c.LINKS['course']} · Assignment No. 3", 0.8, 1.0, 9, 0.4, 16, MINT, bold=True)
    t = text(s, "Which reads a sick leaf better:\nan RNN or XGBoost?", 0.8, 1.65, 11.8, 2.2, 48, WHITE, bold=True)
    sub = text(s, f"Mango leaf disease classification · {d['total_images']:,} images · {d['num_classes']} classes",
               0.8, 4.05, 11, 0.4, 20, MINT)
    who = text(s, "\n".join(c.authors()), 0.8, 4.65, 11, 0.8, 17, WHITE)
    l1 = link_line(s, "Notebook (GitHub)", "notebook", 0.7, 5.75, 12.5, dark=True, size=13)
    l2 = link_line(s, "Code", "code", 0.7, 6.2, 12.5, dark=True, size=13)
    add_motion(s, [k, t, sub, who, l1, l2])
    notes(s, "Two very different algorithms on one plant dataset. Which does better, and why?")

    # 2 task
    s = new_slide("The task and what was built", "OVERVIEW")
    items = [("RNN + XGBoost", "on a Plants / Fruits dataset: mango leaves"),
             (f"{c.EPOCHS} epochs", "RNN training (minimum asked: 50)"),
             ("Comparison", "Word report and these slides"),
             ("Working app", "live diagnosis in the browser")]
    shapes = [labelled_card(s, 0.6 + i * 3.07, 1.85, 2.9, 1.75, h_, b, head_size=22, body_size=14)
              for i, (h_, b) in enumerate(items)]
    shapes.append(bullet_list(s, [
        f"Result: RNN {c.pct(c.RNN['accuracy'])} and XGBoost {c.pct(c.XGB['accuracy'])} accuracy on {c.TEST_N} unseen images.",
        "KNN and a decision tree were added as extra baselines.",
        f"The full run trains on a laptop CPU in {c.duration(c.T['total'])}.",
    ], 0.6, 4.2, 12, 2.4, size=20))
    add_motion(s, shapes)

    # 3 dataset
    s = new_slide(f"MangoLeafBD: {d['num_classes']} conditions, 500 images each", "DATASET")
    pic = picture(s, c.FIG / "samples.png", 0.6, 1.55, 12.1, 4.9)
    cap = link_line(s, "Source", c.DATASET_URL, 0.5, 6.6, 11.5, size=13)
    add_motion(s, [pic, cap], "push")
    notes(s, "Seven diseases or pest damage types plus healthy leaves.")

    # 4 leakage
    s = new_slide("The same leaf was hiding in train and test", "DATA QUALITY")
    pic = picture(s, c.FIG / "duplicate_pair.png", 0.6, 1.55, 7.2, 3.3)
    big = labelled_card(s, 8.2, 1.6, 4.5, 2.25, f"{a['leaked_test_images_random_split']} of {a['test_size']}",
                        "test images had a twin in training or validation under a random split",
                        fill=FOREST, head_color=MINT, body_color=WHITE, head_size=44, body_size=15)
    fix = bullet_list(s, [
        f"Fix: find twins by keypoint matching, giving {d['photo_groups']:,} photo groups.",
        f"A group stays on one side: {split['train']:,} train, {split['val']} validation, {split['test']} test.",
        "All scores that follow use this grouped split.",
    ], 8.2, 4.1, 4.5, 2.8, size=15)
    audit = grid_table(s, [["Test accuracy", "Random split", "Grouped split"]] + [
        [n.replace(" (BiGRU)", ""), c.pct(a["random_split_accuracy"][n]), c.pct(a["grouped_split_accuracy"][n])]
        for n in ("RNN (BiGRU)", "XGBoost")], 0.6, 5.2, 7.2, [0.34, 0.33, 0.33], row_h=0.45)
    add_motion(s, [pic, big, fix, audit])
    notes(s, c.audit_sentence())

    # 5 pipeline
    s = new_slide("From one photo to a diagnosis", "PIPELINE")
    flow = [("Leaf photo", "resized to 224×224"), ("MobileNetV3", "pretrained, frozen: 7×7×576 map"),
            ("Two inputs", "626-number table and 14-step sequence"), ("Models", "XGBoost: table. RNN: sequence"),
            ("Diagnosis", "class, confidence, field advice")]
    shapes = []
    for i, (head, body) in enumerate(flow):
        shapes.append(labelled_card(s, 0.6 + i * 2.5, 2.0, 2.1, 2.1, head, body, head_size=17, body_size=13))
        if i < len(flow) - 1:
            shapes.append(card(s, 2.74 + i * 2.5, 2.88, 0.32, 0.34, fill=GREEN, border=GREEN, shape=MSO_SHAPE.RIGHT_ARROW))
    shapes.append(bullet_list(s, [
        "The table adds 50 hand-made numbers: colour histograms and statistics, greenness indices, edge and lesion measures.",
        "A pretrained network means a few thousand images are enough and no GPU is needed.",
    ], 0.6, 4.75, 12, 1.8, size=18))
    add_motion(s, shapes)

    # 6 RNN
    s = new_slide("RNN: reading the leaf strip by strip", "MODEL 1")
    label = text(s, "7 rows, then 7 columns = 14 time steps", 0.7, 1.55, 5.4, 0.35, 15, MUTED, bold=True)
    strips = []
    for r in range(7):
        strips.append(card(s, 0.7, 2.1 + r * 0.38, 2.64, 0.33, fill=TINT if r % 2 else MINT, border=GREEN,
                           shape=MSO_SHAPE.RECTANGLE))
    for col in range(7):
        strips.append(card(s, 3.6 + col * 0.38, 2.1, 0.33, 2.64, fill=TINT if col % 2 else MINT, border=GREEN,
                           shape=MSO_SHAPE.RECTANGLE))
    layers = ["Projection 576 → 256", "2-layer bidirectional GRU, 160 each way", "Attention + average pooling",
              "Classifier → 8 classes"]
    boxes = [labelled_card(s, 6.8, 1.55 + i * 0.85, 5.9, 0.7, layer, head_size=16) for i, layer in enumerate(layers)]
    pts = bullet_list(s, [
        "Bidirectional: each strip is understood with what comes before and after it.",
        "Attention: the model weights the steps it reads, and the app displays the weights.",
        f"AdamW, cosine learning rate, dropout 0.35, {c.EPOCHS} epochs with no early stopping.",
    ], 0.6, 5.15, 12, 1.8, size=17)
    add_motion(s, [label, *strips, *boxes, pts])
    notes(s, "An image has no real time order. The strips are treated as a sequence so a recurrent model can be applied. "
          "Attention weights sit on the GRU state at each step, which also carries information from nearby strips.")

    # 7 XGBoost
    s = new_slide("XGBoost: many small trees, each fixing mistakes", "MODEL 2")
    steps = [("Start", "equal chance for all 8"), ("Round 1", "first rough rules"),
             ("Round 2", "fits what is still wrong"), (f"Round {c.XGB['best_params']['best_iteration'] + 1}", f"sum = answer (best of {c.ROUNDS} trained)")]
    shapes = []
    for i, (head, body) in enumerate(steps):
        shapes.append(labelled_card(s, 0.6 + i * 3.1, 1.65, 2.7, 1.3, head, body))
        if i < 3:
            shapes.append(card(s, 3.37 + i * 3.1, 2.13, 0.28, 0.34, fill=GREEN, border=GREEN, shape=MSO_SHAPE.RIGHT_ARROW))
    params = c.XGB["best_params"]
    shapes.append(grid_table(s, [["Setting", "Value"]] + [[k_.replace("_", " "), v] for k_, v in params.items()],
                             0.6, 3.35, 5.2, [0.62, 0.38], row_h=0.4))
    shapes.append(bullet_list(s, [
        "Input: the 626-number table.",
        "3 settings compared on validation, then 5-fold cross-validation.",
        "L1 and L2 penalties plus row and column sampling limit overfitting.",
        "Early stopping watches validation loss.",
    ], 6.4, 3.45, 6.3, 3.2, size=17))
    add_motion(s, shapes)

    # 8 training curves
    s = new_slide(f"Training: {c.EPOCHS} epochs and {c.ROUNDS} boosting rounds", "LEARNING")
    rnn, xgb = c.M["training_curves"]["rnn"], c.M["training_curves"]["xgboost"]
    left = chart(s, XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, [str(i + 1) for i in range(len(rnn["train_loss"]))],
                 [("Train", rnn["train_loss"]), ("Validation", rnn["val_loss"])],
                 0.5, 1.55, 6.15, 4.7, [BLUE, RED], title="RNN loss per epoch", number_format="0.0")
    right = chart(s, XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, [str(i + 1) for i in range(len(xgb["train_mlogloss"]))],
                  [("Train", xgb["train_mlogloss"]), ("Validation", xgb["val_mlogloss"])],
                  6.75, 1.55, 6.15, 4.7, [GREEN, ORANGE], title="XGBoost log loss per round", number_format="0.0")
    cap = text(s, f"RNN weights are kept from epoch {c.RNN_BEST_EPOCH}, where validation loss was lowest.",
               0.6, 6.45, 11, 0.4, 15, MUTED)
    add_motion(s, [left, right, cap])

    # 9 comparison table
    s = new_slide("Head to head on the test set", "RESULTS")
    rows = [["Measure", "RNN (BiGRU)", "XGBoost", "Better"]] + [list(r) for r in c.COMPARISON]
    tbl = grid_table(s, rows, 0.6, 1.55, 12.1, [0.34, 0.25, 0.25, 0.16], row_h=0.41, size=15,
                     highlight=lambda r, col: r > 0 and ((col == 1 and rows[r][3] == "RNN")
                                                         or (col == 2 and rows[r][3] == "XGBoost")))
    verdict = text(s, c.accuracy_verdict(), 0.6, 6.3, 11.4, 0.65, 17, GREEN, bold=True)
    add_motion(s, [tbl, verdict])

    # 10 baselines chart
    s = new_slide("Against simpler baselines", "RESULTS")
    names = list(c.M["models"])
    accuracy = [round(c.M["models"][n]["accuracy"] * 100, 2) for n in names]
    macro = [round(c.M["models"][n]["f1_macro"] * 100, 2) for n in names]
    low = max(0, int(min(accuracy + macro) // 5 * 5 - 5))
    bars = chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, names, [("Accuracy %", accuracy), ("Macro F1 %", macro)],
                 0.6, 1.5, 12.1, 4.8, [GREEN, BLUE], value_range=(low, 102), labels=True, number_format="0.0", size=14)
    cap = text(s, "The axis does not start at zero, so gaps look larger than they are. KNN and the tree are extras.",
               0.6, 6.5, 11, 0.4, 14, MUTED)
    add_motion(s, [bars, cap], "push")

    # 11 confusion
    s = new_slide("Where the mistakes are", "ERROR ANALYSIS")
    short = ["Anth.", "Canker", "Weevil", "Die B.", "Midge", "Healthy", "Mildew", "Sooty"]
    shapes = []
    for i, (name, model) in enumerate((("RNN", c.RNN), ("XGBoost", c.XGB))):
        x = 0.5 + i * 6.25
        shapes.append(text(s, f"{name}: {c.errors(model)} mistake{'' if c.errors(model) == 1 else 's'} (rows actual, columns predicted)",
                           x, 1.55, 6, 0.35, 14, bold=True))
        cm = model["confusion_matrix"]
        rows = [[""] + short] + [[short[r]] + [v or "·" for v in cm[r]] for r in range(8)]
        shapes.append(grid_table(s, rows, x, 2.0, 6.05, [0.152] + [0.106] * 8, row_h=0.43, size=10,
                                 highlight=lambda r, col: r > 0 and col == r))
    parts = []
    for name, model in (("RNN", c.RNN), ("XGBoost", c.XGB)):
        worst = min(c.CLASSES, key=lambda k_: model["per_class"][k_]["f1"])
        parts.append(f"{name}: {worst} (F1 {c.pct(model['per_class'][worst]['f1'])})")
    shapes.append(text(s, "Hardest class.  " + "   ·   ".join(parts), 0.6, 6.35, 11.4, 0.4, 16, MUTED))
    add_motion(s, shapes)

    # 12 time
    s = new_slide(f"Training time on a laptop: {c.duration(c.T['total'])}", "COST")
    stages = [(c.stage_label(k_), round(v / 60, 2)) for k_, v in c.T.items() if k_ != "total"][::-1]
    bars = chart(s, XL_CHART_TYPE.BAR_CLUSTERED, [n for n, _ in stages], [("minutes", [v for _, v in stages])],
                 0.5, 1.45, 8.6, 5.45, [GREEN], legend=False, labels=True, number_format="0.0", size=12)
    hw = labelled_card(s, 9.4, 1.9, 3.35, 3.9, "The machine",
                       f"{c.MACHINE['cpu']}\n{c.MACHINE['threads']} threads · {c.MACHINE['ram_gb']} GB RAM\n"
                       "No GPU used\nBar values are minutes", body_size=14)
    add_motion(s, [bars, hw])

    # 13 application
    s = new_slide("The application: a live diagnosis lab", "SOFTWARE")
    pic = picture(s, c.SHOTS / "diagnosis.png", 0.5, 1.45, 8.7, 5.5)
    pts = bullet_list(s, [
        "Upload or paste any leaf photo.",
        "Four models answer side by side with confidence.",
        "Paint over a lesion and diagnose again.",
        "Greenness and edge views, zoom, leaf measurements.",
        "Disease cause and treatment advice.",
        "Runs offline on a laptop.",
    ], 9.4, 1.7, 3.4, 5.0, size=16)
    add_motion(s, [pic, pts], "push")

    # model graph
    s = new_slide("Watch the models think", "LIVE MODEL GRAPH")
    pic = picture(s, c.SHOTS / "flow.png", 0.9, 1.4, 11.5, 4.5)
    pts = bullet_list(s, [
        "Every diagnosis lights up step by step: photo, features, four models, verdict.",
        "Click any step to see its real numbers; replay it slowly or one step at a time.",
    ], 0.9, 6.05, 11.5, 1.1, size=17)
    add_motion(s, [pic, pts])

    # 14 inside
    s = new_slide("Opening the black box", "EXPLAINABILITY")
    with Image.open(c.SHOTS / "inside.png") as shot:  # split the tall capture so both halves stay readable
        shot.crop((0, 84, shot.width - 18, 862)).save(c.FIG / "inside_models.png")
        shot.crop((0, 862, shot.width - 18, 1428)).save(c.FIG / "inside_heatmap.png")
    pic = picture(s, c.FIG / "inside_models.png", 0.4, 1.45, 6.8, 5.5)
    heat = picture(s, c.FIG / "inside_heatmap.png", 7.4, 1.45, 5.5, 2.7)
    pts = bullet_list(s, [
        "RNN: watch the 14 strips and their attention.",
        "XGBoost: watch confidence change as trees are added.",
        "Heatmap: cover patches to see what a model needs.",
        "Plus training replay, error drill-down and a 3D feature space.",
    ], 7.4, 4.35, 5.4, 2.8, size=16)
    add_motion(s, [pic, heat, pts], "push")

    # 15 code
    s = new_slide("How the code is organised", "SOFTWARE")
    rows = [["File", "Job"],
            ["src/dataset.py, src/dedup.py", "download, check, group duplicates, split"],
            ["src/features.py", "CNN features and 50 hand-made measures"],
            ["src/rnn_model.py", "the BiGRU with attention and its training loop"],
            ["src/train_pipeline.py", "tuning, cross-validation, training, evaluation, timing"],
            ["src/inference.py", "loads the four models; explanations"],
            ["app/main.py", "FastAPI server: predict, occlusion, metrics"],
            ["app/static/", "dashboard and animated model graph (HTML, CSS, JavaScript)"],
            ["tests/", "split, epoch-count and API checks"],
            ["Plant_Disease_ML_Pipeline.ipynb", "the whole training run, with outputs"]]
    tbl = grid_table(s, rows, 0.6, 1.6, 12.1, [0.36, 0.64], row_h=0.48, size=15)
    add_motion(s, [tbl])

    # 16 live demo
    s = new_slide("Live demo", "DEMONSTRATION")
    cmd = labelled_card(s, 0.6, 1.55, 12.1, 1.0, "./run_dashboard.sh   →   http://127.0.0.1:8000",
                        "then press “Guided demo” and use the arrow keys", fill=FOREST,
                        head_color=MINT, body_color=WHITE, head_size=22)
    demo = ["Diagnose an unseen leaf", "Paint over the evidence", "RNN scan", "XGBoost tree by tree",
            "Occlusion heatmap", "Training replay", "Error drill-down"]
    shapes = [cmd]
    for i, step in enumerate(demo):
        x, y = 0.6 + (i % 4) * 3.07, 2.95 + (i // 4) * 1.75
        shapes.append(labelled_card(s, x, y, 2.9, 1.5, str(i + 1), step, head_color=GREEN, body_color=INK,
                                    head_size=30, body_size=15))
    add_motion(s, shapes)

    # 17 limits
    s = new_slide("Limitations and next steps", "HONEST ASSESSMENT")
    left = card(s, 0.6, 1.6, 5.9, 4.9)
    right = card(s, 6.8, 1.6, 5.9, 4.9, fill=TINT, border=TINT)
    lh = text(s, "Limitations", 0.9, 1.85, 5, 0.4, 20, bold=True)
    lb = bullet_list(s, [
        "One dataset with similar backgrounds and lighting.",
        "Not tested on field photos from other orchards.",
        "Always answers with one of 8 classes, even for a non-leaf.",
        "One test split: small gaps between models are not firm.",
        "RNN reads strips, XGBoost reads a table: not a pure algorithm-only comparison.",
    ], 0.9, 2.45, 5.3, 3.8, size=17)
    rh = text(s, "Next steps", 7.1, 1.85, 5, 0.4, 20, bold=True)
    rb = bullet_list(s, [
        "Collect and test local field photos.",
        "Add a “not a mango leaf / unsure” answer.",
        "Fine-tune the CNN instead of freezing it.",
        "Compare with a plain CNN classifier head.",
    ], 7.1, 2.45, 5.3, 3.8, size=17)
    add_motion(s, [left, lh, lb, right, rh, rb])

    # 18 close
    s = new_slide("Conclusion and links", "THANK YOU", dark=True)
    pts = bullet_list(s, [
        c.accuracy_verdict(),
        f"XGBoost: {c.pct(c.XGB['accuracy'])} accuracy, log loss {c.XGB['log_loss']:.4f}, reports which features it used.",
        f"RNN: {c.pct(c.RNN['accuracy'])} accuracy, log loss {c.RNN['log_loss']:.4f}, exposes its attention weights.",
        "Biggest lesson: group duplicate images before splitting.",
    ], 0.6, 1.7, 12, 3.1, size=20, color=WHITE)
    l1 = link_line(s, "Notebook (GitHub)", "notebook", 0.6, 5.05, 12.6, dark=True, size=14)
    l2 = link_line(s, "Code", "code", 0.6, 5.55, 12.6, dark=True, size=14)
    l3 = link_line(s, "Dataset", c.DATASET_URL, 0.6, 6.05, 12.6, dark=True, size=14)
    add_motion(s, [pts, l1, l2, l3])


def main() -> None:
    build()
    names = ", ".join(s["name"] for s in c.LINKS["students"])
    prs.core_properties.title = "RNN vs XGBoost for mango leaf disease classification"
    prs.core_properties.author = prs.core_properties.last_modified_by = names
    prs.save(OUT)
    print(f"Wrote {OUT.name} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
