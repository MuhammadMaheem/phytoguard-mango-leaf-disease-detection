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
    t = text(s, "Which reads a sick leaf better:\nkNN or XGBoost?", 0.8, 1.65, 11.8, 2.2, 48, WHITE, bold=True)
    sub = text(s, f"Mango leaf disease classification · {d['total_images']:,} images · {d['num_classes']} classes",
               0.8, 4.05, 11, 0.4, 20, MINT)
    who = text(s, "\n".join(c.authors()), 0.8, 4.65, 11, 1.0, 17, WHITE)
    l1 = link_line(s, "Kaggle notebook", "kaggle", 0.7, 5.75, 12.5, dark=True, size=13)
    l2 = link_line(s, "Notebook (GitHub)", "notebook", 0.7, 6.15, 12.5, dark=True, size=13)
    l3 = link_line(s, "Code", "code", 0.7, 6.55, 12.5, dark=True, size=13)
    add_motion(s, [k, t, sub, who, l1, l2, l3])
    notes(s, "Introduce the group and the question: we compare two classic algorithms, kNN and XGBoost, "
          "on photographs of mango leaves. The next slides go in order: the problem, the data, the features, "
          "the two models, how we measured them, the results and the app.")

    # 2 problem
    s = new_slide("The problem: tell what is wrong with a leaf from a photo", "1 · THE PROBLEM")
    flow = [("Input", "one photo of a mango leaf"), ("The model", "learned from labelled examples"),
            ("Output", "one of 8 conditions\n(7 problems + healthy)")]
    shapes = []
    for i, (head, body) in enumerate(flow):
        shapes.append(labelled_card(s, 0.6 + i * 4.2, 1.65, 3.5, 1.5, head, body, head_size=20, body_size=15))
        if i < 2:
            shapes.append(card(s, 4.2 + i * 4.2, 2.25, 0.4, 0.38, fill=GREEN, border=GREEN, shape=MSO_SHAPE.RIGHT_ARROW))
    shapes.append(bullet_list(s, [
        "Why it matters: spotting a disease early lets a farmer treat the right problem before it spreads.",
        "Type of problem: supervised, multi-class classification. Supervised: every training photo has its correct label. Classification: the answer is a category, not a number (that would be regression).",
        "How we judge success: the share of leaves the model gets right on photos it has never seen.",
        "The assignment: apply kNN and XGBoost, train kNN for at least 50 epochs, compare them in a report and slides.",
    ], 0.6, 3.6, 12.1, 3.2, size=18))
    add_motion(s, shapes)
    notes(s, "Supervised means we show the computer many photos with known answers, and it learns the pattern. "
          "Classification means the output is one label from a fixed list; regression would predict a number such as leaf area, "
          "and linear regression fits a line to numbers. Logistic regression, despite its name, is also a classification method. "
          "Multi-class means more than two possible answers. kNN and XGBoost can do both regression and classification; here we use them as classifiers. "
          "Success is measured on unseen photos, not on the ones it learned from.")

    # 3 roadmap
    s = new_slide("Our plan, in the order of this talk", "2 · ROADMAP")
    steps = [("1  Data", "8 classes, 4,000 photos"), ("2  Clean split", "no twin leaves across sets"),
             ("3  Features", f"photo → {c.N_FEATURES} numbers"), ("4  Models", "kNN and XGBoost"),
             ("5  Measure", "accuracy, F1, mistakes"), ("6  App", "live diagnosis")]
    shapes = []
    for i, (head, body) in enumerate(steps):
        x, y = 0.6 + (i % 3) * 4.2, 1.7 + (i // 3) * 2.2
        shapes.append(labelled_card(s, x, y, 3.7, 1.7, head, body, head_size=22, body_size=16))
    shapes.append(text(s, "Both models always get exactly the same inputs, so the comparison is fair.",
                       0.6, 6.25, 12, 0.5, 18, GREEN, bold=True))
    add_motion(s, shapes)
    notes(s, "A short map of the talk. The rule that runs through everything: identical data, identical split, identical features for both models.")

    # 4 dataset
    s = new_slide(f"The data: MangoLeafBD, {d['num_classes']} conditions, 500 images each", "3 · DATASET")
    pic = picture(s, c.FIG / "samples.png", 0.6, 1.5, 12.1, 4.6)
    cap = link_line(s, "Source", c.DATASET_URL, 0.5, 6.3, 11.5, size=13)
    facts = text(s, f"{d['total_images']:,} colour photos · balanced classes · average size about "
                 f"{d['avg_width']:.0f}×{d['avg_height']:.0f} pixels · Plants / Fruits category", 0.6, 6.7, 12, 0.4, 14, MUTED)
    add_motion(s, [pic, cap, facts], "push")
    notes(s, "Seven diseases or pest damages plus healthy leaves, 500 photos each, so no class dominates. "
          "To a computer each photo is just a grid of numbers (red, green, blue for every pixel).")

    # 5 leakage problem
    s = new_slide("A hidden problem: the same leaf is in many photos", "4 · DATA QUALITY")
    pic = picture(s, c.FIG / "duplicate_pair.png", 0.6, 1.55, 7.2, 3.3)
    big = labelled_card(s, 8.2, 1.6, 4.5, 2.25, f"{a['leaked_test_images_random_split']} of {a['test_size']}",
                        "test images had a twin in training or validation under a random split",
                        fill=FOREST, head_color=MINT, body_color=WHITE, head_size=44, body_size=15)
    why = bullet_list(s, [
        "Copies, burst shots, zooms and rotations of one leaf are all in the dataset.",
        "If a twin sits in training, the test is no longer a fair exam: the model can just remember it.",
        "This is called data leakage, and it makes scores look better than they are.",
    ], 0.6, 5.1, 7.4, 2.2, size=15)
    audit = grid_table(s, [["Test accuracy", "Random split", "Grouped split"]] + [
        [n, c.pct(a["random_split_accuracy"][n]), c.pct(a["grouped_split_accuracy"][n])]
        for n in ("kNN", "XGBoost")], 8.2, 4.2, 4.5, [0.34, 0.33, 0.33], row_h=0.5, size=14)
    add_motion(s, [pic, big, why, audit])
    notes(s, c.audit_sentence() + " Leakage matters most for kNN, which literally looks up the most similar stored photo.")

    # 6 the fix + split
    s = new_slide("The fix: group the twins, then split", "4 · DATA QUALITY")
    fixes = [("1  Propose", "look-alike photos found by comparing feature numbers"),
             ("2  Verify", "ORB keypoints + RANSAC confirm it is the same leaf (even rotated or zoomed)"),
             ("3  Group", f"{d['photo_groups']:,} photo groups; a group never crosses sets")]
    shapes = []
    for i, (head, body) in enumerate(fixes):
        shapes.append(labelled_card(s, 0.6 + i * 4.1, 1.6, 3.7, 1.6, head, body, head_size=19, body_size=13))
        if i < 2:
            shapes.append(card(s, 4.38 + i * 4.1, 2.25, 0.3, 0.34, fill=GREEN, border=GREEN, shape=MSO_SHAPE.RIGHT_ARROW))
    roles = [(f"Train · {split['train']:,}", "the model learns from these", TINT),
             (f"Validation · {split['val']}", "we compare settings and pick the model", TINT),
             (f"Test · {split['test']}", "the final exam: used once, at the end", FOREST)]
    for i, (head, body, fill) in enumerate(roles):
        dark = fill == FOREST
        shapes.append(labelled_card(s, 0.6 + i * 4.1, 3.7, 3.7, 1.6, head, body, fill=fill,
                                    head_color=MINT if dark else INK, body_color=WHITE if dark else MUTED,
                                    head_size=20, body_size=14))
    shapes.append(text(s, "Stratified: every set keeps the same mix of the 8 classes. Detection is automatic, so a few twins may remain.",
                       0.6, 5.7, 12.1, 0.8, 16, MUTED))
    add_motion(s, shapes)
    notes(s, "Analogy: training is practice, validation is a mock exam used to choose a study plan, the test is the real exam you only sit once.")

    # 7 features
    s = new_slide(f"Features: turning a photo into {c.N_FEATURES} numbers", "5 · FEATURES")
    pic = picture(s, c.FIG / "features_demo.png", 0.5, 1.45, 12.3, 2.9)
    rows = [["Group", "Numbers", "What it tells us"],
            ["Colour (HSV, Lab, RGB)", "47", "yellowing, browning, pale or dark leaf"],
            ["Greenness and spots", "8", "share of dark, white, brown, yellow, green pixels"],
            ["Edges and texture (LBP)", "14", "rough, powdery or sooty surface; outline of lesions"],
            ["Colour layout (3×3 grid)", "27", "where on the leaf the colour is"]]
    tbl = grid_table(s, rows, 0.6, 4.6, 12.1, [0.34, 0.14, 0.52], row_h=0.44, size=14)
    note = text(s, "No neural network: only OpenCV and NumPy. Every number can be explained.", 0.6, 6.95, 12, 0.35, 14, GREEN, bold=True)
    add_motion(s, [pic, tbl, note])
    notes(s, "A model cannot read pictures directly, so we measure the things a plant doctor would look at: colour, spots, edges and texture. "
          "The five panels show four of the measurements on one real leaf.")

    # 8 scaling
    s = new_slide("Before kNN: put every feature on the same scale", "5 · FEATURES")
    left = card(s, 0.6, 1.6, 5.9, 3.6)
    lh = text(s, "Without scaling", 0.9, 1.85, 5, 0.4, 20, bold=True)
    lb = bullet_list(s, ["Feature A (a share) goes 0 to 1.", "Feature B (an edge value) goes 0 to 200.",
                         "Distances are dominated by B; A is ignored."], 0.9, 2.45, 5.3, 2.6, size=17)
    right = card(s, 6.8, 1.6, 5.9, 3.6, fill=TINT, border=TINT)
    rh = text(s, "With standardising", 7.1, 1.85, 5, 0.4, 20, bold=True)
    rb = bullet_list(s, ["value = (value − mean) ÷ spread.", "Every feature now has mean 0 and spread 1.",
                         "All features get a fair say in the distance."], 7.1, 2.45, 5.3, 2.6, size=17)
    ex = text(s, "Example: leaf A has B = 120, leaf C has B = 140. The raw gap is 20. In spread units (spread 40) it is only 0.5.",
              0.6, 5.55, 12.1, 0.9, 17, MUTED)
    add_motion(s, [left, lh, lb, right, rh, rb, ex])
    notes(s, "The scaler is learned on the training set only, then applied to validation and test, so nothing leaks from the exam into the study material. XGBoost does not need scaling.")

    # 9 kNN how
    s = new_slide("kNN: ask the most similar leaves", "6 · MODEL 1")
    pic = picture(s, c.FIG / "knn_toy.png", 0.5, 1.45, 12.3, 3.5)
    steps = [("1. Scale", "same scale for all features"),
             ("2. Find neighbours", f"k closest training leaves ({c.SWEEP['metric']} distance)"),
             ("3. Vote", "the most common class wins")]
    shapes = [pic]
    for i, (head, body) in enumerate(steps):
        shapes.append(labelled_card(s, 0.6 + i * 4.1, 5.2, 3.7, 1.3, head, body, head_size=18, body_size=13))
    shapes.append(text(s, "kNN is “lazy”: fitting only stores the training leaves. All the work happens when a new leaf arrives.",
                       0.6, 6.7, 12.1, 0.5, 14, MUTED))
    add_motion(s, shapes)
    notes(s, "The picture is an illustration with made-up points; the numbers in each title are the votes Healthy / Anthracnose / Sooty Mould. The black star is a new leaf. With k=1 one stray neighbour decides; with a larger k the vote becomes steadier.")

    # 10 kNN settings + no epochs
    s = new_slide("kNN has no epochs: so we ran 50 steps", "6 · MODEL 1")
    left = card(s, 0.6, 1.6, 6.0, 4.1)
    lh = text(s, "Why no epochs?", 0.9, 1.85, 5.4, 0.4, 20, bold=True)
    lb = bullet_list(s, [
        "An epoch is one full pass of training that adjusts a model's weights.",
        "kNN has no weights. Fitting just stores the photos, so there is nothing to repeat.",
        f"To honour “50 epochs” honestly we ran {c.KNN_STEPS} steps: k = 1 to {c.KNN_STEPS}, refitting and scoring at every step.",
    ], 0.9, 2.45, 5.4, 4.0, size=16)
    rows = [["Setting", "Chosen"], ["k (neighbours)", c.BEST_K], ["Voting", c.SWEEP["weights"]],
            ["Distance", c.SWEEP["metric"]], ["Scaling", "standardised"], ["Chosen by", "5-fold grouped CV"]]
    tbl = grid_table(s, rows, 6.9, 1.7, 5.8, [0.5, 0.5], row_h=0.5, size=16)
    why = text(s, (c.knn_k_note().split(". ")[0] + ".") if c.BEST_K == 1 else f"Each answer is a vote among {c.BEST_K} neighbours.",
               6.9, 5.1, 5.8, 1.4, 15, MUTED)
    add_motion(s, [left, lh, lb, tbl, why])
    notes(s, "Say this clearly to the examiner: kNN is not trained by epochs. Each step changes k, a model setting, and we measure the accuracy, which gives a curve like a training curve.")

    # 11 XGBoost how
    s = new_slide("XGBoost: many small trees, each fixing mistakes", "7 · MODEL 2")
    pic = picture(s, c.FIG / "boosting_demo.png", 0.5, 1.5, 7.3, 3.5)
    steps = [("A tree", "a flowchart of yes/no questions about the features"),
             ("Boosting", "add one small tree at a time, each fixing what is still wrong"),
             ("The answer", "sum of all trees → probability for each class")]
    shapes = [pic]
    for i, (head, body) in enumerate(steps):
        shapes.append(labelled_card(s, 8.1, 1.5 + i * 1.2, 4.6, 1.05, head, body, head_size=16, body_size=12))
    shapes.append(bullet_list(s, [
        "The line is real: one test leaf, our trained model. Confidence in the true class grows as trees are added.",
        "Penalties (L1, L2) and sampling of rows and columns stop it from memorising.",
    ], 0.6, 5.35, 12.1, 1.8, size=16))
    add_motion(s, shapes)
    notes(s, "Boosting is a team of weak learners: each small tree is not very smart, but each one corrects the previous team's errors.")

    # 12 XGBoost settings
    s = new_slide("XGBoost: how it was set up", "7 · MODEL 2")
    params = c.XGB["best_params"]
    tbl = grid_table(s, [["Setting", "Value"]] + [[k_.replace("_", " "), v] for k_, v in params.items()],
                     0.6, 1.6, 5.4, [0.62, 0.38], row_h=0.46, size=15)
    pts = bullet_list(s, [
        f"Input: the same {c.N_FEATURES}-number table as kNN.",
        "3 candidate settings compared on the validation set; the best was checked with 5-fold grouped cross-validation.",
        f"Up to {c.M['models']['XGBoost']['best_params']['best_iteration'] + 1 if c.M['models']['XGBoost']['best_params']['best_iteration'] + 1 >= 900 else c.ROUNDS} rounds, "
        "stopping early if validation loss stops improving for 25 rounds.",
        "Learning rate is small, so each tree makes only a small correction.",
    ], 6.4, 1.7, 6.3, 5.0, size=17)
    add_motion(s, [tbl, pts])

    # 13 training curves
    s = new_slide(f"Training: {c.KNN_STEPS} kNN steps and {c.ROUNDS} boosting rounds", "8 · TRAINING")
    knn, xgb = c.SWEEP, c.M["training_curves"]["xgboost"]
    left = chart(s, XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, [str(k_) for k_ in knn["k"]],
                 [("Cross-validation", [round(v * 100, 2) for v in knn["cv_acc"]]),
                  ("Validation", [round(v * 100, 2) for v in knn["val_acc"]])],
                 0.5, 1.55, 6.15, 4.7, [ORANGE, BLUE], title="kNN accuracy (%) at each step k", number_format="0")
    right = chart(s, XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, [str(i + 1) for i in range(len(xgb["train_mlogloss"]))],
                  [("Train", xgb["train_mlogloss"]), ("Validation", xgb["val_mlogloss"])],
                  6.75, 1.55, 6.15, 4.7, [GREEN, BLUE], title="XGBoost log loss per round", number_format="0.0")
    cap = text(s, f"Left: each step is one value of k; chosen k = {c.BEST_K} (best cross-validation accuracy). "
               "Right: loss falls as trees are added (lower is better).", 0.6, 6.45, 12, 0.6, 15, MUTED)
    add_motion(s, [left, right, cap])
    notes(s, "Left: kNN accuracy at each step. Here it falls as k grows. Right: XGBoost's error shrinks quickly then flattens.")

    # 14 how we measure
    s = new_slide("How we measure: beyond “percent correct”", "9 · EVALUATION")
    pic = picture(s, c.FIG / "metrics_demo.png", 0.5, 1.5, 5.9, 3.6)
    defs = bullet_list(s, [
        "Accuracy: share of all leaves classified correctly.",
        "Precision: when it says “Anthracnose”, how often is it right?",
        "Recall: of the real Anthracnose leaves, how many did it find?",
        "F1: one number balancing precision and recall; macro F1 averages the 8 classes equally.",
        "Confusion matrix: a table of what was predicted against what is true.",
        "Log loss and ROC-AUC: how good the probabilities are, not just the final answer.",
    ], 6.6, 1.5, 6.2, 5.0, size=15, gap=8)
    cap = text(s, "Illustration with two classes; our real matrices have 8.", 0.6, 5.3, 5.8, 0.4, 13, MUTED)
    add_motion(s, [pic, defs, cap])
    notes(s, "Accuracy alone can hide problems when classes differ in size; here classes are balanced, so accuracy and macro F1 agree closely. Always report mistakes too.")

    # 15 comparison table
    s = new_slide("Head to head on the test set", "10 · RESULTS")
    rows = [["Measure", "kNN", "XGBoost", "Better"]] + [list(r) for r in c.COMPARISON]
    tbl = grid_table(s, rows, 0.6, 1.55, 12.1, [0.34, 0.25, 0.25, 0.16], row_h=0.41, size=15,
                     highlight=lambda r, col: r > 0 and ((col == 1 and rows[r][3] == "kNN")
                                                         or (col == 2 and rows[r][3] == "XGBoost")))
    verdict = text(s, c.accuracy_verdict(), 0.6, 6.3, 11.4, 0.65, 17, GREEN, bold=True)
    add_motion(s, [tbl, verdict])
    notes(s, "Both are near 98 percent. A difference of a couple of images on one test set is not a firm win. " + c.knn_k_note())

    # 16 per-class F1
    s = new_slide("Per-class F1 score", "10 · RESULTS")
    f1_knn = [round(c.KNN["per_class"][k_]["f1"] * 100, 2) for k_ in c.CLASSES]
    f1_xgb = [round(c.XGB["per_class"][k_]["f1"] * 100, 2) for k_ in c.CLASSES]
    low = max(0, int(min(f1_knn + f1_xgb) // 5 * 5 - 5))
    bars = chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, c.CLASSES, [("kNN", f1_knn), ("XGBoost", f1_xgb)],
                 0.6, 1.5, 12.1, 4.8, [ORANGE, GREEN], value_range=(low, 102), labels=True, number_format="0.0", size=13)
    cap = text(s, "The axis does not start at zero, so gaps look larger than they are.", 0.6, 6.5, 11, 0.4, 14, MUTED)
    add_motion(s, [bars, cap], "push")

    # 17 confusion
    s = new_slide("Where the mistakes are", "10 · RESULTS")
    short = ["Anth.", "Canker", "Weevil", "Die B.", "Midge", "Healthy", "Mildew", "Sooty"]
    shapes = []
    for i, (name, model) in enumerate((("kNN", c.KNN), ("XGBoost", c.XGB))):
        x = 0.5 + i * 6.25
        shapes.append(text(s, f"{name}: {c.errors(model)} mistake{'' if c.errors(model) == 1 else 's'} (rows actual, columns predicted)",
                           x, 1.55, 6, 0.35, 14, bold=True))
        cm = model["confusion_matrix"]
        rows = [[""] + short] + [[short[r]] + [v or "·" for v in cm[r]] for r in range(8)]
        shapes.append(grid_table(s, rows, x, 2.0, 6.05, [0.152] + [0.106] * 8, row_h=0.43, size=10,
                                 highlight=lambda r, col: r > 0 and col == r))
    parts = []
    for name, model in (("kNN", c.KNN), ("XGBoost", c.XGB)):
        worst = min(c.CLASSES, key=lambda k_: model["per_class"][k_]["f1"])
        parts.append(f"{name}: {worst} (F1 {c.pct(model['per_class'][worst]['f1'])})")
    shapes.append(text(s, "Hardest class.  " + "   ·   ".join(parts), 0.6, 6.35, 11.4, 0.4, 16, MUTED))
    add_motion(s, shapes)
    notes(s, "The diagonal (highlighted) is correct answers. Anything off the diagonal is a mistake: the row is the true class, the column is what the model said.")

    # 18 what we learned
    s = new_slide("What the results teach us", "10 · RESULTS")
    shares = sorted(c.M["feature_importance"]["group_share_pct"].items(), key=lambda kv: -kv[1])
    bars = chart(s, XL_CHART_TYPE.BAR_CLUSTERED, [g for g, _ in shares][::-1], [("share %", [v for _, v in shares][::-1])],
                 0.5, 1.5, 6.4, 4.6, [GREEN], legend=False, labels=True, number_format="0", title="XGBoost: which feature groups it relied on (% of gain)", size=12)
    pts = bullet_list(s, [
        "Colour carries most of the signal for XGBoost; texture and layout add the rest.",
        (f"kNN did best with k = {c.BEST_K}: " + ("the closest single leaf decides, which suggests photos of one class look alike (background, light)."
                                               if c.BEST_K == 1 else "a small vote works best.")),
        f"Leakage was real: the same models score {c.pct(a['random_split_accuracy']['kNN'])} / {c.pct(a['random_split_accuracy']['XGBoost'])} on a random split.",
        "Hand-made features were enough for this dataset; no neural network was needed.",
    ], 7.1, 1.55, 5.7, 5.2, size=16, gap=9)
    add_motion(s, [bars, pts])
    notes(s, "Feature importance is XGBoost's own measure of how much each feature group helped reduce error. It describes this model, not a law of nature.")

    # 19 time
    s = new_slide(f"Training time on a laptop: {c.duration(c.T['total'])}", "11 · COST")
    stages = [(c.stage_label(k_), round(v / 60, 2)) for k_, v in c.T.items() if k_ != "total"][::-1]
    bars = chart(s, XL_CHART_TYPE.BAR_CLUSTERED, [n for n, _ in stages], [("minutes", [v for _, v in stages])],
                 0.5, 1.45, 8.6, 5.45, [GREEN], legend=False, labels=True, number_format="0.0", size=12)
    hw = labelled_card(s, 9.4, 1.9, 3.35, 3.9, "The machine",
                       f"{c.MACHINE['cpu']}\n{c.MACHINE['threads']} threads · {c.MACHINE['ram_gb']} GB RAM\n"
                       "No GPU used\nBar values are minutes", body_size=14)
    add_motion(s, [bars, hw])

    # 20 how a photo flows through the app
    s = new_slide("The application: what happens to one photo", "12 · SOFTWARE")
    flow = [("Upload", "photo sent to the FastAPI server"), ("Features", f"the same {c.N_FEATURES} numbers are computed"),
            ("Both models", "XGBoost and kNN each answer"), ("Explain", "kNN neighbours, XGBoost rounds, heatmap"),
            ("Verdict", "class, confidence, advice")]
    shapes = []
    for i, (head, body) in enumerate(flow):
        shapes.append(labelled_card(s, 0.5 + i * 2.5, 1.7, 2.15, 1.7, head, body, head_size=17, body_size=12))
        if i < len(flow) - 1:
            shapes.append(card(s, 2.68 + i * 2.5, 2.4, 0.3, 0.32, fill=GREEN, border=GREEN, shape=MSO_SHAPE.RIGHT_ARROW))
    shapes.append(bullet_list(s, [
        "The same feature code runs in training and in the app, so what the model saw in training matches what it sees live.",
        "The “best model” shown first was chosen on the validation set, never on the test set.",
        "It runs offline on a laptop; each photo takes about a second.",
    ], 0.6, 4.0, 12.1, 3.0, size=18))
    add_motion(s, shapes)

    # 21 app screenshot
    s = new_slide("The live diagnosis screen", "12 · SOFTWARE")
    pic = picture(s, c.SHOTS / "diagnosis.png", 0.5, 1.45, 8.7, 5.5)
    pts = bullet_list(s, [
        "Upload or paste any leaf photo.",
        "Both models answer side by side with confidence.",
        "Paint over a lesion and diagnose again.",
        "Greenness and edge views, zoom, leaf measurements.",
        "Disease cause and treatment advice.",
    ], 9.4, 1.7, 3.4, 5.0, size=16)
    add_motion(s, [pic, pts], "push")

    # 22 model graph
    s = new_slide("Watch the models think", "12 · SOFTWARE")
    pic = picture(s, c.SHOTS / "flow.png", 0.9, 1.4, 11.5, 4.5)
    pts = bullet_list(s, [
        "Every diagnosis lights up step by step: photo, features, two models, verdict.",
        "Click any step to see its real numbers; replay it slowly or one step at a time.",
    ], 0.9, 6.05, 11.5, 1.1, size=17)
    add_motion(s, [pic, pts])

    # 23 inside
    s = new_slide("Opening the black box", "12 · SOFTWARE")
    pic = picture(s, c.SHOTS / "inside_models.png", 0.4, 1.45, 8.2, 3.5)
    heat = picture(s, c.SHOTS / "inside_heatmap.png", 0.4, 5.05, 5.0, 2.2)
    pts = bullet_list(s, [
        "kNN: see the neighbours that decided the answer.",
        "XGBoost: watch confidence change as trees are added.",
        "Heatmap: cover patches to see what a model needs.",
        "Plus training replay, error drill-down and a 3D feature space.",
    ], 8.9, 1.6, 4.0, 5.4, size=16)
    add_motion(s, [pic, heat, pts], "push")

    # 24 code
    s = new_slide("How the code is organised", "13 · CODE")
    rows = [["File", "Job"],
            ["src/dataset.py, src/dedup.py", "download, check, group duplicates, split"],
            ["src/features.py", f"the {c.N_FEATURES} hand-made colour and texture measures"],
            ["src/train_pipeline.py", "tuning, cross-validation, the kNN 50 steps, XGBoost, evaluation, timing"],
            ["src/inference.py", "loads both models; explanations"],
            ["app/main.py", "FastAPI server: predict, occlusion, metrics"],
            ["app/static/", "dashboard and animated model graph (HTML, CSS, JavaScript)"],
            ["tests/", "split, 50-step, no-neural-network and API checks"],
            ["Plant_Disease_ML_Pipeline.ipynb", "the whole training run, with outputs"]]
    tbl = grid_table(s, rows, 0.6, 1.6, 12.1, [0.36, 0.64], row_h=0.5, size=15)
    add_motion(s, [tbl])

    # 25 live demo
    s = new_slide("Live demo", "14 · DEMONSTRATION")
    cmd = labelled_card(s, 0.6, 1.55, 12.1, 1.0, "./run_dashboard.sh   →   http://127.0.0.1:8000",
                        "then press “Guided demo” and use the arrow keys", fill=FOREST,
                        head_color=MINT, body_color=WHITE, head_size=22)
    demo = ["Diagnose an unseen leaf", "Paint over the evidence", "kNN neighbour vote", "XGBoost tree by tree",
            "Occlusion heatmap", "Training replay", "Error drill-down"]
    shapes = [cmd]
    for i, step in enumerate(demo):
        x, y = 0.6 + (i % 4) * 3.07, 2.95 + (i // 4) * 1.75
        shapes.append(labelled_card(s, x, y, 2.9, 1.5, str(i + 1), step, head_color=GREEN, body_color=INK,
                                    head_size=30, body_size=15))
    add_motion(s, shapes)

    # 26 limits
    s = new_slide("Limitations and next steps", "15 · HONEST ASSESSMENT")
    left = card(s, 0.6, 1.6, 5.9, 4.9)
    right = card(s, 6.8, 1.6, 5.9, 4.9, fill=TINT, border=TINT)
    lh = text(s, "Limitations", 0.9, 1.85, 5, 0.4, 20, bold=True)
    lb = bullet_list(s, [
        "One dataset with similar backgrounds and lighting.",
        "Not tested on field photos from other orchards.",
        "Always answers with one of 8 classes, even for a non-leaf.",
        "One test split: small gaps between models are not firm.",
        "Hand-made colour features can shift with lighting and camera.",
    ], 0.9, 2.45, 5.3, 3.8, size=17)
    rh = text(s, "Next steps", 7.1, 1.85, 5, 0.4, 20, bold=True)
    rb = bullet_list(s, [
        "Collect and test local field photos.",
        "Add a “not a mango leaf / unsure” answer.",
        "Add shape and vein features.",
        "Compare with a neural network later in the course.",
    ], 7.1, 2.45, 5.3, 3.8, size=17)
    add_motion(s, [left, lh, lb, right, rh, rb])

    # 27 close
    s = new_slide("Conclusion and links", "THANK YOU", dark=True)
    pts = bullet_list(s, [
        c.accuracy_verdict(),
        f"XGBoost: {c.pct(c.XGB['accuracy'])} accuracy, log loss {c.XGB['log_loss']:.4f}, reports which features it used.",
        f"kNN: {c.pct(c.KNN['accuracy'])} accuracy, log loss {c.KNN['log_loss']:.4f}, no training, but it must keep every training leaf.",
        "Biggest lesson: group duplicate images before splitting.",
    ], 0.6, 1.7, 12, 3.1, size=20, color=WHITE)
    l0 = link_line(s, "Kaggle notebook", "kaggle", 0.6, 4.85, 12.6, dark=True, size=14)
    l1 = link_line(s, "Notebook (GitHub)", "notebook", 0.6, 5.3, 12.6, dark=True, size=14)
    l2 = link_line(s, "Code", "code", 0.6, 5.75, 12.6, dark=True, size=14)
    l3 = link_line(s, "Dataset", c.DATASET_URL, 0.6, 6.2, 12.6, dark=True, size=14)
    add_motion(s, [pts, l0, l1, l2, l3])


def main() -> None:
    build()
    names = ", ".join(s["name"] for s in c.LINKS["students"])
    prs.core_properties.title = "kNN vs XGBoost for mango leaf disease classification"
    prs.core_properties.author = prs.core_properties.last_modified_by = names
    prs.save(OUT)
    print(f"Wrote {OUT.name} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
