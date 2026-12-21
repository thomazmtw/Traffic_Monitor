from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.chart.data import ChartData
from pptx.enum.chart import XL_CHART_TYPE
import os


BASE = r"D:\Main (2)"
OUT = os.path.join(BASE, "Team_2_Project_Review_Presentation.pptx")

NAVY = RGBColor(16, 37, 65)
BLUE = RGBColor(42, 111, 151)
TEAL = RGBColor(42, 157, 143)
ORANGE = RGBColor(231, 111, 81)
LIGHT = RGBColor(242, 246, 251)
WHITE = RGBColor(255, 255, 255)
DARK = RGBColor(35, 48, 62)
GRAY = RGBColor(105, 116, 126)
GREEN = RGBColor(88, 179, 123)


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)


def add_bg(slide, color=WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title, section=None):
    add_bg(slide)
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.12))
    shape.fill.solid()
    shape.fill.fore_color.rgb = TEAL
    shape.line.fill.background()

    box = slide.shapes.add_textbox(Inches(0.65), Inches(0.42), Inches(11.8), Inches(0.58))
    tf = box.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Aptos Display"
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = NAVY

    if section:
        s = slide.shapes.add_textbox(Inches(11.55), Inches(0.48), Inches(1.2), Inches(0.32))
        p = s.text_frame.paragraphs[0]
        p.text = section.upper()
        p.font.name = "Aptos"
        p.font.size = Pt(9)
        p.font.bold = True
        p.font.color.rgb = TEAL
        p.alignment = PP_ALIGN.RIGHT


def add_footer(slide, number):
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(7.12), Inches(12.03), Inches(0.012))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(220, 227, 234)
    line.line.fill.background()
    box = slide.shapes.add_textbox(Inches(12.2), Inches(7.16), Inches(0.45), Inches(0.20))
    p = box.text_frame.paragraphs[0]
    p.text = str(number)
    p.font.name = "Aptos"
    p.font.size = Pt(8)
    p.font.color.rgb = GRAY
    p.alignment = PP_ALIGN.RIGHT


def add_text(slide, text, x, y, w, h, size=18, color=DARK, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.name = "Aptos"
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.alignment = align
    return box


def add_bullet_list(slide, items, x, y, w, h, size=17, color=DARK):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.name = "Aptos"
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.space_after = Pt(10)
        p.text = "• " + item


def add_card(slide, x, y, w, h, title, body, accent=TEAL, title_size=18, body_size=13):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = RGBColor(220, 227, 234)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.08), Inches(h))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    add_text(slide, title, x + 0.28, y + 0.22, w - 0.50, 0.42, title_size, NAVY, True)
    add_text(slide, body, x + 0.28, y + 0.78, w - 0.50, h - 0.95, body_size, DARK)


def add_metric(slide, x, y, w, value, label, color=TEAL):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(1.35))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = RGBColor(220, 227, 234)
    add_text(slide, value, x + 0.15, y + 0.18, w - 0.30, 0.55, 30, color, True, PP_ALIGN.CENTER)
    add_text(slide, label, x + 0.12, y + 0.83, w - 0.24, 0.28, 12, GRAY, False, PP_ALIGN.CENTER)


# 1 - Title
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, NAVY)

accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.16), Inches(7.5))
accent.fill.solid()
accent.fill.fore_color.rgb = TEAL
accent.line.fill.background()

add_text(slide, "REAL-TIME IoT INTRUSION DETECTION", 0.85, 1.35, 10.9, 0.55, 18, RGBColor(130, 205, 194), True)
add_text(slide, "RT-IoT2022\nNetwork Traffic Monitor", 0.85, 1.95, 9.8, 1.55, 34, WHITE, True)
add_text(slide, "Team 2  |  Data Science & Analytics Main Project", 0.85, 4.05, 8.5, 0.42, 16, RGBColor(211, 222, 233))

tag = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, 9.15, 5.05, 2.95, 1.15)
tag.fill.solid()
tag.fill.fore_color.rgb = RGBColor(24, 54, 88)
tag.line.color.rgb = RGBColor(55, 99, 132)
add_text(slide, "PROJECT REVIEW", 9.35, 5.28, 2.55, 0.30, 14, WHITE, True, PP_ALIGN.CENTER)
add_text(slide, "Tomorrow", 9.35, 5.70, 2.55, 0.25, 12, RGBColor(130, 205, 194), False, PP_ALIGN.CENTER)


# 2 - Agenda
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_header(slide, "Project at a Glance", "Overview")
add_metric(slide, 0.65, 1.55, 2.7, "123,117", "Raw network flows")
add_metric(slide, 3.55, 1.55, 2.7, "12", "Traffic classes")
add_metric(slide, 6.45, 1.55, 2.7, "6", "Selected features")
add_metric(slide, 9.35, 1.55, 2.7, "99.45%", "12-class accuracy")

add_card(slide, 0.65, 3.35, 3.75, 2.55, "Objective", "Detect normal IoT activity and nine attack types at the network-flow level.", TEAL)
add_card(slide, 4.55, 3.35, 3.75, 2.55, "Approach", "Clean and preprocess data, reduce dimensionality, compare classifiers, and deploy an interactive dashboard.", BLUE)
add_card(slide, 8.45, 3.35, 3.75, 2.55, "Outcome", "A lightweight, 99.45%-accurate multi-class model with single-flow and batch-prediction support.", ORANGE)
add_footer(slide, 2)


# 3 - Problem
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_header(slide, "Why This Matters", "Problem")

add_card(slide, 0.65, 1.38, 3.75, 4.85, "Industry challenge", "IoT growth expands the attack surface across homes, healthcare, industry and smart cities.", ORANGE)
add_card(slide, 4.78, 1.38, 3.75, 4.85, "Technical challenge", "High-dimensional traffic logs, severe class imbalance and constrained edge resources.", BLUE)
add_card(slide, 8.91, 1.38, 3.75, 4.85, "Proposed response", "Network-level anomaly detection using a compact six-feature, imbalance-aware classifier.", TEAL)

add_text(slide, "Target: make detection fast enough for gateway/edge use while retaining high rare-class recall.", 0.65, 6.55, 11.90, 0.35, 14, GRAY, True, PP_ALIGN.CENTER)
add_footer(slide, 3)


# 4 - Dataset
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_header(slide, "Dataset & Class Distribution", "Data")

slide.shapes.add_picture(os.path.join(BASE, "outputs", "eda", "plots", "01_class_distribution.png"), Inches(0.55), Inches(1.25), width=Inches(7.25), height=Inches(4.95))

add_card(slide, 8.05, 1.35, 4.25, 1.20, "Dataset", "RT-IoT2022 — UCI 942 | Zeek + Flowmeter", TEAL, 15, 12)
add_card(slide, 8.05, 2.75, 4.25, 1.20, "Cleaned sample", "117,922 unique flows after cleaning and duplicate removal", BLUE, 15, 12)
add_card(slide, 8.05, 4.15, 4.25, 1.20, "Imbalance", "DOS_SYN_Hping dominates; SSH brute-force and FIN scan are rare", ORANGE, 15, 12)
add_card(slide, 8.05, 5.55, 4.25, 0.88, "Split", "94,337 train | 23,585 test (80/20)", NAVY, 15, 12)
add_footer(slide, 4)


# 5 - Pipeline
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_header(slide, "End-to-End Pipeline", "Method")

steps = [
    ("1", "Ingest", "RT-IoT2022 CSV"),
    ("2", "Clean", "Drop index, nulls and duplicates"),
    ("3", "Select", "Keep 6 numeric predictors"),
    ("4", "Split", "Stratified 80/20"),
    ("5", "Model", "Compare 4 classifiers"),
    ("6", "Deploy", "Streamlit application"),
]

for i, (num, title, body) in enumerate(steps):
    x = 0.55 + i * 2.12
    circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(1.55), Inches(0.58), Inches(0.58))
    circle.fill.solid()
    circle.fill.fore_color.rgb = TEAL if i in (0, 5) else BLUE
    circle.line.fill.background()
    add_text(slide, num, x, 1.68, 0.58, 0.23, 12, WHITE, True, PP_ALIGN.CENTER)

    add_text(slide, title, x - 0.02, 2.35, 1.65, 0.32, 16, NAVY, True)
    add_text(slide, body, x - 0.02, 2.82, 1.72, 1.05, 12, DARK)

    if i < 5:
        line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.72), Inches(1.82), Inches(1.32), Inches(0.04))
        line.fill.solid()
        line.fill.fore_color.rgb = RGBColor(190, 205, 216)
        line.line.fill.background()

add_card(slide, 0.65, 4.35, 12.05, 1.75, "Design principle", "Use only interpretable, low-cost flow features so the model can run in a lightweight dashboard or future edge gateway.", TEAL, 18, 15)
add_footer(slide, 5)


# 6 - Features
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_header(slide, "Six Features Chosen for Fast Inference", "Features")

features = [
    ("Payload avg", "flow_pkts_payload.avg", "Average packet payload"),
    ("Destination port", "id.resp_p", "Service/target port"),
    ("TCP window", "fwd_init_window_size", "Initial sender window"),
    ("Packet rate", "flow_pkts_per_sec", "Flow speed"),
    ("PSH flags", "fwd_PSH_flag_count", "Data-push activity"),
    ("Duration", "flow_duration", "Connection length"),
]

for i, (name, code, desc) in enumerate(features):
    col = i % 3
    row = i // 3
    x = 0.65 + col * 4.10
    y = 1.35 + row * 2.25
    add_card(slide, x, y, 3.75, 1.72, name, f"{desc}\n\n{code}", [TEAL, BLUE, ORANGE][col], 15, 11)

add_text(slide, "Selected from 83 network attributes; retained features have low pairwise redundancy.", 0.65, 6.15, 11.8, 0.38, 14, GRAY, True, PP_ALIGN.CENTER)
add_footer(slide, 6)


# 7 - Model Comparison
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_header(slide, "Model Comparison", "Results")

chart_data = ChartData()
chart_data.categories = ["HistGradient", "ExtraTrees", "RandomForest", "Logistic"]
chart_data.add_series("Accuracy", (99.45, 99.53, 99.50, 83.22))
chart_data.add_series("Macro F1", (97.41, 97.13, 96.67, 62.14))

chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.65), Inches(1.35), Inches(7.6), Inches(4.95), chart_data).chart
chart.has_legend = True
chart.legend.position = 2
chart.legend.include_in_layout = False
chart.value_axis.minimum_scale = 50
chart.value_axis.maximum_scale = 100
chart.value_axis.major_unit = 10
chart.category_axis.tick_labels.font.size = Pt(11)
chart.value_axis.tick_labels.font.size = Pt(10)

series = chart.series
series[0].format.fill.solid()
series[0].format.fill.fore_color.rgb = TEAL
series[1].format.fill.solid()
series[1].format.fill.fore_color.rgb = BLUE

add_card(slide, 8.55, 1.35, 3.75, 1.65, "Winning model", "HistGradientBoosting\nBalanced class weights", TEAL, 16, 15)
add_card(slide, 8.55, 3.25, 3.75, 1.65, "Selection basis", "Best macro F1 among the tested models: 97.41%", BLUE, 16, 14)
add_card(slide, 8.55, 5.15, 3.75, 1.20, "Trade-off", "ExtraTrees was slightly more accurate; HGB delivered the stronger balanced score.", ORANGE, 15, 12)
add_footer(slide, 7)


# 8 - Final Metrics
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_header(slide, "Final Model Performance", "Results")

add_metric(slide, 0.65, 1.45, 3.85, "99.45%", "12-class accuracy")
add_metric(slide, 4.75, 1.45, 3.85, "97.41%", "12-class macro F1")
add_metric(slide, 8.85, 1.45, 3.85, "99.63%", "Normal vs attack accuracy")

add_card(slide, 0.65, 3.35, 3.85, 2.45, "Strength", "Excellent overall accuracy and near-perfect binary normal/attack separation.", TEAL)
add_card(slide, 4.75, 3.35, 3.85, 2.45, "Balance", "Macro F1 confirms attention to minority attack classes—not just majority traffic.", BLUE)
add_card(slide, 8.85, 3.35, 3.85, 2.45, "Efficiency", "Only six features are used at inference, keeping the model lightweight.", ORANGE)
add_footer(slide, 8)


# 9 - Confusion matrix
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_header(slide, "Confusion Matrix", "Evaluation")

slide.shapes.add_picture(os.path.join(BASE, "outputs", "confusion_matrix.png"), Inches(0.45), Inches(1.20), width=Inches(8.35), height=Inches(5.75))

add_card(slide, 9.05, 1.35, 3.25, 1.55, "Test set", "23,585 unseen flows", TEAL, 16, 15)
add_card(slide, 9.05, 3.15, 3.25, 1.55, "Major trend", "Strong diagonal: most normal and attack classes predicted correctly.", BLUE, 16, 13)
add_card(slide, 9.05, 4.95, 3.25, 1.55, "Review focus", "Inspect rare SSH, FIN-scan and Slowloris cases for remaining false negatives.", ORANGE, 16, 13)
add_footer(slide, 9)


# 10 - Dashboard
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_header(slide, "Streamlit Web Application", "Demo")

add_card(slide, 0.65, 1.35, 3.45, 4.85, "Three user modes", "1. Single flow prediction\n\n2. Batch CSV upload\n\n3. EDA and model insights", TEAL)

add_card(slide, 4.35, 1.35, 4.05, 2.18, "Single-flow demo", "Six numeric inputs with sample presets; output includes predicted class and confidence.", BLUE)
add_card(slide, 4.35, 3.78, 4.05, 2.42, "Batch processing", "Upload a CSV, generate predictions for every flow, and download results.", ORANGE)

add_card(slide, 8.65, 1.35, 3.65, 2.18, "Insights view", "Accuracy cards, confusion matrix and EDA plots.", NAVY)
add_card(slide, 8.65, 3.78, 3.65, 2.42, "Run the demo", "streamlit run app.py", TEAL)

add_footer(slide, 10)


# 11 - Limitations
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_header(slide, "Limitations & Risk Mitigation", "Review")

add_card(slide, 0.65, 1.35, 3.75, 4.75, "Class imbalance", "Rare attack labels have fewer examples.\n\nMitigation: balanced class weights and macro-F1 evaluation.", ORANGE)
add_card(slide, 4.78, 1.35, 3.75, 4.75, "Dataset shift", "Real networks can differ from RT-IoT2022.\n\nMitigation: versioned retraining with live gateway data.", BLUE)
add_card(slide, 8.91, 1.35, 3.75, 4.75, "Deployment validation", "Offline test accuracy is not proof of real-time readiness.\n\nMitigation: latency benchmarks and controlled pilot.", TEAL)

add_text(slide, "Success criterion: preserve accuracy while keeping prediction latency low and false positives manageable.", 0.65, 6.55, 12.0, 0.35, 14, GRAY, True, PP_ALIGN.CENTER)
add_footer(slide, 11)


# 12 - Next Steps
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_header(slide, "Conclusion & Next Steps", "Closing")

add_card(slide, 0.65, 1.35, 12.05, 1.45, "Delivered", "A complete, lightweight intrusion-detection pipeline and interactive Streamlit application.", TEAL, 18, 16)

add_card(slide, 0.65, 3.05, 3.75, 2.55, "Now", "Document per-class behavior and validate the demo workflow.", BLUE)
add_card(slide, 4.78, 3.05, 3.75, 2.55, "Next", "Benchmark latency, add SHAP explanations and test on unseen traffic.", ORANGE)
add_card(slide, 8.91, 3.05, 3.75, 2.55, "Future", "Edge deployment, continuous retraining and live packet-flow ingestion.", TEAL)

add_text(slide, "Thank You  |  Questions & Discussion", 0.65, 6.30, 12.05, 0.48, 22, NAVY, True, PP_ALIGN.CENTER)
add_footer(slide, 12)


prs.save(OUT)
print(OUT)
