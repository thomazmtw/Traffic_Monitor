"""
Streamlit Web App: Real-Time IoT Intrusion Detection & Traffic Monitor
Team 2 — Data Science & Analytics (DSA) Main Project
Run with: streamlit run app.py
"""

import os
import joblib
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------------------
# 1. PAGE CONFIG & PROFESSIONAL SOC DASHBOARD STYLING
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Traffic Monitor | IoT Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Page canvas and clean spacing */
    .stApp {
        background-color: #f4f7fb;
    }
    section.main > div.block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
    section[data-testid="stSidebar"] * {
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #ffffff;
    }
    .sidebar-card {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.85rem;
    }
    .sidebar-kicker {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #5eead4 !important;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f4c5c 100%);
        color: #ffffff;
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin: 0 0 0.9rem 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.11);
        border: 1px solid rgba(255, 255, 255, 0.18);
        color: #f8fafc;
        padding: 0.24rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* KPI Strip Cards */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #0f766e;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.8rem;
    }
    .kpi-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.2rem;
    }

    /* Styled Panel Cards */
    .panel-header {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.15rem;
    }
    .panel-sub {
        font-size: 0.85rem;
        color: #64748b;
        margin-bottom: 0.75rem;
    }

    /* Verdict Result Cards */
    .verdict-card {
        border-radius: 14px;
        padding: 1.4rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
    }
    .verdict-normal {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border: 1.5px solid #10b981;
        color: #064e3b;
    }
    .verdict-attack {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border: 1.5px solid #ef4444;
        color: #7f1d1d;
    }
    .verdict-idle {
        background: #ffffff;
        border: 1.5px dashed #cbd5e1;
        color: #334155;
        text-align: center;
        padding: 2rem 1.5rem;
    }
    .verdict-badge {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .badge-normal { background: #10b981; color: #ffffff; }
    .badge-attack { background: #ef4444; color: #ffffff; }
    .verdict-class {
        font-size: 1.7rem;
        font-weight: 800;
        margin: 0.15rem 0 0.35rem 0;
    }

    /* Styled tabs */
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.94rem;
        padding: 0.6rem 1.1rem;
    }

    /* Form submit button polish */
    div[data-testid="stFormSubmitButton"] button {
        background: linear-gradient(135deg, #0f766e 0%, #0d9488 100%);
        color: #ffffff;
        border: none;
        font-weight: 700;
        min-height: 2.9rem;
        border-radius: 10px;
    }
    div[data-testid="stFormSubmitButton"] button:hover {
        background: linear-gradient(135deg, #115e59 0%, #0f766e 100%);
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# 2. LOAD MODEL BUNDLE & PROJECT ARTIFACTS
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "iot_ids_model.joblib")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "eda", "plots")
EDA_CLASS_CSV = os.path.join(BASE_DIR, "outputs", "eda", "tables", "class_summary.csv")
CM_PATH = os.path.join(BASE_DIR, "outputs", "confusion_matrix.png")
COMP_CSV_PATH = os.path.join(BASE_DIR, "outputs", "model_comparison.csv")
COMP_IMG_PATH = os.path.join(BASE_DIR, "outputs", "model_comparison.png")
TUNING_CSV_PATH = os.path.join(BASE_DIR, "outputs", "tuning_results.csv")
TEST_CSV_PATH = os.path.join(BASE_DIR, "data", "ready", "test.csv")

if not os.path.exists(MODEL_PATH):
    st.error("Model bundle not found. Run `python etl_pipeline.py` and `python train_model.py` first.")
    st.stop()


@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_csv_cached(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data
def load_sample_batch_csv():
    if os.path.exists(TEST_CSV_PATH):
        # Read a fast slice instead of all 23,585 rows on cold start
        df = pd.read_csv(TEST_CSV_PATH, nrows=500)
        sample_df = (
            df.groupby("Attack_type", group_keys=False)
            .head(3)
            .drop(columns=["target_id", "Attack_type"], errors="ignore")
            .reset_index(drop=True)
        )
        return sample_df.to_csv(index=False)
    return None


bundle = load_model_bundle()
model = bundle["model"]
FEATURES = bundle["features"]
target_encoder = bundle["target_encoder"]
NORMAL_CLASSES = set(bundle["normal_classes"])
metrics = bundle["metrics"]
presets = bundle.get("sample_presets", {})

FEATURE_INFO = {
    "flow_pkts_payload.avg": ("Avg Packet Payload (bytes)", "Mean payload bytes per packet", "Separates empty scan probes from data flows"),
    "id.resp_p": ("Destination Port (id.resp_p)", "Target port (e.g., 21 FTP, 22 SSH, 53 DNS, 1883 MQTT)", "Identifies targeted IoT protocols & services"),
    "fwd_init_window_size": ("Initial TCP Window Size", "Sender's initial TCP window size", "Fingerprints OS & attack tool TCP stacks"),
    "flow_pkts_per_sec": ("Flow Packet Rate (pkts/s)", "Packets transmitted per second", "Captures high-rate DoS/SYN flood bursts"),
    "fwd_PSH_flag_count": ("Forward PSH Flag Count", "TCP PSH flags sent in forward direction", "Distinguishes interactive sessions & Xmas scans"),
    "flow_duration": ("Flow Duration (seconds)", "Total connection lifetime in seconds", "Catches slow-rate Slowloris vs instant scans"),
}

PRESET_LABELS = {
    "Custom Input": "Custom Input (Manual Entry)",
    "MQTT_Publish": "MQTT_Publish  [Normal IoT]",
    "Thing_Speak": "Thing_Speak  [Normal IoT]",
    "DOS_SYN_Hping": "DOS_SYN_Hping  [DoS Attack]",
    "ARP_poisioning": "ARP_poisioning  [MitM Attack]",
    "NMAP_XMAS_TREE_SCAN": "NMAP_XMAS_TREE_SCAN  [Recon Scan]",
    "DDOS_Slowloris": "DDOS_Slowloris  [DDoS Attack]",
}


# ------------------------------------------------------------------------------
# 3. SIDEBAR: PROJECT OVERVIEW & DEPLOYED MODEL CARD
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ Traffic Monitor")
    st.caption("Team 2 — DSA Main Project")

    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-kicker">Deployed Model</div>
            <div style="font-size:1.02rem;font-weight:700;margin-bottom:0.35rem;">{bundle['model_name']}</div>
            <div style="font-size:0.83rem;color:#cbd5e1;">
                Dataset: <b>RT-IoT2022</b> (117,922 flows)<br/>
                Predictors: <b>6 Key Features</b> (from 83)<br/>
                Classes: <b>12</b> (3 Normal, 9 Attacks)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-kicker">Validated Test Metrics</div>
            <div style="font-size:0.86rem;line-height:1.7;">
                12-Class Accuracy: <b>{metrics['accuracy']*100:.2f}%</b><br/>
                12-Class Macro F1: <b>{metrics['macro_f1']*100:.2f}%</b><br/>
                Attack vs Normal: <b>{metrics['binary_accuracy']*100:.2f}%</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**6 Input Features Used**")
    for i, feat in enumerate(FEATURES, start=1):
        st.caption(f"{i}. `{feat}`")


# ------------------------------------------------------------------------------
# 4. HERO HEADER & TOP KPI STRIP
# ------------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">🛡️ Real-Time IoT Intrusion Detection & Traffic Monitor</div>
        <div class="hero-subtitle">
            Lightweight multi-class network anomaly detection built on Zeek/Flowmeter IoT traffic using 6 non-redundant flow predictors.
        </div>
        <div class="pill-row">
            <span class="hero-pill">Model: {bundle['model_name']}</span>
            <span class="hero-pill">12 Traffic Classes</span>
            <span class="hero-pill">83 → 6 Features (92.8% Reduction)</span>
            <span class="hero-pill">Stratified 3-Fold Tuned</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">12-Class Accuracy</div>
            <div class="kpi-value">{:.2f}%</div>
            <div class="kpi-sub">23,585 stratified test flows</div>
        </div>
        """.format(metrics["accuracy"] * 100),
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Macro F1-Score</div>
            <div class="kpi-value">{:.2f}%</div>
            <div class="kpi-sub">Balanced across rare attacks</div>
        </div>
        """.format(metrics["macro_f1"] * 100),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Attack vs Normal</div>
            <div class="kpi-value">{:.2f}%</div>
            <div class="kpi-sub">Binary intrusion detection</div>
        </div>
        """.format(metrics["binary_accuracy"] * 100),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Models Benchmarked</div>
            <div class="kpi-value">10</div>
            <div class="kpi-sub">7 ML families + GridSearchCV</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------
# 5. MAIN DASHBOARD TABS
# ------------------------------------------------------------------------------
tab_predict, tab_batch, tab_benchmark, tab_eda = st.tabs([
    "🔍 Live Flow Analyzer",
    "📂 Batch Traffic Scanner",
    "🏆 10-Model Benchmark & Tuning",
    "📊 EDA & Feature Insights",
])


# ==============================================================================
# TAB 1: LIVE FLOW ANALYZER
# ==============================================================================
with tab_predict:
    col_left, col_right = st.columns([1.1, 1.0], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown('<div class="panel-header">Network Flow Parameters</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-sub">Select a real test-set preset or enter custom flow metrics below.</div>', unsafe_allow_html=True)

            preset_keys = ["Custom Input"] + list(presets.keys())
            preset_choice = st.selectbox(
                "Load Sample Traffic Preset",
                options=preset_keys,
                format_func=lambda k: PRESET_LABELS.get(k, k),
            )

            defaults = presets.get(
                preset_choice,
                {
                    "flow_pkts_payload.avg": 7.8,
                    "id.resp_p": 1883.0,
                    "fwd_init_window_size": 502.0,
                    "flow_pkts_per_sec": 1.2,
                    "fwd_PSH_flag_count": 3.0,
                    "flow_duration": 30.0,
                },
            )

            with st.form("predict_form"):
                c1, c2 = st.columns(2)
                user_inputs = {}
                for idx, feat in enumerate(FEATURES):
                    label, help_txt, _ = FEATURE_INFO[feat]
                    target_col = c1 if idx % 2 == 0 else c2
                    with target_col:
                        user_inputs[feat] = st.number_input(
                            label,
                            min_value=0.0,
                            value=float(defaults[feat]),
                            format="%.4f",
                            help=help_txt,
                            key=f"{preset_choice}_{feat}",
                        )
                submitted = st.form_submit_button("Analyze Network Flow", width="stretch")

    with col_right:
        with st.container(border=True):
            st.markdown('<div class="panel-header">Detection Verdict & Confidence</div>', unsafe_allow_html=True)
            st.markdown('<div class="panel-sub">Real-time multi-class classification and risk breakdown.</div>', unsafe_allow_html=True)

            if submitted:
                input_df = pd.DataFrame([user_inputs])[FEATURES]
                pred_id = int(model.predict(input_df)[0])
                pred_label = target_encoder.inverse_transform([pred_id])[0]
                is_normal = pred_label in NORMAL_CLASSES

                probs = model.predict_proba(input_df)[0]
                conf = float(probs[pred_id]) * 100

                normal_prob = sum(
                    float(p) for cls, p in zip(target_encoder.classes_, probs) if cls in NORMAL_CLASSES
                ) * 100
                attack_prob = 100.0 - normal_prob

                card_cls = "verdict-normal" if is_normal else "verdict-attack"
                badge_cls = "badge-normal" if is_normal else "badge-attack"
                status_badge = "Normal IoT Traffic" if is_normal else "Cyberattack Detected"
                icon = "✅" if is_normal else "🚨"

                st.markdown(
                    f"""
                    <div class="verdict-card {card_cls}">
                        <span class="verdict-badge {badge_cls}">{icon} {status_badge}</span>
                        <div class="verdict-class">{pred_label}</div>
                        <div style="font-size:0.95rem;">
                            Prediction Confidence: <b>{conf:.2f}%</b> &nbsp;|&nbsp;
                            Risk Score (Attack Prob): <b>{attack_prob:.2f}%</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m_norm, m_att = st.columns(2)
                m_norm.metric("Normal Traffic Probability", f"{normal_prob:.2f}%")
                m_att.metric("Attack Traffic Probability", f"{attack_prob:.2f}%")

                prob_df = pd.DataFrame({
                    "Traffic Class": target_encoder.classes_,
                    "Probability (%)": (probs * 100).round(2),
                }).sort_values("Probability (%)", ascending=False).head(5)

                st.markdown("**Top 5 Class Probabilities**")
                st.bar_chart(prob_df.set_index("Traffic Class"), color="#0f766e")
            else:
                st.markdown(
                    """
                    <div class="verdict-card verdict-idle">
                        <div style="font-size:2rem;margin-bottom:0.4rem;">📡</div>
                        <div style="font-size:1.05rem;font-weight:700;margin-bottom:0.25rem;">Ready for Flow Inspection</div>
                        <div style="font-size:0.88rem;color:#64748b;">
                            Choose a traffic preset on the left (or enter custom values) and click
                            <b>Analyze Network Flow</b> to view the prediction and class probability breakdown.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown("**Loaded Feature Vector**")
                preview_df = pd.DataFrame([
                    {"Feature": FEATURE_INFO[f][0], "Value": round(float(defaults[f]), 4)}
                    for f in FEATURES
                ])
                st.dataframe(preview_df, width="stretch", hide_index=True)


# ==============================================================================
# TAB 2: BATCH TRAFFIC SCANNER
# ==============================================================================
with tab_batch:
    with st.container(border=True):
        b_col1, b_col2 = st.columns([2.2, 1.0])
        with b_col1:
            st.markdown('<div class="panel-header">Batch Network Flow Scanner</div>', unsafe_allow_html=True)
            st.markdown(
                "Upload any CSV file containing the 6 required columns: "
                + ", ".join(f"`{f}`" for f in FEATURES),
            )
        with b_col2:
            sample_csv = load_sample_batch_csv()
            if sample_csv:
                st.download_button(
                    "⬇️ Download Sample Demo CSV (36 Flows)",
                    data=sample_csv,
                    file_name="sample_iot_flows.csv",
                    mime="text/csv",
                    width="stretch",
                )

        uploaded = st.file_uploader("Upload Network Flow CSV", type=["csv"])

        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            missing = [f for f in FEATURES if f not in batch_df.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                pred_ids = model.predict(batch_df[FEATURES])
                pred_labels = target_encoder.inverse_transform(pred_ids)
                probs = model.predict_proba(batch_df[FEATURES])
                confidences = [round(float(probs[i, pid]) * 100, 2) for i, pid in enumerate(pred_ids)]

                out_df = batch_df.copy()
                out_df["Predicted_Class"] = pred_labels
                out_df["Status"] = ["Normal" if c in NORMAL_CLASSES else "Attack" for c in pred_labels]
                out_df["Confidence_%"] = confidences

                total_flows = len(out_df)
                attack_flows = int((out_df["Status"] == "Attack").sum())
                normal_flows = total_flows - attack_flows
                threat_rate = (attack_flows / total_flows * 100) if total_flows else 0.0

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Total Flows Scanned", f"{total_flows:,}")
                s2.metric("Normal Flows", f"{normal_flows:,}")
                s3.metric("Attacks Detected", f"{attack_flows:,}")
                s4.metric("Threat Rate", f"{threat_rate:.1f}%")

                c_chart, c_table = st.columns([1.0, 1.4], gap="large")
                with c_chart:
                    st.markdown("**Detected Class Breakdown**")
                    dist_df = out_df["Predicted_Class"].value_counts().rename_axis("Class").to_frame("Flows")
                    st.bar_chart(dist_df, color="#0f766e")
                with c_table:
                    st.markdown("**Scan Results Preview (First 25 Flows)**")
                    st.dataframe(out_df.head(25), width="stretch", hide_index=True)

                st.download_button(
                    "📥 Download Full Predictions CSV",
                    data=out_df.to_csv(index=False),
                    file_name="iot_predictions.csv",
                    mime="text/csv",
                )


# ==============================================================================
# TAB 3: 10-MODEL BENCHMARK & HYPERPARAMETER TUNING (23 DEC REVIEW)
# ==============================================================================
with tab_benchmark:
    st.markdown('<div class="panel-header">10-Model Justification Benchmark & Hyperparameter Fine-Tuning</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-sub">Evaluated 10 classifiers across 7 ML families on 23,585 stratified test flows, followed by 3-fold Stratified GridSearchCV on the winning model.</div>',
        unsafe_allow_html=True,
    )

    row1_left, row1_right = st.columns([1.15, 1.0], gap="large")
    with row1_left:
        with st.container(border=True):
            st.markdown("**10-Model Benchmark Table (Sorted by Macro F1)**")
            if os.path.exists(COMP_CSV_PATH):
                comp_df = load_csv_cached(COMP_CSV_PATH)
                display_comp = comp_df.copy()
                for col in ["Accuracy", "Macro_F1", "Weighted_F1", "Binary_Accuracy"]:
                    if col in display_comp.columns:
                        display_comp[col] = (display_comp[col] * 100).map(lambda v: f"{v:.2f}%")
                st.dataframe(display_comp, width="stretch", hide_index=True)

            st.markdown("**3-Fold Stratified GridSearchCV Tuning (`HistGradientBoosting`)**")
            if os.path.exists(TUNING_CSV_PATH):
                tune_df = load_csv_cached(TUNING_CSV_PATH)
                st.dataframe(tune_df.head(6), width="stretch", hide_index=True)

    with row1_right:
        with st.container(border=True):
            if os.path.exists(COMP_IMG_PATH):
                st.image(COMP_IMG_PATH, caption="Accuracy vs Macro F1-Score Across All 10 Models")
            if os.path.exists(CM_PATH):
                st.image(CM_PATH, caption="Confusion Matrix — Confirmed Tuned Model (23,585 Test Flows)")


# ==============================================================================
# TAB 4: EDA & FEATURE INSIGHTS
# ==============================================================================
with tab_eda:
    st.markdown('<div class="panel-header">Exploratory Data Analysis & Feature Selection Rationale</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-sub">Reduced 83 Zeek/Flowmeter features down to 6 non-redundant numeric predictors (max |r| = 0.39) while preserving 97.44% Macro F1.</div>',
        unsafe_allow_html=True,
    )

    f_col, c_col = st.columns([1.25, 1.0], gap="large")
    with f_col:
        with st.container(border=True):
            st.markdown("**6 Selected Input Predictors**")
            feat_rows = [
                {
                    "Feature": f,
                    "Role": FEATURE_INFO[f][0],
                    "Why It Matters": FEATURE_INFO[f][2],
                }
                for f in FEATURES
            ]
            st.dataframe(pd.DataFrame(feat_rows), width="stretch", hide_index=True)

    with c_col:
        with st.container(border=True):
            st.markdown("**Deduplicated Class Counts (117,922 Flows)**")
            if os.path.exists(EDA_CLASS_CSV):
                cs_df = load_csv_cached(EDA_CLASS_CSV).copy()
                cs_df["Group"] = ["Normal" if c in NORMAL_CLASSES else "Attack" for c in cs_df["Attack_type"]]
                st.dataframe(cs_df, width="stretch", hide_index=True)

    p1, p2, p3 = st.columns(3, gap="medium")
    plot_specs = [
        (p1, "01_class_distribution.png", "12-Class Imbalance (Log Scale)"),
        (p2, "02_top_ports.png", "Top Targeted Destination Ports"),
        (p3, "03_feature_correlation.png", "6-Feature Correlation Heatmap"),
    ]
    for col, fname, caption in plot_specs:
        fpath = os.path.join(PLOTS_DIR, fname)
        if os.path.exists(fpath):
            with col:
                with st.container(border=True):
                    st.image(fpath, caption=caption)
