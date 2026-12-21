"""
Streamlit Web App: Real-Time IoT Intrusion Detection System (6 Features)
Team 2 DSA Main Project
Run with: streamlit run app.py
"""

import os
import joblib
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------------------
# 1. PAGE SETUP & CLEAN CARD STYLING
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="IoT Intrusion Detection System",
    page_icon="🛡️",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp { background: #f2f6fb; }
    div[data-testid="stMainBlockContainer"] {
        background: #ffffff;
        padding: 2rem 2.5rem;
        border-radius: 16px;
        box-shadow: 0 6px 20px rgba(20, 40, 80, 0.08);
    }
    .result-box {
        padding: 1.25rem;
        border-radius: 12px;
        text-align: center;
        margin-top: 1rem;
    }
    .normal-box { background: #e6f7f1; border: 1.5px solid #2a9d8f; color: #124e47; }
    .attack-box { background: #fdecea; border: 1.5px solid #e76f51; color: #7f2315; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# 2. LOAD TRAINED MODEL BUNDLE
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "iot_ids_model.joblib")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "eda", "plots")
CM_PATH = os.path.join(BASE_DIR, "outputs", "confusion_matrix.png")

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Run `python prepare_data.py` and `python train_model.py` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
FEATURES = bundle["features"]
target_encoder = bundle["target_encoder"]
NORMAL_CLASSES = set(bundle["normal_classes"])
metrics = bundle["metrics"]
presets = bundle.get("sample_presets", {})

FEATURE_LABELS = {
    "flow_pkts_payload.avg": ("Avg Packet Payload (bytes)", "Average payload size per packet"),
    "id.resp_p": ("Destination Port (id.resp_p)", "Target port, e.g., 21=FTP, 22=SSH, 53=DNS, 1883=MQTT"),
    "fwd_init_window_size": ("Initial TCP Window Size", "TCP initial window size of sender"),
    "flow_pkts_per_sec": ("Packets per Second", "Flow packet rate (very high in flood attacks)"),
    "fwd_PSH_flag_count": ("TCP PSH Flag Count", "Number of forward PSH flags in flow"),
    "flow_duration": ("Flow Duration (seconds)", "Total duration of the network connection"),
}

st.title("🛡️ IoT Intrusion Detection System")
st.caption(
    f"Model: **{bundle['model_name']}** | 6 Key Features | "
    f"Accuracy: **{metrics['accuracy']*100:.2f}%** | Macro F1: **{metrics['macro_f1']*100:.2f}%**"
)

tab_predict, tab_batch, tab_insights = st.tabs(["🔍 Single Flow Prediction", "📂 Batch CSV Upload", "📊 Model & EDA Insights"])

# ------------------------------------------------------------------------------
# TAB 1: SINGLE FLOW PREDICTION (6 INPUTS + DEMO PRESETS)
# ------------------------------------------------------------------------------
with tab_predict:
    st.subheader("Quick Demo Presets (from Test Set)")
    preset_choice = st.selectbox("Load a sample traffic flow (or enter your own values below):", ["Custom Input"] + list(presets.keys()))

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
        col1, col2 = st.columns(2)
        user_inputs = {}
        for idx, feat in enumerate(FEATURES):
            label, help_txt = FEATURE_LABELS[feat]
            target_col = col1 if idx % 2 == 0 else col2
            with target_col:
                user_inputs[feat] = st.number_input(
                    label,
                    min_value=0.0,
                    value=float(defaults[feat]),
                    format="%.4f",
                    help=help_txt,
                )
        submitted = st.form_submit_button("Predict Traffic Type", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([user_inputs])[FEATURES]
        pred_id = model.predict(input_df)[0]
        pred_label = target_encoder.inverse_transform([pred_id])[0]
        is_normal = pred_label in NORMAL_CLASSES

        probs = model.predict_proba(input_df)[0]
        conf = float(probs[pred_id]) * 100

        box_class = "normal-box" if is_normal else "attack-box"
        status_text = "✅ NORMAL IoT TRAFFIC" if is_normal else "🚨 CYBERATTACK DETECTED"

        st.markdown(
            f"""
            <div class="result-box {box_class}">
                <h3 style="margin:0;">{status_text}</h3>
                <h2 style="margin:0.4rem 0;">{pred_label}</h2>
                <p style="margin:0;">Confidence: <b>{conf:.2f}%</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Show top 5 class probabilities
        prob_df = pd.DataFrame({"Traffic Class": target_encoder.classes_, "Probability": probs})
        prob_df = prob_df.sort_values("Probability", ascending=False).head(5)
        st.write("**Top Class Probabilities:**")
        st.bar_chart(prob_df.set_index("Traffic Class"))

# ------------------------------------------------------------------------------
# TAB 2: BATCH CSV PREDICTION
# ------------------------------------------------------------------------------
with tab_batch:
    st.subheader("Predict Multiple Flows from CSV")
    st.write("Upload a CSV containing these 6 columns:", ", ".join(f"`{f}`" for f in FEATURES))
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [f for f in FEATURES if f not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            pred_ids = model.predict(batch_df[FEATURES])
            pred_labels = target_encoder.inverse_transform(pred_ids)
            out_df = batch_df.copy()
            out_df["Predicted_Class"] = pred_labels
            out_df["Status"] = ["Normal" if c in NORMAL_CLASSES else "Attack" for c in pred_labels]
            st.success(f"Predicted {len(out_df):,} flows!")
            st.dataframe(out_df.head(20), use_container_width=True)
            st.download_button(
                "Download Predictions CSV",
                data=out_df.to_csv(index=False),
                file_name="iot_predictions.csv",
                mime="text/csv",
            )

# ------------------------------------------------------------------------------
# TAB 3: EDA & MODEL INSIGHTS
# ------------------------------------------------------------------------------
with tab_insights:
    st.subheader("Performance Summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("12-Class Accuracy", f"{metrics['accuracy']*100:.2f}%")
    m2.metric("Macro F1-Score", f"{metrics['macro_f1']*100:.2f}%")
    m3.metric("Normal vs Attack Acc", f"{metrics['binary_accuracy']*100:.2f}%")

    if os.path.exists(CM_PATH):
        st.image(CM_PATH, caption="Confusion Matrix on Test Set (23,585 flows)")
    for plot_name in ["01_class_distribution.png", "02_top_ports.png", "03_feature_correlation.png"]:
        p = os.path.join(PLOTS_DIR, plot_name)
        if os.path.exists(p):
            st.image(p)