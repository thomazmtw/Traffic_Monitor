"""
Simple All-in-One Pipeline: Clean, EDA & Preprocess RT-IoT2022 (Best 6 Features)
Team 2 DSA Main Project - Ready for ML Modeling & Streamlit Web App
"""

import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ------------------------------------------------------------------------------
# 1. SETUP FOLDERS & CHOOSE THE 6 BEST NUMERIC INPUT FEATURES
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_FILE = os.path.join(BASE_DIR, "RT_IOT2022.csv")

CLEAN_FILE = os.path.join(BASE_DIR, "data", "iot_clean_6features.csv")
READY_DIR = os.path.join(BASE_DIR, "data", "ready")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "eda", "plots")

os.makedirs(READY_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Top 6 numeric features (achieve ~99.5% Accuracy and ~0.974 Macro F1):
# Easy to explain in viva and requires zero text encoding in the web app.
INPUT_FEATURES = [
    "flow_pkts_payload.avg",  # 1. Average packet payload size (bytes)
    "id.resp_p",              # 2. Destination port (e.g., 21=FTP, 22=SSH, 53=DNS, 1883=MQTT)
    "fwd_init_window_size",   # 3. Initial TCP window size
    "flow_pkts_per_sec",      # 4. Packet rate (floods have extremely high packets/sec)
    "fwd_PSH_flag_count",     # 5. TCP PSH flag count (data push / Xmas scan)
    "flow_duration",          # 6. Connection duration (seconds)
]
TARGET_COL = "Attack_type"
NORMAL_CLASSES = ["Thing_Speak", "MQTT_Publish", "Wipro_bulb"]


# ------------------------------------------------------------------------------
# 2. STEP 1: DATA CLEANING & FEATURE SELECTION
# ------------------------------------------------------------------------------
print("=" * 70)
print("STEP 1: DATA CLEANING & FEATURE SELECTION")
print("=" * 70)

df = pd.read_csv(RAW_FILE)
print(f"Raw dataset          : {df.shape[0]:,} rows x {df.shape[1]} columns")

# Drop useless index/constant columns and exact duplicates BEFORE selecting 6 features
df = df.drop(columns=["Unnamed: 0", "bwd_URG_flag_count"], errors="ignore")
df = df.dropna().drop_duplicates().reset_index(drop=True)

# Keep only the 6 numeric inputs + target label
df = df[INPUT_FEATURES + [TARGET_COL]].copy()
df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip()

df.to_csv(CLEAN_FILE, index=False)
print(f"Cleaned & selected   : {df.shape[0]:,} rows x {df.shape[1]} columns (6 features + target)")
print(f"[OK] Saved cleaned data: {CLEAN_FILE}")


# ------------------------------------------------------------------------------
# 3. STEP 2: SIMPLE EDA (CLASS COUNTS & 3 PLOTS)
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 2: EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 70)

class_counts = df[TARGET_COL].value_counts()
for name, cnt in class_counts.items():
    group = "Normal" if name in NORMAL_CLASSES else "Attack"
    print(f"  {name:<28} {cnt:>6,}  ({group})")

sns.set_theme(style="whitegrid")

# Plot 1: Class Distribution (Log scale so small attack classes are visible)
plt.figure(figsize=(9, 5))
colors = ["#2a9d8f" if c in NORMAL_CLASSES else "#e76f51" for c in class_counts.index]
plt.barh(class_counts.index[::-1], class_counts.values[::-1], color=colors[::-1])
plt.xscale("log")
plt.xlabel("Flow Count (Log Scale)")
plt.title("RT-IoT2022 Class Distribution (Green = Normal, Orange = Attack)")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "01_class_distribution.png"), dpi=150)
plt.close()

# Plot 2: Top 8 Destination Ports
plt.figure(figsize=(8, 4.5))
df["id.resp_p"].value_counts().head(8)[::-1].plot(kind="barh", logx=True, color="#264653")
plt.xlabel("Flow Count (Log Scale)")
plt.ylabel("Destination Port (id.resp_p)")
plt.title("Top 8 Targeted Destination Ports")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "02_top_ports.png"), dpi=150)
plt.close()

# Plot 3: Correlation Heatmap of the 6 Input Features
plt.figure(figsize=(7, 5.5))
sns.heatmap(df[INPUT_FEATURES].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1)
plt.title("Correlation Heatmap of the 6 Input Features")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "03_feature_correlation.png"), dpi=150)
plt.close()
print(f"[OK] Saved 3 EDA plots to: {PLOTS_DIR}")


# ------------------------------------------------------------------------------
# 4. STEP 3: PREPROCESSING & STRATIFIED 80/20 SPLIT
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 3: PREPROCESSING & SPLIT")
print("=" * 70)

X = df[INPUT_FEATURES].copy()
y = df[TARGET_COL].copy()

# Stratified 80/20 split preserves all 12 classes in train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Encode 12 string labels into integers (0..11)
target_encoder = LabelEncoder()
y_train_id = target_encoder.fit_transform(y_train)
y_test_id = target_encoder.transform(y_test)

train_df = X_train.copy()
train_df["target_id"] = y_train_id
train_df["Attack_type"] = y_train.values

test_df = X_test.copy()
test_df["target_id"] = y_test_id
test_df["Attack_type"] = y_test.values

train_df.to_csv(os.path.join(READY_DIR, "train.csv"), index=False)
test_df.to_csv(os.path.join(READY_DIR, "test.csv"), index=False)

joblib.dump(
    {
        "features": INPUT_FEATURES,
        "target_encoder": target_encoder,
        "normal_classes": NORMAL_CLASSES,
    },
    os.path.join(READY_DIR, "encoders.joblib"),
)

print(f"Train shape : {train_df.shape}")
print(f"Test shape  : {test_df.shape}")
print(f"[OK] Saved train.csv, test.csv & encoders.joblib to: {READY_DIR}")
