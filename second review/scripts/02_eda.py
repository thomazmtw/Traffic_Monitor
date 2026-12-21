"""
Simple Exploratory Data Analysis (EDA) for RT-IoT2022 (6 Key Features)
Team 2 DSA Main Project
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# 1. File paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, "data", "iot_clean_6features.csv")
TABLES_DIR = os.path.join(BASE_DIR, "outputs", "eda", "tables")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "eda", "plots")
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

NORMAL_CLASSES = ["Thing_Speak", "MQTT_Publish", "Wipro_bulb"]
sns.set_theme(style="whitegrid")

# 2. Load cleaned dataset
df = pd.read_csv(DATA_FILE)
print("Dataset shape:", df.shape)

# 3. Class distribution & summary statistics
counts = df["Attack_type"].value_counts()
print("\nClass Counts:\n", counts)
counts.to_csv(os.path.join(TABLES_DIR, "class_summary.csv"))

features = [c for c in df.columns if c != "Attack_type"]
df[features].describe().T.round(2).to_csv(os.path.join(TABLES_DIR, "feature_stats.csv"))

# 4. Plot 1: Class Distribution (Log scale shows rare attacks clearly)
plt.figure(figsize=(9, 5))
colors = ["#2a9d8f" if c in NORMAL_CLASSES else "#e76f51" for c in counts.index]
plt.barh(counts.index[::-1], counts.values[::-1], color=colors[::-1])
plt.xscale("log")
plt.xlabel("Flow Count (Log Scale)")
plt.title("Attack vs Normal Class Distribution (Green = Normal, Orange = Attack)")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "01_class_distribution.png"), dpi=150)
plt.close()

# 5. Plot 2: Top 8 Destination Ports
plt.figure(figsize=(8, 4.5))
df["id.resp_p"].value_counts().head(8)[::-1].plot(kind="barh", logx=True, color="#264653")
plt.xlabel("Flow Count (Log Scale)")
plt.ylabel("Destination Port (id.resp_p)")
plt.title("Top 8 Targeted Destination Ports")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "02_top_ports.png"), dpi=150)
plt.close()

# 6. Plot 3: Correlation Heatmap of the 6 Numeric Features
plt.figure(figsize=(7, 5.5))
sns.heatmap(df[features].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1)
plt.title("Correlation Heatmap of the 6 Input Features")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "03_feature_correlation.png"), dpi=150)
plt.close()

print("Saved EDA tables to:", TABLES_DIR)
print("Saved 3 plots to:", PLOTS_DIR)
