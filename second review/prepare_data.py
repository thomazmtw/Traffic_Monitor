"""
Simple All-in-One Pipeline: Clean, EDA & Preprocess RT-IoT2022 (Best 6 Features)  # Describes the data-processing pipeline.
Team 2 DSA Main Project - Ready for ML Modeling & Streamlit Web App  # Identifies the project and its intended output.
"""

import os  # Provides file and directory path operations.
import joblib  # Saves and loads Python objects such as encoders.
import matplotlib  # Imports the plotting library configuration module.
matplotlib.use("Agg")  # Uses a non-interactive backend for saving plot images.
import matplotlib.pyplot as plt  # Provides functions for creating and saving plots.
import pandas as pd  # Provides DataFrame tools for loading and processing CSV data.
import seaborn as sns  # Provides styled statistical plots and chart themes.
from sklearn.model_selection import train_test_split  # Imports the stratified train/test splitting function.
from sklearn.preprocessing import LabelEncoder  # Imports the class-label encoding utility.

# ------------------------------------------------------------------------------
# 1. SETUP FOLDERS & CHOOSE THE 6 BEST NUMERIC INPUT FEATURES
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # Gets the directory containing this script.
RAW_FILE = os.path.join(BASE_DIR, "RT_IOT2022.csv")  # Builds the path to the raw dataset.
if not os.path.exists(RAW_FILE):
    RAW_FILE = os.path.join(os.path.dirname(BASE_DIR), "RT_IOT2022.csv")

CLEAN_FILE = os.path.join(BASE_DIR, "data", "iot_clean_6features.csv")  # Builds the path for cleaned data.
READY_DIR = os.path.join(BASE_DIR, "data", "ready")  # Defines the folder for train/test outputs.
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "eda", "plots")  # Defines the folder for EDA plots.

os.makedirs(READY_DIR, exist_ok=True)  # Creates the prepared-data folder if it does not exist.
os.makedirs(PLOTS_DIR, exist_ok=True)  # Creates the plot-output folder if it does not exist.

# Top 6 numeric features (achieve ~99.5% Accuracy and ~0.974 Macro F1):
# Easy to explain in viva and requires zero text encoding in the web app.
INPUT_FEATURES = [
    "flow_pkts_payload.avg",  # 1. Average packet payload size (bytes)
    "id.resp_p",              # 2. Destination port (e.g., 21=FTP, 22=SSH, 53=DNS, 1883=MQTT)
    "fwd_init_window_size",   # 3. Initial TCP window size
    "flow_pkts_per_sec",      # 4. Packet rate (floods have extremely high packets/sec)
    "fwd_PSH_flag_count",     # 5. TCP PSH flag count (data push / Xmas scan)
    "flow_duration",          # 6. Connection duration (seconds)
]  # Ends the selected-feature list.
TARGET_COL = "Attack_type"  # Defines the column containing attack or normal labels.
NORMAL_CLASSES = ["Thing_Speak", "MQTT_Publish", "Wipro_bulb"]  # Defines labels treated as normal traffic.


# ------------------------------------------------------------------------------
# 2. STEP 1: DATA CLEANING & FEATURE SELECTION
# ------------------------------------------------------------------------------
print("=" * 70)  # Prints a separator before the cleaning stage.
print("STEP 1: DATA CLEANING & FEATURE SELECTION")  # Prints the cleaning stage title.
print("=" * 70)  # Prints a separator after the cleaning stage title.

df = pd.read_csv(RAW_FILE)  # Loads the raw CSV dataset into a DataFrame.
print(f"Raw dataset          : {df.shape[0]:,} rows x {df.shape[1]} columns")  # Reports the original dataset size.

# Drop useless index/constant columns and exact duplicates BEFORE selecting 6 features
df = df.drop(columns=["Unnamed: 0", "bwd_URG_flag_count"], errors="ignore")  # Removes known unused or unwanted columns.
df = df.dropna().drop_duplicates().reset_index(drop=True)  # Removes missing rows and duplicates, then resets row indices.

# Keep only the 6 numeric inputs + target label
df = df[INPUT_FEATURES + [TARGET_COL]].copy()  # Keeps only the six input features and target column.
df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip()  # Converts labels to strings and removes surrounding whitespace.

df.to_csv(CLEAN_FILE, index=False)  # Saves the cleaned and selected dataset without row indices.
print(f"Cleaned & selected   : {df.shape[0]:,} rows x {df.shape[1]} columns (6 features + target)")  # Reports the cleaned dataset size.
print(f"[OK] Saved cleaned data: {CLEAN_FILE}")  # Reports where cleaned data was saved.


# ------------------------------------------------------------------------------
# 3. STEP 2: SIMPLE EDA (CLASS COUNTS & 3 PLOTS)
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)  # Adds a blank line and separator before EDA.
print("STEP 2: EXPLORATORY DATA ANALYSIS (EDA)")  # Prints the EDA stage title.
print("=" * 70)  # Prints a separator after the EDA stage title.

class_counts = df[TARGET_COL].value_counts()  # Counts the number of rows in each target class.
for name, cnt in class_counts.items():  # Iterates over each target class and its count.
    group = "Normal" if name in NORMAL_CLASSES else "Attack"  # Categorizes the class as normal or attack.
    print(f"  {name:<28} {cnt:>6,}  ({group})")  # Prints the class name, row count, and category.

sns.set_theme(style="whitegrid")  # Applies a readable white-grid theme to plots.

# Plot 1: Class Distribution (Log scale so small attack classes are visible)
plt.figure(figsize=(9, 5))  # Creates a class-distribution figure with a specified size.
colors = ["#2a9d8f" if c in NORMAL_CLASSES else "#e76f51" for c in class_counts.index]  # Uses green for normal classes and orange for attacks.
plt.barh(class_counts.index[::-1], class_counts.values[::-1], color=colors[::-1])  # Draws a horizontal bar chart in reverse order.
plt.xscale("log")  # Uses a logarithmic horizontal scale.
plt.xlabel("Flow Count (Log Scale)")  # Labels the horizontal axis.
plt.title("RT-IoT2022 Class Distribution (Green = Normal, Orange = Attack)")  # Sets the distribution chart title.
plt.tight_layout()  # Adjusts chart spacing to prevent overlap.
plt.savefig(os.path.join(PLOTS_DIR, "01_class_distribution.png"), dpi=150)  # Saves the distribution chart as an image.
plt.close()  # Closes the current figure.

# Plot 2: Top 8 Destination Ports
plt.figure(figsize=(8, 4.5))  # Creates a destination-port figure with a specified size.
df["id.resp_p"].value_counts().head(8)[::-1].plot(kind="barh", logx=True, color="#264653")  # Plots the eight most frequent destination ports.
plt.xlabel("Flow Count (Log Scale)")  # Labels the horizontal axis.
plt.ylabel("Destination Port (id.resp_p)")  # Labels the vertical axis.
plt.title("Top 8 Targeted Destination Ports")  # Sets the destination-port chart title.
plt.tight_layout()  # Adjusts chart spacing to prevent overlap.
plt.savefig(os.path.join(PLOTS_DIR, "02_top_ports.png"), dpi=150)  # Saves the destination-port chart as an image.
plt.close()  # Closes the current figure.

# Plot 3: Correlation Heatmap of the 6 Input Features
plt.figure(figsize=(7, 5.5))  # Creates a feature-correlation figure with a specified size.
sns.heatmap(df[INPUT_FEATURES].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1)  # Draws the correlation matrix for the six features.
plt.title("Correlation Heatmap of the 6 Input Features")  # Sets the correlation heatmap title.
plt.tight_layout()  # Adjusts heatmap spacing to prevent overlap.
plt.savefig(os.path.join(PLOTS_DIR, "03_feature_correlation.png"), dpi=150)  # Saves the feature-correlation heatmap.
plt.close()  # Closes the current figure.
print(f"[OK] Saved 3 EDA plots to: {PLOTS_DIR}")  # Reports where the EDA plots were saved.


# ------------------------------------------------------------------------------
# 4. STEP 3: PREPROCESSING & STRATIFIED 80/20 SPLIT
# ------------------------------------------------------------------------------
print("\n" + "=" * 70)  # Adds a blank line and separator before preprocessing.
print("STEP 3: PREPROCESSING & SPLIT")  # Prints the preprocessing and split stage title.
print("=" * 70)  # Prints a separator after the stage title.

X = df[INPUT_FEATURES].copy()  # Creates a DataFrame containing only model input features.
y = df[TARGET_COL].copy()  # Creates a Series containing only target labels.

# Stratified 80/20 split preserves all 12 classes in train and test
X_train, X_test, y_train, y_test = train_test_split(  # Splits features and labels into training and test sets.
    X, y, test_size=0.20, stratify=y, random_state=42  # Uses 20 percent testing and preserves class proportions with a fixed seed.
)  # Ends the train/test split call.

# Encode 12 string labels into integers (0..11)
target_encoder = LabelEncoder()  # Creates an encoder for converting text labels to integers.
y_train_id = target_encoder.fit_transform(y_train)  # Learns label mappings and encodes training labels.
y_test_id = target_encoder.transform(y_test)  # Encodes test labels using mappings learned from training data.

train_df = X_train.copy()  # Copies training features into an output DataFrame.
train_df["target_id"] = y_train_id  # Adds numeric target labels to the training DataFrame.
train_df["Attack_type"] = y_train.values  # Adds original text labels to the training DataFrame.

test_df = X_test.copy()  # Copies test features into an output DataFrame.
test_df["target_id"] = y_test_id  # Adds numeric target labels to the test DataFrame.
test_df["Attack_type"] = y_test.values  # Adds original text labels to the test DataFrame.

train_df.to_csv(os.path.join(READY_DIR, "train.csv"), index=False)  # Saves the prepared training data to CSV.
test_df.to_csv(os.path.join(READY_DIR, "test.csv"), index=False)  # Saves the prepared test data to CSV.

joblib.dump(
    {  # Begins the metadata dictionary for the saved encoder file.
        "features": INPUT_FEATURES,  # Stores the selected input-feature names.
        "target_encoder": target_encoder,  # Stores the fitted label encoder.
        "normal_classes": NORMAL_CLASSES,  # Stores the list of labels considered normal.
    },  # Ends the metadata dictionary.
    os.path.join(READY_DIR, "encoders.joblib"),  # Sets the output path for the metadata file.
)  # Ends the joblib dump call.

print(f"Train shape : {train_df.shape}")  # Reports the training DataFrame dimensions.
print(f"Test shape  : {test_df.shape}")  # Reports the test DataFrame dimensions.
print(f"[OK] Saved train.csv, test.csv & encoders.joblib to: {READY_DIR}")  # Reports that all prepared files were saved.
