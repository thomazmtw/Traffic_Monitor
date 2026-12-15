"""
Simple Preprocessing & Train/Test Split for RT-IoT2022 (6 Key Features)
Team 2 DSA Main Project
"""

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 1. File paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, "data", "iot_clean_6features.csv")
READY_DIR = os.path.join(BASE_DIR, "data", "ready")
os.makedirs(READY_DIR, exist_ok=True)

NORMAL_CLASSES = ["Thing_Speak", "MQTT_Publish", "Wipro_bulb"]

# 2. Load cleaned dataset and split into features (X) and target (y)
df = pd.read_csv(DATA_FILE)
FEATURES = [c for c in df.columns if c != "Attack_type"]
X = df[FEATURES]
y = df["Attack_type"]

# 3. Stratified 80/20 train-test split (keeps all 12 classes balanced)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 4. Encode target class names into numbers (0 to 11)
le = LabelEncoder()
train_df = X_train.copy()
train_df["target_id"] = le.fit_transform(y_train)
train_df["Attack_type"] = y_train.values

test_df = X_test.copy()
test_df["target_id"] = le.transform(y_test)
test_df["Attack_type"] = y_test.values

# 5. Save train/test CSVs and encoder for model training & web app
train_df.to_csv(os.path.join(READY_DIR, "train.csv"), index=False)
test_df.to_csv(os.path.join(READY_DIR, "test.csv"), index=False)
joblib.dump(
    {"features": FEATURES, "target_encoder": le, "normal_classes": NORMAL_CLASSES},
    os.path.join(READY_DIR, "encoders.joblib"),
)

print("Train shape:", train_df.shape)
print("Test shape :", test_df.shape)
print("Saved preprocessed files to:", READY_DIR)
