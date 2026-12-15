"""
Model Training & Comparison on the 6 Selected Features
RT-IoT2022 Network Intrusion Detection (Team 2 DSA Project)
"""

import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------------------
# 1. LOAD PREPROCESSED TRAIN & TEST DATA
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
READY_DIR = os.path.join(BASE_DIR, "data", "ready")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

bundle = joblib.load(os.path.join(READY_DIR, "encoders.joblib"))
FEATURES = bundle["features"]
target_encoder = bundle["target_encoder"]
NORMAL_CLASSES = bundle["normal_classes"]

train_df = pd.read_csv(os.path.join(READY_DIR, "train.csv"))
test_df = pd.read_csv(os.path.join(READY_DIR, "test.csv"))

X_train, y_train = train_df[FEATURES], train_df["target_id"]
X_test, y_test = test_df[FEATURES], test_df["target_id"]


# ------------------------------------------------------------------------------
# 2. COMPARE MODELS (WITH CLASS WEIGHTING FOR IMBALANCED ATTACKS)
# ------------------------------------------------------------------------------
models = {
    "HistGradientBoosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
    "ExtraTrees": ExtraTreesClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1),
    "RandomForest": RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1),
    "LogisticRegression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    ),
}

print("=" * 70)
print("MODEL COMPARISON ON 6 FEATURES")
print("=" * 70)

results = []
best_name = None
best_model = None
best_macro_f1 = -1.0
best_pred = None

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    macro_f1 = f1_score(y_test, pred, average="macro")
    results.append({"Model": name, "Accuracy": round(acc, 4), "Macro_F1": round(macro_f1, 4)})
    print(f"  {name:<22} | Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")

    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_name = name
        best_model = model
        best_pred = pred

results_df = pd.DataFrame(results).sort_values("Macro_F1", ascending=False)
results_df.to_csv(os.path.join(OUTPUTS_DIR, "model_comparison.csv"), index=False)


# ------------------------------------------------------------------------------
# 3. EVALUATE BEST MODEL & SAVE FOR STREAMLIT WEB APP
# ------------------------------------------------------------------------------
class_names = target_encoder.classes_.tolist()
y_test_str = target_encoder.inverse_transform(y_test)
best_pred_str = target_encoder.inverse_transform(best_pred)

# Also compute Binary (Normal vs Attack) accuracy
y_bin = [0 if c in NORMAL_CLASSES else 1 for c in y_test_str]
p_bin = [0 if c in NORMAL_CLASSES else 1 for c in best_pred_str]
bin_acc = accuracy_score(y_bin, p_bin)

print("\n" + "=" * 70)
print(f"BEST MODEL: {best_name}")
print("=" * 70)
print(f"12-Class Accuracy        : {accuracy_score(y_test, best_pred):.4f}")
print(f"12-Class Macro F1-Score  : {best_macro_f1:.4f}")
print(f"Binary (Normal/Attack)   : {bin_acc:.4f}")
print("\nPer-Class Classification Report:")
print(classification_report(y_test_str, best_pred_str, digits=3, zero_division=0))

# Save Confusion Matrix plot
fig, ax = plt.subplots(figsize=(10, 8))
cm = confusion_matrix(y_test_str, best_pred_str, labels=class_names)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
plt.title(f"Confusion Matrix - {best_name} (6 Features)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

# Build sample presets (1 real test row per major traffic class) for easy Web App demo
sample_presets = {}
for cls_name in ["MQTT_Publish", "Thing_Speak", "DOS_SYN_Hping", "ARP_poisioning", "NMAP_XMAS_TREE_SCAN", "DDOS_Slowloris"]:
    sub = test_df[test_df["Attack_type"] == cls_name]
    if not sub.empty:
        sample_presets[cls_name] = {f: float(sub.iloc[0][f]) for f in FEATURES}

# Save everything needed by app.py into one compact file
model_path = os.path.join(MODELS_DIR, "iot_ids_model.joblib")
joblib.dump(
    {
        "model_name": best_name,
        "model": best_model,
        "features": FEATURES,
        "target_encoder": target_encoder,
        "normal_classes": NORMAL_CLASSES,
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, best_pred)), 4),
            "macro_f1": round(float(best_macro_f1), 4),
            "binary_accuracy": round(float(bin_acc), 4),
        },
        "sample_presets": sample_presets,
    },
    model_path,
    compress=3,
)

print(f"[OK] Saved best model bundle: {model_path}")
print(f"[OK] Saved comparison & confusion matrix to: {OUTPUTS_DIR}")
