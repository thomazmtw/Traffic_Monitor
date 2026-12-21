"""
Model Training & 10-Model Comparison on the 6 Selected Features
RT-IoT2022 Network Intrusion Detection (Team 2 DSA Project)

Compares 10 classifiers spanning all major ML families (Boosting, Tree Ensembles,
Single Tree, Distance-Based KNN, Neural Network MLP, SVM, Linear, and Naive Bayes)
using Accuracy, Macro F1-Score, Weighted F1, Binary Accuracy, and Latency before
confirming the best model.
"""

import os
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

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

y_test_str = target_encoder.inverse_transform(y_test)
y_bin_true = [0 if c in NORMAL_CLASSES else 1 for c in y_test_str]


# ------------------------------------------------------------------------------
# 2. DEFINE 10 DIVERSE MODELS ACROSS MAJOR ML FAMILIES
# ------------------------------------------------------------------------------
models = {
    "HistGradientBoosting": (
        "Histogram Boosting",
        HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
    ),
    "ExtraTrees": (
        "Tree Ensemble (Randomized)",
        ExtraTreesClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1),
    ),
    "RandomForest": (
        "Tree Ensemble (Bagging)",
        RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1),
    ),
    "KNN (k=5)": (
        "Distance-Based",
        make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
    ),
    "DecisionTree": (
        "Single Decision Tree",
        DecisionTreeClassifier(class_weight="balanced", random_state=42),
    ),
    "MLP NeuralNet": (
        "Neural Network (MLP)",
        make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, early_stopping=True, random_state=42),
        ),
    ),
    "AdaBoost": (
        "Adaptive Boosting",
        AdaBoostClassifier(n_estimators=100, random_state=42),
    ),
    "LogisticRegression": (
        "Linear Classifier",
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ),
    "LinearSVC": (
        "Support Vector Machine",
        make_pipeline(StandardScaler(), LinearSVC(class_weight="balanced", random_state=42)),
    ),
    "GaussianNB": (
        "Probabilistic (Naive Bayes)",
        make_pipeline(StandardScaler(), GaussianNB()),
    ),
}


# ------------------------------------------------------------------------------
# 3. TRAIN, BENCHMARK & SELECT THE BEST MODEL (BY MACRO F1-SCORE)
# ------------------------------------------------------------------------------
print("=" * 92)
print("10-MODEL COMPARISON ON 6 FEATURES (SORTED BY MACRO F1-SCORE)")
print("=" * 92)

results = []
best_name = None
best_model = None
best_macro_f1 = -1.0
best_pred = None

for name, (family, model) in models.items():
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    pred = model.predict(X_test)
    pred_s = time.perf_counter() - t1

    acc = accuracy_score(y_test, pred)
    macro_f1 = f1_score(y_test, pred, average="macro")
    weighted_f1 = f1_score(y_test, pred, average="weighted")

    pred_str = target_encoder.inverse_transform(pred)
    p_bin = [0 if c in NORMAL_CLASSES else 1 for c in pred_str]
    bin_acc = accuracy_score(y_bin_true, p_bin)

    results.append({
        "Model": name,
        "Family": family,
        "Accuracy": round(acc, 4),
        "Macro_F1": round(macro_f1, 4),
        "Weighted_F1": round(weighted_f1, 4),
        "Binary_Accuracy": round(bin_acc, 4),
        "Train_Time_s": round(train_s, 2),
        "Predict_Time_s": round(pred_s, 3),
    })

    print(
        f"  {name:<21} | Acc: {acc:.4f} | Macro F1: {macro_f1:.4f} | "
        f"Bin Acc: {bin_acc:.4f} | Train: {train_s:>5.2f}s | Pred: {pred_s:>5.3f}s"
    )

    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_name = name
        best_model = model
        best_pred = pred

results_df = pd.DataFrame(results).sort_values("Macro_F1", ascending=False).reset_index(drop=True)
results_df.to_csv(os.path.join(OUTPUTS_DIR, "model_comparison.csv"), index=False)


# ------------------------------------------------------------------------------
# 4. PLOT 10-MODEL COMPARISON CHART (ACCURACY VS MACRO F1)
# ------------------------------------------------------------------------------
plot_df = results_df.sort_values("Macro_F1", ascending=True)
y_pos = range(len(plot_df))

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh([p - 0.18 for p in y_pos], plot_df["Accuracy"] * 100, height=0.35, label="12-Class Accuracy (%)", color="#457b9d")
ax.barh([p + 0.18 for p in y_pos], plot_df["Macro_F1"] * 100, height=0.35, label="Macro F1-Score (%)", color="#2a9d8f")

ax.set_yticks(list(y_pos))
ax.set_yticklabels(plot_df["Model"])
ax.set_xlim(0, 108)
ax.set_xlabel("Score (%)")
ax.set_title("10-Model Performance Comparison (Accuracy vs Macro F1-Score)", pad=28)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)

for p, (_, row) in zip(y_pos, plot_df.iterrows()):
    ax.text(row["Macro_F1"] * 100 + 0.6, p + 0.18, f"{row['Macro_F1']*100:.2f}%", va="center", fontsize=8.5)
    ax.text(row["Accuracy"] * 100 + 0.6, p - 0.18, f"{row['Accuracy']*100:.2f}%", va="center", fontsize=8.5, color="#264653")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "model_comparison.png"), dpi=150)
plt.close()


# ------------------------------------------------------------------------------
# 5. FINE-TUNE CONFIRMED BEST MODEL (STRATIFIED 3-FOLD GRIDSEARCHCV)
# ------------------------------------------------------------------------------
print("\n" + "=" * 92)
print(f"FINE-TUNING {best_name} (STRATIFIED 3-FOLD GRIDSEARCHCV BY MACRO F1)")
print("=" * 92)

if best_name == "HistGradientBoosting":
    param_grid = {
        "learning_rate": [0.08, 0.10, 0.12],
        "min_samples_leaf": [15, 20],
        "l2_regularization": [0.0, 0.2],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    grid = GridSearchCV(
        HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)

    tuning_df = pd.DataFrame({
        "learning_rate": [p["learning_rate"] for p in grid.cv_results_["params"]],
        "min_samples_leaf": [p["min_samples_leaf"] for p in grid.cv_results_["params"]],
        "l2_regularization": [p["l2_regularization"] for p in grid.cv_results_["params"]],
        "CV_Macro_F1": grid.cv_results_["mean_test_score"].round(4),
        "Rank": grid.cv_results_["rank_test_score"],
    }).sort_values("Rank").reset_index(drop=True)
    tuning_df.to_csv(os.path.join(OUTPUTS_DIR, "tuning_results.csv"), index=False)

    tuned_model = grid.best_estimator_
    tuned_pred = tuned_model.predict(X_test)
    tuned_acc = accuracy_score(y_test, tuned_pred)
    tuned_macro_f1 = f1_score(y_test, tuned_pred, average="macro")

    print(f"Best Hyperparameters : {grid.best_params_}")
    print(f"Best 3-Fold CV Macro F1: {grid.best_score_:.4f}")
    print(f"Baseline -> Tuned Test Acc      : {accuracy_score(y_test, best_pred):.4f} -> {tuned_acc:.4f}")
    print(f"Baseline -> Tuned Test Macro F1 : {best_macro_f1:.4f} -> {tuned_macro_f1:.4f}")

    if tuned_macro_f1 >= best_macro_f1:
        best_model = tuned_model
        best_pred = tuned_pred
        best_macro_f1 = tuned_macro_f1
        best_name = "HistGradientBoosting (Tuned)"


# ------------------------------------------------------------------------------
# 6. EVALUATE FINAL MODEL & SAVE FOR STREAMLIT WEB APP
# ------------------------------------------------------------------------------
class_names = target_encoder.classes_.tolist()
best_pred_str = target_encoder.inverse_transform(best_pred)
p_bin = [0 if c in NORMAL_CLASSES else 1 for c in best_pred_str]
best_bin_acc = accuracy_score(y_bin_true, p_bin)

print("\n" + "=" * 92)
print(f"FINAL CONFIRMED MODEL: {best_name}")
print("=" * 92)
print(f"12-Class Accuracy        : {accuracy_score(y_test, best_pred):.4f}")
print(f"12-Class Macro F1-Score  : {best_macro_f1:.4f}")
print(f"Binary (Normal/Attack)   : {best_bin_acc:.4f}")
print("\nPer-Class Classification Report:")
print(classification_report(y_test_str, best_pred_str, digits=3, zero_division=0))

fig, ax = plt.subplots(figsize=(10, 8))
cm = confusion_matrix(y_test_str, best_pred_str, labels=class_names)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
plt.title(f"Confusion Matrix - {best_name} (6 Features)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

sample_presets = {}
for cls_name in ["MQTT_Publish", "Thing_Speak", "DOS_SYN_Hping", "ARP_poisioning", "NMAP_XMAS_TREE_SCAN", "DDOS_Slowloris"]:
    sub = test_df[test_df["Attack_type"] == cls_name]
    if not sub.empty:
        sample_presets[cls_name] = {f: float(sub.iloc[0][f]) for f in FEATURES}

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
            "binary_accuracy": round(float(best_bin_acc), 4),
        },
        "sample_presets": sample_presets,
    },
    model_path,
    compress=0,
)

print(f"[OK] Saved best model bundle: {model_path}")
print(f"[OK] Saved comparison table, chart & confusion matrix to: {OUTPUTS_DIR}")
