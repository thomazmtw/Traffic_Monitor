# Real-Time IoT Network Traffic Monitor & Intrusion Detection (RT-IoT2022)

**Team 2 — Data Science & Analytics (DSA) Main Project**

A lightweight multi-class IoT intrusion detection pipeline and Streamlit web application built on the **RT-IoT2022** network flow dataset (`123,117` raw flows across `12` traffic classes: `3` normal IoT device patterns and `9` cyberattack types).

---

## Key Highlights
- **Feature Reduction (83 → 6 Key Predictors):** Selected `6` non-redundant numeric flow features (`max |r| <= 0.39`), enabling low-latency edge inference and simple web app input:
  1. `flow_pkts_payload.avg` — Average packet payload size (bytes)
  2. `id.resp_p` — Destination port
  3. `fwd_init_window_size` — Initial TCP window size
  4. `flow_pkts_per_sec` — Flow packet rate (packets/sec)
  5. `fwd_PSH_flag_count` — Forward TCP PSH flag count
  6. `flow_duration` — Connection duration (seconds)
- **Model Performance (`HistGradientBoostingClassifier`, `class_weight="balanced"`):**
  - **Binary Accuracy (Normal vs Attack):** `99.63%`
  - **12-Class Accuracy / Micro F1:** `99.45%`
  - **12-Class Macro F1-Score:** `97.41%`

---

## Project Structure
```text
├── scripts/
│   ├── 01_clean_data.py        # Drops index/constant columns, duplicates, keeps 6 key features
│   ├── 02_eda.py               # Generates class/feature summaries & EDA plots
│   └── 03_preprocess.py        # Stratified 80/20 split & LabelEncoder
├── prepare_data.py             # Combined single-script cleaning, EDA & preprocessing
├── train_model.py              # Compares 4 classifiers & saves best model bundle
├── app.py                      # Streamlit web app (Single Prediction, Batch CSV, Insights)
├── data/
│   ├── iot_clean_6features.csv # Cleaned & deduplicated 6-feature dataset (117,922 x 7)
│   └── ready/                  # train.csv (94,337), test.csv (23,585), encoders.joblib
├── models/
│   └── iot_ids_model.joblib    # Trained HistGradientBoosting model + presets
├── outputs/
│   ├── confusion_matrix.png
│   ├── model_comparison.csv
│   └── eda/                    # Summary CSV tables & EDA plots
├── RT_IOT2022.csv              # Raw dataset (UCI ML Repository ID: 942)
├── Team_2_DSA_Project_Abstract.pdf
└── requirements.txt
```

---

## How to Run

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run Data Cleaning, EDA & Preprocessing**
   ```bash
   python scripts/01_clean_data.py
   python scripts/02_eda.py
   python scripts/03_preprocess.py
   ```
   *(Or run the combined script `python prepare_data.py`)*
3. **Train & Evaluate Models**
   ```bash
   python train_model.py
   ```
4. **Launch Streamlit Web App**
   ```bash
   streamlit run app.py
   ```
