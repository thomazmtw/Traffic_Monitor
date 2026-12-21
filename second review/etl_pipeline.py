"""
RT-IoT2022 Network Traffic ETL Pipeline
======================================
Extract   -> Ingest raw RT_IOT2022.csv and run raw data quality validation
Transform -> Clean anomalies, deduplicate, enrich traffic groups, select 6 ML
             features, build analytical reports, and split train/test sets
Load      -> Save clean/ML-ready files, ETL reports, and SQLite warehouse DB

Dependencies:
    pandas, numpy, scikit-learn, joblib, sqlite3 (built-in)

Execution:
    python etl_pipeline.py
"""

import os
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ------------------------------------------------------------------------------
# Paths and Constants
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_FILE = os.path.join(BASE_DIR, "RT_IOT2022.csv")
if not os.path.exists(SOURCE_FILE):
    SOURCE_FILE = os.path.join(os.path.dirname(BASE_DIR), "RT_IOT2022.csv")

DATA_DIR = os.path.join(BASE_DIR, "data")
READY_DIR = os.path.join(DATA_DIR, "ready")
REPORTS_DIR = os.path.join(BASE_DIR, "outputs", "etl_reports")

CLEAN_6_FILE = os.path.join(DATA_DIR, "iot_clean_6features.csv")
DB_FILE = os.path.join(DATA_DIR, "traffic_monitor.db")

ML_FEATURES = [
    "flow_pkts_payload.avg",  # Average packet payload size (bytes)
    "id.resp_p",              # Destination port
    "fwd_init_window_size",   # Initial TCP window size
    "flow_pkts_per_sec",      # Flow packet rate (packets/sec)
    "fwd_PSH_flag_count",     # Forward TCP PSH flag count
    "flow_duration",          # Connection duration (seconds)
]
TARGET_COL = "Attack_type"
NORMAL_CLASSES = ["Thing_Speak", "MQTT_Publish", "Wipro_bulb"]


def _log(log, step, reason, before, after):
    """Record what each transformation step did and why it was needed."""
    log.append({
        "step": step,
        "reason": reason,
        "rows_before": int(before),
        "rows_after": int(after),
        "rows_removed": int(before - after),
    })
    print(f"  [{step}] rows: {before:,} -> {after:,}")


# ------------------------------------------------------------------------------
# STEP 1: EXTRACT & VALIDATE
# ------------------------------------------------------------------------------
def extract(source_file=SOURCE_FILE):
    """Read the raw CSV dataset and print record/column counts."""
    print("\n=== STEP 1: EXTRACT ===")
    if not os.path.exists(source_file):
        raise FileNotFoundError(f"Raw dataset not found: {source_file}")

    df = pd.read_csv(source_file)
    print(f"Source file       : {os.path.basename(source_file)}")
    print(f"Number of records : {len(df):,}")
    print(f"Number of columns : {df.shape[1]}")
    return df


def validate_data(df):
    """Run raw data quality checks (missing, infinite, negative, duplicates)."""
    print("\n--- Raw Data Validation ---")
    missing_total = int(df.isna().sum().sum())
    num_cols = df.select_dtypes(include=[np.number]).columns
    inf_total = int(np.isinf(df[num_cols]).sum().sum())
    neg_total = int((df[num_cols] < 0).sum().sum())
    feat_cols = [c for c in df.columns if c != "Unnamed: 0"]
    dup_total = int(df.duplicated(subset=feat_cols).sum())

    print(f"Missing values       : {missing_total}")
    print(f"Infinite values      : {inf_total}")
    print(f"Negative values      : {neg_total}")
    print(f"Exact duplicate rows : {dup_total:,} (excluding index column)")


# ------------------------------------------------------------------------------
# STEP 2: TRANSFORM (Clean -> Enrich -> Select Features -> Generate Reports)
# ------------------------------------------------------------------------------
def t1_drop_unwanted_columns(df, log):
    """Drop non-predictive index artifact and zero-variance constant columns."""
    before = len(df)
    const_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    drop_cols = [c for c in ["Unnamed: 0"] + const_cols if c in df.columns]
    df = df.drop(columns=drop_cols)
    _log(
        log,
        "T1 Drop unwanted columns",
        f"Removed index & constant columns: {', '.join(drop_cols)}",
        before,
        len(df),
    )
    return df


def t2_standardize_text(df, log):
    """Trim whitespace and normalize Zeek '-' placeholder in service."""
    before = len(df)
    for col in ["proto", "service", TARGET_COL]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    if "service" in df.columns:
        df["service"] = df["service"].replace("-", "unknown")
    _log(
        log,
        "T2 Standardize text",
        "Trimmed text columns and mapped Zeek '-' service to 'unknown'",
        before,
        len(df),
    )
    return df


def t3_handle_missing_and_inf(df, log):
    """Replace infinite values with NaN and drop incomplete rows."""
    before = len(df)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna().reset_index(drop=True)
    _log(
        log,
        "T3 Clean missing & inf",
        "Replaced any +/-inf with NaN and dropped incomplete records",
        before,
        len(df),
    )
    return df


def t4_remove_duplicates(df, log):
    """Remove exact duplicate flows to prevent train/test leakage."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    _log(
        log,
        "T4 Remove duplicates",
        "Removed exact duplicate network flows before train/test splitting",
        before,
        len(df),
    )
    return df


def t5_enrich_traffic_labels(df, log):
    """Add traffic_group ('Normal'/'Attack') and binary is_attack flag for analytics."""
    before = len(df)
    df["traffic_group"] = np.where(df[TARGET_COL].isin(NORMAL_CLASSES), "Normal", "Attack")
    df["is_attack"] = (df["traffic_group"] == "Attack").astype(int)
    _log(
        log,
        "T5 Enrich labels",
        "Added traffic_group (Normal/Attack) and binary is_attack indicator",
        before,
        len(df),
    )
    return df


def t6_select_and_split(df, log):
    """Select the 6 key ML predictors and perform a stratified 80/20 split."""
    before = len(df)
    ml_df = df[ML_FEATURES + [TARGET_COL]].copy()

    X = ml_df[ML_FEATURES]
    y = ml_df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    le = LabelEncoder()
    train_df = X_train.copy()
    train_df["target_id"] = le.fit_transform(y_train)
    train_df["Attack_type"] = y_train.values

    test_df = X_test.copy()
    test_df["target_id"] = le.transform(y_test)
    test_df["Attack_type"] = y_test.values

    _log(
        log,
        "T6 Feature selection & split",
        f"Selected 6 ML features and stratified 80/20 split ({len(train_df):,} train / {len(test_df):,} test)",
        before,
        len(ml_df),
    )
    return ml_df, train_df, test_df, le


def generate_reports(full_df, log):
    """Build analytical summary tables from the cleaned & enriched dataset."""
    print("\n--- Generating ETL Analytical Reports ---")
    reports = {}

    # 1. Attack & Normal Class Summary
    vc = full_df[TARGET_COL].value_counts()
    attack_summary = pd.DataFrame({
        "Attack_type": vc.index,
        "traffic_group": ["Normal" if c in NORMAL_CLASSES else "Attack" for c in vc.index],
        "flow_count": vc.values,
        "percentage": (vc.values / len(full_df) * 100).round(2),
    })
    reports["attack_summary_report.csv"] = attack_summary

    # 2. Top 15 Targeted Destination Ports
    top_ports = (
        full_df.groupby("id.resp_p")
        .agg(
            total_flows=(TARGET_COL, "size"),
            attack_flows=("is_attack", "sum"),
            normal_flows=("is_attack", lambda s: int((s == 0).sum())),
            dominant_class=(TARGET_COL, lambda s: s.mode().iloc[0]),
        )
        .sort_values("total_flows", ascending=False)
        .head(15)
        .reset_index()
    )
    reports["top_targeted_ports_report.csv"] = top_ports

    # 3. Protocol & Service Breakdown
    proto_svc = (
        full_df.groupby(["proto", "service", "traffic_group"])
        .size()
        .reset_index(name="flow_count")
        .sort_values("flow_count", ascending=False)
        .reset_index(drop=True)
    )
    reports["protocol_service_report.csv"] = proto_svc

    # 4. Feature Summary for the 6 ML Predictors
    feat_stats = full_df[ML_FEATURES].describe().T.round(4).reset_index()
    feat_stats = feat_stats.rename(columns={"index": "feature"})
    reports["feature_summary_report.csv"] = feat_stats

    # 5. ETL Transformation Audit Log
    reports["transformation_log.csv"] = pd.DataFrame(log)

    for name, table in reports.items():
        print(f"  - {name}: {len(table)} rows")
    return reports


def transform(raw_df):
    """Run validation, T1-T6 transformations, and analytical report generation."""
    print("\n=== STEP 2: TRANSFORM ===")
    validate_data(raw_df)

    log = []
    print("\n--- Transformations ---")
    df = raw_df.copy()
    for step_fn in (
        t1_drop_unwanted_columns,
        t2_standardize_text,
        t3_handle_missing_and_inf,
        t4_remove_duplicates,
        t5_enrich_traffic_labels,
    ):
        df = step_fn(df, log)

    ml_df, train_df, test_df, label_encoder = t6_select_and_split(df, log)
    reports = generate_reports(df, log)

    return {
        "ml_df": ml_df,
        "train_df": train_df,
        "test_df": test_df,
        "label_encoder": label_encoder,
        "reports": reports,
    }


# ------------------------------------------------------------------------------
# STEP 3: LOAD (CSV/Joblib Artifacts + SQLite Warehouse Database)
# ------------------------------------------------------------------------------
def load(bundle):
    """Persist cleaned data, ML splits, reports, and SQLite database tables."""
    print("\n=== STEP 3: LOAD ===")
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(READY_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # 1. Load cleaned 6-feature CSV and train/test ML splits
    bundle["ml_df"].to_csv(CLEAN_6_FILE, index=False)
    bundle["train_df"].to_csv(os.path.join(READY_DIR, "train.csv"), index=False)
    bundle["test_df"].to_csv(os.path.join(READY_DIR, "test.csv"), index=False)
    joblib.dump(
        {
            "features": ML_FEATURES,
            "target_encoder": bundle["label_encoder"],
            "normal_classes": NORMAL_CLASSES,
        },
        os.path.join(READY_DIR, "encoders.joblib"),
    )
    print(f"  Saved {CLEAN_6_FILE}")
    print(f"  Saved train.csv, test.csv & encoders.joblib in {READY_DIR}")

    # 2. Load analytical reports
    for name, table in bundle["reports"].items():
        path = os.path.join(REPORTS_DIR, name)
        table.to_csv(path, index=False)
    print(f"  Saved {len(bundle['reports'])} ETL reports in {REPORTS_DIR}")

    # 3. Load into SQLite analytics database
    db_df = bundle["ml_df"].copy()
    db_df["traffic_group"] = np.where(db_df[TARGET_COL].isin(NORMAL_CLASSES), "Normal", "Attack")

    with sqlite3.connect(DB_FILE) as conn:
        db_df.to_sql("iot_clean_flows", conn, if_exists="replace", index=False)
        bundle["reports"]["attack_summary_report.csv"].to_sql(
            "attack_summary", conn, if_exists="replace", index=False
        )
        bundle["reports"]["top_targeted_ports_report.csv"].to_sql(
            "top_targeted_ports", conn, if_exists="replace", index=False
        )
        bundle["reports"]["transformation_log.csv"].to_sql(
            "etl_transformation_log", conn, if_exists="replace", index=False
        )
    print(f"  Loaded SQLite warehouse DB: {DB_FILE}")


# ------------------------------------------------------------------------------
# PIPELINE ORCHESTRATION
# ------------------------------------------------------------------------------
def run_etl_pipeline():
    """Execute the full Extract -> Transform -> Load workflow."""
    print("=" * 70)
    print(" RT-IoT2022 NETWORK TRAFFIC ETL PIPELINE (TEAM 2)")
    print("=" * 70)
    raw_df = extract()
    transformed = transform(raw_df)
    load(transformed)
    print("\n[SUCCESS] ETL pipeline completed successfully.")


if __name__ == "__main__":
    run_etl_pipeline()
