"""
Simple Data Cleaning Script for RT-IoT2022 (Best 6 Features + Target)
Team 2 DSA Main Project
"""

import os
import pandas as pd

# 1. File paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_FILE = os.path.join(BASE_DIR, "RT_IOT2022.csv")
if not os.path.exists(RAW_FILE):
    RAW_FILE = os.path.join(os.path.dirname(BASE_DIR), "RT_IOT2022.csv")
OUT_FILE = os.path.join(BASE_DIR, "data", "iot_clean_6features.csv")
os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)

# 2. The 6 best input features + target label
KEEP_COLUMNS = [
    "flow_pkts_payload.avg",  # Average packet payload size (bytes)
    "id.resp_p",              # Destination port
    "fwd_init_window_size",   # Initial TCP window size
    "flow_pkts_per_sec",      # Packet rate (packets/sec)
    "fwd_PSH_flag_count",     # TCP PSH flag count
    "flow_duration",          # Connection duration (seconds)
    "Attack_type",            # Target label (12 classes)
]

# 3. Load raw data
df = pd.read_csv(RAW_FILE)
print("Raw shape:", df.shape)

# 4. Drop useless columns (row index + constant zero column) and duplicate rows
df = df.drop(columns=["Unnamed: 0", "bwd_URG_flag_count"], errors="ignore")
df = df.dropna().drop_duplicates().reset_index(drop=True)

# 5. Keep only the 6 key features + target, and clean label text
df = df[KEEP_COLUMNS].copy()
df["Attack_type"] = df["Attack_type"].astype(str).str.strip()

# 6. Save clean dataset
df.to_csv(OUT_FILE, index=False)
print("Cleaned shape:", df.shape)
print("Saved to:", OUT_FILE)
