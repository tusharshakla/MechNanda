# src/data_pipeline.py
"""
Data Preprocessing & Industrial Feature Engineering Pipeline.
Transforms raw shop-floor time-series logs into feature-engineered representations
optimized for Machine Learning bottleneck classification and early warning forecasting.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Tuple, List

# Ensure parent directory is in path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, WORKSTATIONS

def engineer_manufacturing_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes domain-specific manufacturing features including rolling statistics,
    queueing metrics, cycle time variance, and upstream-downstream coupling.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["workstation_id", "timestamp"]).reset_index(drop=True)
    
    # 1. Operational Ratios
    df["cycle_time_ratio"] = df["actual_cycle_time"] / df["standard_cycle_time"]
    df["cycle_time_delta"] = df["actual_cycle_time"] - df["standard_cycle_time"]
    df["waiting_ratio"] = df["waiting_time_min"] / 60.0
    df["blocked_ratio"] = df["blocked_time_min"] / 60.0
    df["downtime_ratio"] = df["downtime_min"] / 60.0
    
    # Quality & Defect Rate
    df["defect_rate_pct"] = np.where(
        df["actual_production_qty"] > 0,
        (df["defect_qty"] / df["actual_production_qty"]) * 100.0,
        0.0
    )
    
    # Workstation sequence index
    station_order = {s["id"]: idx + 1 for idx, s in enumerate(WORKSTATIONS)}
    df["station_sequence"] = df["workstation_id"].map(station_order)
    
    # 2. Rolling Window Features per Workstation (Temporal Trends)
    for window in [3, 6]:
        # Rolling average cycle time
        df[f"ct_roll_mean_{window}h"] = (
            df.groupby("workstation_id")["actual_cycle_time"]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
        # Rolling cycle time std dev (process volatility)
        df[f"ct_roll_std_{window}h"] = (
            df.groupby("workstation_id")["actual_cycle_time"]
            .transform(lambda x: x.rolling(window, min_periods=1).std().fillna(0))
        )
        # Rolling machine utilization
        df[f"util_roll_mean_{window}h"] = (
            df.groupby("workstation_id")["machine_utilization_pct"]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
        # Rolling waiting time
        df[f"waiting_roll_mean_{window}h"] = (
            df.groupby("workstation_id")["waiting_time_min"]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
        # Rolling downtime accumulation
        df[f"downtime_roll_sum_{window}h"] = (
            df.groupby("workstation_id")["downtime_min"]
            .transform(lambda x: x.rolling(window, min_periods=1).sum())
        )

    # 3. Acceleration / Momentum (Is cycle time or waiting time rising rapidly?)
    df["ct_momentum_3h"] = df["actual_cycle_time"] - df["ct_roll_mean_3h"]
    df["waiting_momentum_3h"] = df["waiting_time_min"] - df["waiting_roll_mean_3h"]
    df["buffer_growth_rate"] = df.groupby("workstation_id")["buffer_level_qty"].diff().fillna(0)
    
    # 4. Shift & Temporal Encodings
    shift_map = {"Shift_1": 1, "Shift_2": 2, "Shift_3": 3}
    df["shift_num"] = df["shift"].map(shift_map)
    df["is_night_shift"] = (df["shift_num"] == 3).astype(int)
    
    # Sort back chronologically
    df = df.sort_values(["timestamp", "station_sequence"]).reset_index(drop=True)
    return df

def get_feature_columns() -> List[str]:
    """
    Returns list of predictor feature columns used by ML models.
    """
    return [
        "station_sequence",
        "standard_cycle_time",
        "actual_cycle_time",
        "cycle_time_ratio",
        "cycle_time_delta",
        "processing_time_min",
        "downtime_min",
        "waiting_time_min",
        "blocked_time_min",
        "buffer_level_qty",
        "buffer_fill_pct",
        "buffer_growth_rate",
        "machine_utilization_pct",
        "operator_efficiency_pct",
        "defect_rate_pct",
        "availability_pct",
        "performance_pct",
        "quality_pct",
        "oee_pct",
        "ct_roll_mean_3h",
        "ct_roll_std_3h",
        "util_roll_mean_3h",
        "waiting_roll_mean_3h",
        "downtime_roll_sum_3h",
        "ct_roll_mean_6h",
        "util_roll_mean_6h",
        "ct_momentum_3h",
        "waiting_momentum_3h",
        "shift_num",
        "hour_of_shift",
        "is_night_shift"
    ]

def prepare_train_test_data(
    train_ratio: float = 0.80
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads raw dataset, performs feature engineering, and performs chronological train/test split.
    """
    raw_path = RAW_DATA_DIR / "automotive_production_logs.csv"
    if not raw_path.exists():
        from data.synthetic_generator import generate_manufacturing_dataset
        print("Raw dataset not found. Generating now...")
        df_raw = generate_manufacturing_dataset(days=90)
        df_raw.to_csv(raw_path, index=False)
    else:
        df_raw = pd.read_csv(raw_path)
        
    print(f"Engineering domain features for {len(df_raw):,} records...")
    df_engineered = engineer_manufacturing_features(df_raw)
    
    # Save engineered dataset
    processed_path = PROCESSED_DATA_DIR / "engineered_production_features.csv"
    df_engineered.to_csv(processed_path, index=False)
    print(f"Processed dataset saved to: {processed_path}")
    
    # Chronological Train-Test Split (e.g. 80% train, 20% test)
    timestamps = df_engineered["timestamp"].drop_duplicates().sort_values().values
    split_idx = int(len(timestamps) * train_ratio)
    split_timestamp = timestamps[split_idx]
    
    train_df = df_engineered[df_engineered["timestamp"] < split_timestamp].copy()
    test_df = df_engineered[df_engineered["timestamp"] >= split_timestamp].copy()
    
    print(f"Train records: {len(train_df):,} | Test records: {len(test_df):,}")
    return train_df, test_df

if __name__ == "__main__":
    train_df, test_df = prepare_train_test_data()
    print("Features engineered successfully.")
    print(f"Feature count: {len(get_feature_columns())}")
    print(f"Target distribution (Train Risk Levels):\n{train_df['future_bottleneck_risk_2h'].value_counts(normalize=True)}")

