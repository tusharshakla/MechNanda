# tests/test_data_pipeline.py
"""
Unit tests for data generation and feature engineering pipeline.
"""

import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from data.synthetic_generator import generate_manufacturing_dataset
from src.data_pipeline import engineer_manufacturing_features, get_feature_columns

def test_synthetic_data_generation():
    df = generate_manufacturing_dataset(days=2, shifts_per_day=3, hours_per_shift=8)
    assert not df.empty
    assert len(df) == 2 * 3 * 8 * 6  # 288 records (6 stations)
    assert "actual_cycle_time" in df.columns
    assert "machine_utilization_pct" in df.columns
    assert "bottleneck_risk_level" in df.columns
    assert set(df["bottleneck_risk_level"].unique()).issubset({0, 1, 2})

def test_feature_engineering_pipeline():
    df_raw = generate_manufacturing_dataset(days=3, shifts_per_day=3, hours_per_shift=8)
    df_feat = engineer_manufacturing_features(df_raw)
    
    feature_cols = get_feature_columns()
    for col in feature_cols:
        assert col in df_feat.columns, f"Missing feature column: {col}"
        assert not df_feat[col].isnull().any(), f"Column {col} contains NaN values"

    assert "ct_roll_mean_3h" in df_feat.columns
    assert "buffer_growth_rate" in df_feat.columns

