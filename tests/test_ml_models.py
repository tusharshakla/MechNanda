# tests/test_ml_models.py
"""
Unit tests for Machine Learning models and inference engine.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.ml.predictor import BottleneckPredictor
from src.data_pipeline import prepare_train_test_data

@pytest.fixture(scope="module")
def predictor():
    return BottleneckPredictor()

@pytest.fixture(scope="module")
def sample_snapshot():
    _, test_df = prepare_train_test_data()
    latest_ts = test_df["timestamp"].max()
    return test_df[test_df["timestamp"] == latest_ts]

def test_predictor_initialization(predictor):
    assert predictor.rf_model is not None
    assert predictor.xgb_model is not None
    assert predictor.station_model is not None
    assert len(predictor.feature_cols) > 20

def test_inference_workstations(predictor, sample_snapshot):
    results = predictor.predict_workstations(sample_snapshot)
    assert len(results) == 6
    
    for r in results:
        assert r["risk_level"] in [0, 1, 2]
        assert r["prediction"] in ["Normal", "Medium Risk", "High Risk"]
        total_p = r["p_normal"] + r["p_medium"] + r["p_high"]
        assert pytest.approx(total_p, abs=1.5) == 100.0
        assert "forecasted_cycle_time_2h" in r
        assert len(r["kaizen_recommendations"]) > 0

def test_predict_line_bottleneck(predictor, sample_snapshot):
    line_res = predictor.predict_line_bottleneck(sample_snapshot)
    assert "predicted_bottleneck_station_name" in line_res
    assert line_res["probability_pct"] >= 0.0
    assert line_res["probability_pct"] <= 100.0

