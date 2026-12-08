# tests/test_lean_analytics.py
"""
Unit tests for Lean Manufacturing tools (OEE, VSM, Line Balancing, What-If Simulation).
"""

import sys
from pathlib import Path
import pytest
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.lean.oee_calculator import compute_station_oee
from src.lean.vsm_generator import generate_value_stream_map
from src.lean.line_balancer import compute_line_balance_metrics, optimize_workload_rebalancing
from src.lean.what_if_simulator import simulate_lean_interventions
from data.synthetic_generator import generate_manufacturing_dataset

def test_oee_calculation():
    # 480 min planned, 40 min breakdown, 40 parts, std 8.0 min, 38 good, 2 defects
    oee = compute_station_oee(
        planned_production_time_min=480.0,
        downtime_min=40.0,
        changeover_time_min=0.0,
        actual_production_qty=40,
        standard_cycle_time_min=8.0,
        good_parts_qty=38,
        defect_qty=2
    )
    # Availability = (480 - 40) / 480 = 440 / 480 = 91.67%
    # Performance = (40 * 8) / 440 = 320 / 440 = 72.73%
    # Quality = 38 / 40 = 95.0%
    assert oee["availability_pct"] == pytest.approx(91.67, abs=0.1)
    assert oee["performance_pct"] == pytest.approx(72.73, abs=0.1)
    assert oee["quality_pct"] == pytest.approx(95.0, abs=0.1)
    expected_oee = (0.9167 * 0.7273 * 0.95) * 100
    assert oee["oee_pct"] == pytest.approx(expected_oee, abs=0.5)

def test_line_balancing_metrics():
    # 6 stations with cycle times: 4.5, 8.0, 6.0, 7.5, 5.5, 4.0
    cts = [4.5, 8.0, 6.0, 7.5, 5.5, 4.0]
    metrics = compute_line_balance_metrics(cts)
    total_ct = sum(cts)  # 35.5
    max_ct = 8.0
    expected_le = (35.5 / (6 * 8.0)) * 100.0  # 73.96%
    assert metrics["line_efficiency_pct"] == pytest.approx(expected_le, abs=0.1)
    assert metrics["balance_delay_pct"] == pytest.approx(100.0 - expected_le, abs=0.1)
    assert metrics["smoothness_index"] > 0

def test_workload_rebalancing_optimization():
    cts = {
        "ST1_RAW_PREP": 4.5,
        "ST2_CNC_MACHINING": 8.5,
        "ST3_GRINDING": 6.0,
        "ST4_INSPECTION": 7.8,
        "ST5_ASSEMBLY": 5.5,
        "ST6_PACKAGING": 4.0
    }
    res = optimize_workload_rebalancing(cts, target_takt_time=7.5)
    assert res["after_metrics"]["line_efficiency_pct"] > res["before_metrics"]["line_efficiency_pct"]
    assert res["throughput_gain_pct"] > 0
    assert len(res["transfers"]) == 2

def test_what_if_simulator():
    baseline_cts = {
        "ST1_RAW_PREP": 4.5, "ST2_CNC_MACHINING": 8.0, "ST3_GRINDING": 6.0,
        "ST4_INSPECTION": 7.5, "ST5_ASSEMBLY": 5.5, "ST6_PACKAGING": 4.0
    }
    baseline_dts = {k: 20.0 for k in baseline_cts}
    res = simulate_lean_interventions(
        baseline_cycle_times=baseline_cts,
        baseline_downtimes=baseline_dts,
        cycle_time_reductions={"ST2_CNC_MACHINING": 0.20, "ST4_INSPECTION": 0.20},
        downtime_reductions={"ST2_CNC_MACHINING": 0.50}
    )
    assert res["improved_shift_output_units"] >= res["baseline_shift_output_units"]
    assert res["revenue_gain_per_shift_usd"] >= 0
    assert res["annual_revenue_gain_usd"] >= 0

