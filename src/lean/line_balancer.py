# src/lean/line_balancer.py
"""
Production Line Balancing & Workload Leveling Optimization.
Implements Industrial Engineering Line Balancing Metrics:
- Line Efficiency (LE %)
- Balance Delay (Smoothness Delay %)
- Smoothness Index (SI)
- Automated Workload Leveling & Task Redistribution Optimization
"""

from typing import Dict, Any, List
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import WORKSTATIONS, TAKT_TIME_TARGET

def compute_line_balance_metrics(station_cycle_times: List[float]) -> Dict[str, float]:
    """
    Computes standard Industrial Engineering line balancing metrics.
    LE = sum(CT) / (N * max(CT)) * 100
    Balance Delay = 100 - LE
    Smoothness Index = sqrt(sum((max(CT) - CT_i)^2))
    """
    cts = np.array(station_cycle_times)
    n_stations = len(cts)
    if n_stations == 0:
        return {"line_efficiency_pct": 0.0, "balance_delay_pct": 0.0, "smoothness_index": 0.0}
        
    cycle_time_max = np.max(cts)
    total_work_content = np.sum(cts)
    
    line_efficiency = (total_work_content / (n_stations * cycle_time_max)) * 100.0
    balance_delay = 100.0 - line_efficiency
    smoothness_index = np.sqrt(np.sum((cycle_time_max - cts) ** 2))
    
    return {
        "line_efficiency_pct": round(float(line_efficiency), 2),
        "balance_delay_pct": round(float(balance_delay), 2),
        "smoothness_index": round(float(smoothness_index), 2),
        "cycle_time_max": round(float(cycle_time_max), 2),
        "total_work_content_min": round(float(total_work_content), 2)
    }

def optimize_workload_rebalancing(
    current_cycle_times: Dict[str, float],
    target_takt_time: float = TAKT_TIME_TARGET
) -> Dict[str, Any]:
    """
    Simulates Lean Workload Leveling (Heijunka / Line Balancing)
    by transferring sub-tasks from overloaded bottleneck stations (CNC, Inspection)
    to underutilized adjacent stations (Raw Prep, Packaging).
    """
    original_cts = [current_cycle_times.get(s["id"], s["standard_cycle_time"]) for s in WORKSTATIONS]
    before_metrics = compute_line_balance_metrics(original_cts)
    
    rebalanced_cts = dict(current_cycle_times)
    transfers = []
    
    # 1. Inspection station offloading (e.g. transfer pre-check or deburring check to grinding/prep)
    st4_ct = rebalanced_cts.get("ST4_INSPECTION", 7.5)
    st3_ct = rebalanced_cts.get("ST3_GRINDING", 6.0)
    st1_ct = rebalanced_cts.get("ST1_RAW_PREP", 4.5)
    st6_ct = rebalanced_cts.get("ST6_PACKAGING", 4.0)
    st2_ct = rebalanced_cts.get("ST2_CNC_MACHINING", 8.0)
    st5_ct = rebalanced_cts.get("ST5_ASSEMBLY", 5.5)
    
    # Rebalance CNC: shift rough prep facing / datum milling prep to Raw Prep (-1.2 min from CNC -> +1.2 min to Raw Prep)
    cnc_shift = min(1.3, max(0.5, (st2_ct - target_takt_time) * 0.7))
    rebalanced_cts["ST2_CNC_MACHINING"] = round(st2_ct - cnc_shift, 2)
    rebalanced_cts["ST1_RAW_PREP"] = round(st1_ct + cnc_shift, 2)
    transfers.append({
        "from_station": "ST2_CNC_MACHINING",
        "to_station": "ST1_RAW_PREP",
        "work_content_min": round(cnc_shift, 2),
        "action": "Transfer preliminary datum face milling & rough deburring to Raw Prep station."
    })
    
    # Rebalance Inspection: shift visual cosmetic check and label verification to Packaging station (-1.4 min from Inspection -> +1.4 min to Packaging)
    insp_shift = min(1.5, max(0.6, (st4_ct - target_takt_time) * 0.8))
    rebalanced_cts["ST4_INSPECTION"] = round(st4_ct - insp_shift, 2)
    rebalanced_cts["ST6_PACKAGING"] = round(st6_ct + insp_shift, 2)
    transfers.append({
        "from_station": "ST4_INSPECTION",
        "to_station": "ST6_PACKAGING",
        "work_content_min": round(insp_shift, 2),
        "action": "Shift final visual inspection, barcode scanning, and serial stamping to Packaging station."
    })
    
    after_cts = [rebalanced_cts.get(s["id"], s["standard_cycle_time"]) for s in WORKSTATIONS]
    after_metrics = compute_line_balance_metrics(after_cts)
    
    # Throughput improvement calculation:
    # Throughput is governed by bottleneck station: parts/hr = 60 / max_ct
    uph_before = 60.0 / before_metrics["cycle_time_max"]
    uph_after = 60.0 / after_metrics["cycle_time_max"]
    throughput_gain_pct = ((uph_after - uph_before) / uph_before) * 100.0
    
    station_comparisons = []
    for s in WORKSTATIONS:
        s_id = s["id"]
        c_before = current_cycle_times.get(s_id, s["standard_cycle_time"])
        c_after = rebalanced_cts.get(s_id, s["standard_cycle_time"])
        station_comparisons.append({
            "workstation_id": s_id,
            "workstation_name": s["name"],
            "cycle_time_before": round(c_before, 2),
            "cycle_time_after": round(c_after, 2),
            "delta_min": round(c_after - c_before, 2),
            "takt_target": target_takt_time
        })
        
    return {
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
        "throughput_units_per_hour_before": round(uph_before, 1),
        "throughput_units_per_hour_after": round(uph_after, 1),
        "throughput_gain_pct": round(throughput_gain_pct, 2),
        "efficiency_improvement_pts": round(after_metrics["line_efficiency_pct"] - before_metrics["line_efficiency_pct"], 2),
        "transfers": transfers,
        "station_comparisons": station_comparisons
    }

if __name__ == "__main__":
    current = {
        "ST1_RAW_PREP": 4.5,
        "ST2_CNC_MACHINING": 8.5,
        "ST3_GRINDING": 6.0,
        "ST4_INSPECTION": 7.8,
        "ST5_ASSEMBLY": 5.5,
        "ST6_PACKAGING": 4.0
    }
    res = optimize_workload_rebalancing(current)
    print("Line Balancing Results:")
    print(f"  Line Efficiency Before: {res['before_metrics']['line_efficiency_pct']}% -> After: {res['after_metrics']['line_efficiency_pct']}%")
    print(f"  Throughput Before: {res['throughput_units_per_hour_before']} UPH -> After: {res['throughput_units_per_hour_after']} UPH (+{res['throughput_gain_pct']}%)")
