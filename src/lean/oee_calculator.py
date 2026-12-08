# src/lean/oee_calculator.py
"""
Overall Equipment Effectiveness (OEE) Engine for Lean Manufacturing.
Calculates:
- Availability Rate (A)
- Performance Rate (P)
- Quality Rate (Q)
- Overall Line & Station OEE
- Six Big Losses Breakdown (Equipment Failure, Setup/Adjustments, Idling/Minor Stops,
  Reduced Speed, Process Defects, Reduced Yield)
- World-Class Lean Benchmark Comparison (Target: 85%)
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np

def compute_station_oee(
    planned_production_time_min: float,
    downtime_min: float,
    changeover_time_min: float,
    actual_production_qty: int,
    standard_cycle_time_min: float,
    good_parts_qty: int,
    defect_qty: int
) -> Dict[str, Any]:
    """
    Computes rigorous OEE metrics for an individual workstation.
    """
    # 1. Availability Calculation
    total_unplanned_loss_min = downtime_min + changeover_time_min
    operating_time_min = max(0.0, planned_production_time_min - total_unplanned_loss_min)
    availability = (
        operating_time_min / planned_production_time_min
        if planned_production_time_min > 0 else 0.0
    )
    availability = min(1.0, max(0.0, availability))
    
    # 2. Performance Calculation
    ideal_run_time_min = actual_production_qty * standard_cycle_time_min
    performance = (
        ideal_run_time_min / operating_time_min
        if operating_time_min > 0 else 0.0
    )
    # Cap performance at 1.05 for realistic shop-floor bounds
    performance = min(1.05, max(0.0, performance))
    
    # 3. Quality Calculation
    total_parts = good_parts_qty + defect_qty
    quality = (good_parts_qty / total_parts) if total_parts > 0 else 1.0
    quality = min(1.0, max(0.0, quality))
    
    # 4. Overall OEE
    oee = availability * performance * quality
    
    # Classification vs World Class Lean
    if oee >= 0.85:
        lean_status = "World Class (≥85%)"
    elif oee >= 0.70:
        lean_status = "Typical Industrial Standard (70-85%)"
    elif oee >= 0.55:
        lean_status = "Needs Improvement (55-70%)"
    else:
        lean_status = "Critical Underperformance (<55%)"
        
    # Six Big Losses Quantification (in minutes)
    losses = {
        "equipment_failure_min": round(downtime_min, 1),
        "setup_and_adjustments_min": round(changeover_time_min, 1),
        "speed_loss_and_minor_stops_min": round(max(0.0, operating_time_min - ideal_run_time_min), 1),
        "quality_defects_min": round(defect_qty * standard_cycle_time_min, 1)
    }
    
    return {
        "availability_pct": round(availability * 100.0, 2),
        "performance_pct": round(performance * 100.0, 2),
        "quality_pct": round(quality * 100.0, 2),
        "oee_pct": round(oee * 100.0, 2),
        "operating_time_min": round(operating_time_min, 1),
        "planned_time_min": round(planned_production_time_min, 1),
        "lean_status": lean_status,
        "six_big_losses": losses
    }

def calculate_line_oee_summary(df_recent: pd.DataFrame) -> Dict[str, Any]:
    """
    Aggregates recent manufacturing logs to calculate station-wise and line-wide OEE.
    """
    summary = {}
    stations = df_recent["workstation_id"].unique()
    
    line_avail_list = []
    line_perf_list = []
    line_qual_list = []
    line_oee_list = []
    
    station_summaries = []
    
    for st_id in stations:
        st_data = df_recent[df_recent["workstation_id"] == st_id]
        
        total_planned_time = len(st_data) * 60.0  # 60 min per hourly record
        total_downtime = st_data["downtime_min"].sum()
        total_changeover = st_data["changeover_time_min"].sum()
        total_produced = st_data["actual_production_qty"].sum()
        std_ct = st_data["standard_cycle_time"].iloc[0]
        total_good = st_data["good_parts_qty"].sum()
        total_defects = st_data["defect_qty"].sum()
        st_name = st_data["workstation_name"].iloc[0]
        
        metrics = compute_station_oee(
            planned_production_time_min=total_planned_time,
            downtime_min=total_downtime,
            changeover_time_min=total_changeover,
            actual_production_qty=total_produced,
            standard_cycle_time_min=std_ct,
            good_parts_qty=total_good,
            defect_qty=total_defects
        )
        
        metrics["workstation_id"] = st_id
        metrics["workstation_name"] = st_name
        metrics["total_produced"] = int(total_produced)
        metrics["total_good"] = int(total_good)
        metrics["total_defects"] = int(total_defects)
        
        station_summaries.append(metrics)
        line_avail_list.append(metrics["availability_pct"])
        line_perf_list.append(metrics["performance_pct"])
        line_qual_list.append(metrics["quality_pct"])
        line_oee_list.append(metrics["oee_pct"])
        
    line_avg_avail = np.mean(line_avail_list)
    line_avg_perf = np.mean(line_perf_list)
    line_avg_qual = np.mean(line_qual_list)
    line_avg_oee = np.mean(line_oee_list)
    
    return {
        "line_availability_pct": round(float(line_avg_avail), 2),
        "line_performance_pct": round(float(line_avg_perf), 2),
        "line_quality_pct": round(float(line_avg_qual), 2),
        "line_oee_pct": round(float(line_avg_oee), 2),
        "stations": station_summaries
    }

if __name__ == "__main__":
    test_metrics = compute_station_oee(
        planned_production_time_min=480,
        downtime_min=30,
        changeover_time_min=15,
        actual_production_qty=50,
        standard_cycle_time_min=8.0,
        good_parts_qty=48,
        defect_qty=2
    )
    print("Sample Station OEE Analysis:")
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")

