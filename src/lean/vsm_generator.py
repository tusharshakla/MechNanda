# src/lean/vsm_generator.py
"""
Automated Value Stream Mapping (VSM) Engine.
Calculates:
- Takt Time vs Station Cycle Time
- Value-Added (VA) Time vs Non-Value-Added (NVA) Time
- Production Lead Time (PLT) via Little's Law
- Value-Added Ratio (VAR %)
- WIP Buffer Inventory Accumulation
- VSM Timeline Ladder data for Visualization
"""

from typing import Dict, Any, List
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import WORKSTATIONS, TAKT_TIME_TARGET

def generate_value_stream_map(
    station_metrics_df: pd.DataFrame,
    customer_demand_units_per_day: float = 240.0,
    working_hours_per_day: float = 24.0
) -> Dict[str, Any]:
    """
    Constructs an automated Value Stream Map based on current or recent production logs.
    """
    # 1. Takt Time Calculation
    # Takt Time = Net Available Operating Time / Customer Demand
    available_time_seconds = working_hours_per_day * 3600.0
    takt_time_seconds = available_time_seconds / customer_demand_units_per_day
    takt_time_min = takt_time_seconds / 60.0  # e.g., 6.0 min/unit
    
    # 2. Extract Station-level Cycle Times, Uptime %, Changeovers, and WIP Buffers
    vsm_nodes = []
    total_va_time_min = 0.0
    total_wip_units = 0
    total_inventory_lead_time_min = 0.0
    
    # Average across stations in the dataset
    grouped = station_metrics_df.groupby("workstation_id").agg({
        "actual_cycle_time": "mean",
        "standard_cycle_time": "first",
        "buffer_level_qty": "mean",
        "downtime_min": "mean",
        "changeover_time_min": "mean",
        "availability_pct": "mean",
        "defect_rate_pct": "mean",
        "workstation_name": "first"
    }).reset_index()
    
    # Sort stations in operational sequence
    station_seq = {s["id"]: idx for idx, s in enumerate(WORKSTATIONS)}
    grouped["seq"] = grouped["workstation_id"].map(station_seq)
    grouped = grouped.sort_values("seq").reset_index(drop=True)
    
    for _, row in grouped.iterrows():
        ct = float(row["actual_cycle_time"])
        wip_in_buffer = float(row["buffer_level_qty"])
        uptime_pct = float(row["availability_pct"])
        co_time = float(row["changeover_time_min"])
        defect_pct = float(row["defect_rate_pct"])
        st_id = row["workstation_id"]
        st_name = row["workstation_name"]
        
        # Non-Value-Added Time in Buffer (Waiting time)
        # Little's Law: Waiting Time = WIP / Station Throughput Rate
        throughput_parts_per_min = 1.0 / max(0.5, ct)
        buffer_wait_time_min = wip_in_buffer / throughput_parts_per_min
        
        total_va_time_min += ct
        total_wip_units += int(wip_in_buffer)
        total_inventory_lead_time_min += buffer_wait_time_min
        
        is_takt_exceeded = ct > takt_time_min
        
        vsm_nodes.append({
            "workstation_id": st_id,
            "workstation_name": st_name,
            "cycle_time_min": round(ct, 2),
            "standard_cycle_time_min": round(float(row["standard_cycle_time"]), 2),
            "takt_time_min": round(takt_time_min, 2),
            "is_takt_exceeded": is_takt_exceeded,
            "takt_delta_min": round(ct - takt_time_min, 2),
            "uptime_pct": round(uptime_pct, 1),
            "changeover_min": round(co_time, 1),
            "defect_pct": round(defect_pct, 2),
            "wip_buffer_units": int(wip_in_buffer),
            "buffer_lead_time_min": round(buffer_wait_time_min, 1)
        })
        
    # Production Lead Time (PLT) = Total Buffer Waiting Time + Total Processing Time
    production_lead_time_min = total_inventory_lead_time_min + total_va_time_min
    production_lead_time_hours = production_lead_time_min / 60.0
    
    # Value Added Ratio (VAR %)
    # World class VSM benchmark: Most traditional manufacturing lines have VAR < 5% due to inventory waste!
    value_added_ratio_pct = (
        (total_va_time_min / production_lead_time_min) * 100.0
        if production_lead_time_min > 0 else 0.0
    )
    
    return {
        "takt_time_min": round(takt_time_min, 2),
        "total_va_time_min": round(total_va_time_min, 2),
        "total_nva_time_min": round(total_inventory_lead_time_min, 2),
        "production_lead_time_min": round(production_lead_time_min, 2),
        "production_lead_time_hours": round(production_lead_time_hours, 2),
        "value_added_ratio_pct": round(value_added_ratio_pct, 2),
        "total_wip_units": total_wip_units,
        "nodes": vsm_nodes
    }

if __name__ == "__main__":
    from data.synthetic_generator import generate_manufacturing_dataset
    df_sample = generate_manufacturing_dataset(days=2)
    vsm_res = generate_value_stream_map(df_sample)
    print("Automated Value Stream Map Summary:")
    print(f"  Takt Time: {vsm_res['takt_time_min']} min")
    print(f"  Total VA Time: {vsm_res['total_va_time_min']} min")
    print(f"  Total NVA Time: {vsm_res['total_nva_time_min']} min")
    print(f"  Production Lead Time: {vsm_res['production_lead_time_hours']} hours")
    print(f"  Value-Added Ratio (VAR): {vsm_res['value_added_ratio_pct']}%")
