# src/lean/what_if_simulator.py
"""
What-If Lean Intervention Simulator.
Evaluates the impact of proposed Lean Manufacturing optimizations:
- Cycle time reduction via line balancing / automation
- Downtime reduction via TPM
- Changeover reduction via SMED
- Additional manpower / assistant operator allocation
- Buffer resizing
Outputs projected throughput, OEE, WIP reduction, and financial impact.
"""

from typing import Dict, Any, List
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import WORKSTATIONS, TAKT_TIME_TARGET

def simulate_lean_interventions(
    baseline_cycle_times: Dict[str, float],
    baseline_downtimes: Dict[str, float],
    cycle_time_reductions: Dict[str, float] = None,   # percentage reduction e.g. {"ST4_INSPECTION": 0.20}
    downtime_reductions: Dict[str, float] = None,     # percentage reduction e.g. {"ST2_CNC_MACHINING": 0.50}
    added_operators: Dict[str, int] = None,           # additional operators e.g. {"ST4_INSPECTION": 1}
    shift_hours: float = 8.0,
    unit_revenue_usd: float = 85.0
) -> Dict[str, Any]:
    """
    Simulates shop-floor performance under user-specified Lean interventions.
    """
    cycle_time_reductions = cycle_time_reductions or {}
    downtime_reductions = downtime_reductions or {}
    added_operators = added_operators or {}
    
    total_shift_minutes = shift_hours * 60.0
    
    stations_baseline = []
    stations_improved = []
    
    # 1. Baseline Run
    for s in WORKSTATIONS:
        s_id = s["id"]
        base_ct = baseline_cycle_times.get(s_id, s["standard_cycle_time"])
        base_dt = baseline_downtimes.get(s_id, 20.0)
        
        # Effective operating minutes in shift
        op_time = max(10.0, total_shift_minutes - base_dt)
        # Potential capacity units
        capacity_units = int(op_time / max(1.0, base_ct))
        
        stations_baseline.append({
            "workstation_id": s_id,
            "workstation_name": s["name"],
            "cycle_time": base_ct,
            "downtime_min": base_dt,
            "capacity_units": capacity_units
        })
        
    # Baseline line throughput is dictated by minimum station capacity (bottleneck)
    baseline_capacities = [st["capacity_units"] for st in stations_baseline]
    baseline_shift_output = min(baseline_capacities)
    baseline_bottleneck_idx = np.argmin(baseline_capacities)
    baseline_bottleneck_name = stations_baseline[baseline_bottleneck_idx]["workstation_name"]
    
    # 2. Improved Run with Interventions
    for s in WORKSTATIONS:
        s_id = s["id"]
        base_ct = baseline_cycle_times.get(s_id, s["standard_cycle_time"])
        base_dt = baseline_downtimes.get(s_id, 20.0)
        
        # Apply cycle time reduction
        ct_mod = cycle_time_reductions.get(s_id, 0.0)
        improved_ct = base_ct * (1.0 - ct_mod)
        
        # Additional operator effect (e.g. 1 extra assistant reduces cycle time by additional 18%)
        extra_ops = added_operators.get(s_id, 0)
        if extra_ops > 0:
            improved_ct = improved_ct / (1.0 + (extra_ops * 0.35))
            
        # Apply downtime reduction (TPM / maintenance)
        dt_mod = downtime_reductions.get(s_id, 0.0)
        improved_dt = base_dt * (1.0 - dt_mod)
        
        op_time = max(10.0, total_shift_minutes - improved_dt)
        capacity_units = int(op_time / max(1.0, improved_ct))
        
        stations_improved.append({
            "workstation_id": s_id,
            "workstation_name": s["name"],
            "cycle_time": round(improved_ct, 2),
            "downtime_min": round(improved_dt, 1),
            "capacity_units": capacity_units,
            "ct_delta_pct": round(-ct_mod * 100.0, 1),
            "dt_delta_pct": round(-dt_mod * 100.0, 1)
        })
        
    improved_capacities = [st["capacity_units"] for st in stations_improved]
    improved_shift_output = min(improved_capacities)
    improved_bottleneck_idx = np.argmin(improved_capacities)
    improved_bottleneck_name = stations_improved[improved_bottleneck_idx]["workstation_name"]
    
    # Differential KPIs
    output_gain_units = improved_shift_output - baseline_shift_output
    output_gain_pct = (output_gain_units / baseline_shift_output) * 100.0 if baseline_shift_output > 0 else 0.0
    
    # Economic impact (per shift and annualized across 3 shifts * 300 days)
    revenue_gain_per_shift = output_gain_units * unit_revenue_usd
    annual_revenue_gain = revenue_gain_per_shift * 3 * 300
    
    # WIP reduction estimate (proportional to cycle time reduction at bottleneck)
    wip_reduction_pct = min(45.0, max(5.0, output_gain_pct * 1.4))
    
    # Line Efficiency before & after
    cts_before = [st["cycle_time"] for st in stations_baseline]
    cts_after = [st["cycle_time"] for st in stations_improved]
    le_before = (sum(cts_before) / (len(cts_before) * max(cts_before))) * 100.0
    le_after = (sum(cts_after) / (len(cts_after) * max(cts_after))) * 100.0
    
    return {
        "baseline_shift_output_units": baseline_shift_output,
        "improved_shift_output_units": improved_shift_output,
        "output_gain_units": output_gain_units,
        "output_gain_pct": round(output_gain_pct, 2),
        "revenue_gain_per_shift_usd": round(revenue_gain_per_shift, 2),
        "annual_revenue_gain_usd": round(annual_revenue_gain, 2),
        "wip_reduction_pct": round(wip_reduction_pct, 1),
        "line_efficiency_before_pct": round(le_before, 2),
        "line_efficiency_after_pct": round(le_after, 2),
        "baseline_bottleneck": baseline_bottleneck_name,
        "improved_bottleneck": improved_bottleneck_name,
        "stations_comparison": [
            {
                "workstation_id": b["workstation_id"],
                "workstation_name": b["workstation_name"],
                "cycle_time_baseline": round(b["cycle_time"], 2),
                "cycle_time_improved": round(i["cycle_time"], 2),
                "downtime_baseline_min": round(b["downtime_min"], 1),
                "downtime_improved_min": round(i["downtime_min"], 1),
                "capacity_baseline_units": b["capacity_units"],
                "capacity_improved_units": i["capacity_units"]
            }
            for b, i in zip(stations_baseline, stations_improved)
        ]
    }

if __name__ == "__main__":
    baseline_cts = {s["id"]: s["standard_cycle_time"] for s in WORKSTATIONS}
    baseline_dts = {s["id"]: 25.0 for s in WORKSTATIONS}
    
    # Test Kaizen intervention: 20% CT reduction at Inspection + 40% DT reduction at CNC
    sim_res = simulate_lean_interventions(
        baseline_cycle_times=baseline_cts,
        baseline_downtimes=baseline_dts,
        cycle_time_reductions={"ST4_INSPECTION": 0.20, "ST2_CNC_MACHINING": 0.15},
        downtime_reductions={"ST2_CNC_MACHINING": 0.40},
        added_operators={"ST4_INSPECTION": 1}
    )
    print("What-If Simulation Results:")
    print(f"  Shift Output: {sim_res['baseline_shift_output_units']} -> {sim_res['improved_shift_output_units']} units (+{sim_res['output_gain_pct']}%)")
    print(f"  Revenue Gain / Shift: ${sim_res['revenue_gain_per_shift_usd']:,.2f}")
    print(f"  Annual Value Added: ${sim_res['annual_revenue_gain_usd']:,.2f}")
    print(f"  Line Efficiency: {sim_res['line_efficiency_before_pct']}% -> {sim_res['line_efficiency_after_pct']}%")
