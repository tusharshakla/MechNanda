# data/synthetic_generator.py
"""
Physics-Inspired Manufacturing Production Line Data Generator.
Simulates a multi-stage discrete manufacturing line (Automotive Component Production)
consisting of:
1. Raw Material Prep
2. CNC Machining
3. Precision Grinding
4. Quality Inspection & CMM
5. Sub-Assembly & Torquing
6. Packaging & Dispatch

Implements realistic operational dynamics:
- Queueing theory (Little's Law, buffer blocking & starvation)
- Machine breakdowns (MTBF/MTTR Weibull/Exponential distributions)
- Tool degradation & cycle time creep
- Shift variations & operator fatigue
- Theory of Constraints (ToC) dynamic shifting bottleneck detection
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Ensure parent directory is in path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import WORKSTATIONS, RANDOM_SEED, RAW_DATA_DIR, TAKT_TIME_TARGET

def generate_manufacturing_dataset(
    days: int = 120,
    shifts_per_day: int = 3,
    hours_per_shift: int = 8,
    random_seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """
    Generates realistic hourly manufacturing operational logs across all workstations.
    """
    np.random.seed(random_seed)
    
    total_hours = days * shifts_per_day * hours_per_shift
    start_time = datetime(2026, 1, 1, 6, 0, 0)
    
    records = []
    
    # Internal state tracking across time
    station_buffers = {s["id"]: int(s["buffer_capacity"] * 0.4) for s in WORKSTATIONS}
    tool_wear = {s["id"]: 0.0 for s in WORKSTATIONS}
    
    for h in range(total_hours):
        current_time = start_time + timedelta(hours=h)
        shift_idx = (h // hours_per_shift) % shifts_per_day + 1
        shift_name = f"Shift_{shift_idx}"
        hour_of_shift = (h % hours_per_shift) + 1
        
        # Shift fatigue multiplier (Night shift / Shift 3 slightly higher variance)
        shift_efficiency_factor = 1.0
        if shift_idx == 3:
            shift_efficiency_factor = 0.93 + np.random.uniform(-0.04, 0.03)
        elif shift_idx == 2:
            shift_efficiency_factor = 0.97 + np.random.uniform(-0.03, 0.03)
        else:
            shift_efficiency_factor = 1.00 + np.random.uniform(-0.02, 0.03)
            
        # Temporary incident / bottleneck injection (e.g. CMM calibration drift or CNC thermal drift)
        st4_calibration_drift = (h % 96 >= 72)  # Occasional 24-hr degradation cycle at Inspection
        st2_heavy_cut_wear = (h % 140 >= 115)   # Tool wear cycle at CNC
        
        hourly_station_metrics = []
        
        for idx, s in enumerate(WORKSTATIONS):
            s_id = s["id"]
            s_name = s["name"]
            std_ct = s["standard_cycle_time"]
            base_defect = s["base_defect_rate"]
            
            # Tool wear progression
            tool_wear[s_id] += np.random.uniform(0.002, 0.008)
            if tool_wear[s_id] > 1.0 or (h % 72 == 0 and s["type"] == "Machining"):
                tool_wear[s_id] = 0.05  # Tool replaced or sharpened
            
            # Wear impact on cycle time
            wear_penalty = tool_wear[s_id] * 0.15 * std_ct
            
            # Specific bottleneck triggers for realism
            special_penalty = 0.0
            if s_id == "ST4_INSPECTION" and st4_calibration_drift:
                special_penalty = np.random.uniform(1.2, 2.8)  # Inspection bottleneck
            elif s_id == "ST2_CNC_MACHINING" and st2_heavy_cut_wear:
                special_penalty = np.random.uniform(1.0, 2.2)  # CNC machining bottleneck
                
            # Actual average cycle time during this hour
            actual_ct = np.random.normal(std_ct, s["std_deviation"]) + wear_penalty + special_penalty
            actual_ct = max(2.0, actual_ct / max(0.6, shift_efficiency_factor))
            
            # Machine Downtime simulation
            breakdown_prob = 1.0 / (s["mtbf_hours"])
            is_breakdown = np.random.random() < breakdown_prob
            downtime_min = 0.0
            if is_breakdown:
                downtime_min = np.random.exponential(s["mttr_minutes"])
                downtime_min = min(50.0, downtime_min)
            
            # Micro-stoppages and setup/cleaning
            micro_stoppages_min = np.random.exponential(2.5) if not is_breakdown else 0.5
            total_downtime_min = min(55.0, downtime_min + micro_stoppages_min)
            
            # Available production minutes in this hour
            available_prod_time = max(5.0, 60.0 - total_downtime_min)
            
            # Upstream queue & Downstream buffer status
            current_buffer = station_buffers[s_id]
            buffer_capacity = s["buffer_capacity"]
            
            # Inflow from previous station (or raw input)
            if idx == 0:
                inflow_parts = int(np.random.normal(12, 2))
            else:
                prev_id = WORKSTATIONS[idx - 1]["id"]
                # Inflow is what previous station produced
                inflow_parts = hourly_station_metrics[idx - 1]["actual_production_qty"]
            
            station_buffers[s_id] = min(buffer_capacity * 2, current_buffer + inflow_parts)
            
            # Potential parts can process based on available time & cycle time
            max_capacity_parts = int(available_prod_time / actual_ct)
            
            # Waiting time (starvation: waiting for parts from upstream)
            waiting_time_min = 0.0
            if station_buffers[s_id] < 2:
                waiting_time_min = np.random.uniform(5.0, 20.0)
                
            # Blocked time (downstream station buffer full)
            blocked_time_min = 0.0
            if idx < len(WORKSTATIONS) - 1:
                next_id = WORKSTATIONS[idx + 1]["id"]
                next_capacity = WORKSTATIONS[idx + 1]["buffer_capacity"]
                if station_buffers.get(next_id, 0) >= next_capacity * 0.90:
                    blocked_time_min = np.random.uniform(8.0, 25.0)
                    
            # Effective processing time
            processing_time_min = max(0.0, available_prod_time - waiting_time_min - blocked_time_min)
            actual_produced = int(processing_time_min / actual_ct)
            actual_produced = min(actual_produced, station_buffers[s_id])
            
            # Deduct processed parts from current buffer
            station_buffers[s_id] = max(0, station_buffers[s_id] - actual_produced)
            
            # Defects and Scrap
            defect_rate = base_defect * (1.0 + (tool_wear[s_id] * 2.0))
            if is_breakdown or special_penalty > 0:
                defect_rate += 0.02
            defect_qty = np.random.binomial(actual_produced, min(0.15, defect_rate))
            rework_qty = int(defect_qty * np.random.uniform(0.4, 0.7))
            scrap_qty = defect_qty - rework_qty
            good_parts_qty = actual_produced - scrap_qty
            
            # Planned production target for the hour based on Takt Time (7.5 min = 8 parts/hr)
            planned_production_qty = int(60.0 / TAKT_TIME_TARGET)
            
            # OEE Elements:
            # 1. Availability = (Planned Time - Downtime) / Planned Time
            availability = max(0.0, min(1.0, (60.0 - total_downtime_min) / 60.0))
            # 2. Performance = (Actual Cycle Time standard * Actual Produced) / Operating Time
            operating_time = max(1.0, 60.0 - total_downtime_min)
            performance = max(0.0, min(1.2, (actual_produced * std_ct) / operating_time))
            # 3. Quality = Good Parts / Total Produced
            quality = (good_parts_qty / actual_produced) if actual_produced > 0 else 1.0
            oee = availability * performance * quality
            
            # Machine Utilization
            machine_utilization = min(1.0, (processing_time_min + blocked_time_min) / 60.0)
            
            # Operator Efficiency
            operator_efficiency = min(1.15, max(0.70, shift_efficiency_factor + np.random.uniform(-0.05, 0.05)))
            
            # Changeover time (tool / die setup every 36-48 hrs)
            changeover_time_min = 0.0
            if h % 40 == (idx * 5):
                changeover_time_min = np.random.uniform(10.0, 25.0)
                
            buffer_fill_pct = min(100.0, (station_buffers[s_id] / buffer_capacity) * 100.0)
            
            station_record = {
                "timestamp": current_time,
                "shift": shift_name,
                "hour_of_shift": hour_of_shift,
                "workstation_id": s_id,
                "workstation_name": s_name,
                "workstation_type": s["type"],
                "standard_cycle_time": std_ct,
                "actual_cycle_time": round(actual_ct, 2),
                "processing_time_min": round(processing_time_min, 2),
                "downtime_min": round(total_downtime_min, 2),
                "waiting_time_min": round(waiting_time_min, 2),
                "blocked_time_min": round(blocked_time_min, 2),
                "planned_production_qty": planned_production_qty,
                "actual_production_qty": actual_produced,
                "good_parts_qty": good_parts_qty,
                "defect_qty": defect_qty,
                "scrap_qty": scrap_qty,
                "rework_qty": rework_qty,
                "buffer_level_qty": station_buffers[s_id],
                "buffer_fill_pct": round(buffer_fill_pct, 1),
                "machine_utilization_pct": round(machine_utilization * 100.0, 1),
                "operator_efficiency_pct": round(operator_efficiency * 100.0, 1),
                "changeover_time_min": round(changeover_time_min, 1),
                "availability_pct": round(availability * 100.0, 1),
                "performance_pct": round(performance * 100.0, 1),
                "quality_pct": round(quality * 100.0, 1),
                "oee_pct": round(oee * 100.0, 1)
            }
            hourly_station_metrics.append(station_record)
            records.append(station_record)
            
    df = pd.DataFrame(records)
    
    # -------------------------------------------------------------
    # Multi-Criteria Bottleneck Ground Truth Labeling
    # -------------------------------------------------------------
    print("Assigning Theory-of-Constraints bottleneck labels...")
    
    # Vectorized severity calculation
    df["severity_score"] = (
        (df["actual_cycle_time"] / df["standard_cycle_time"]) * 0.35 +
        (df["machine_utilization_pct"] / 100.0) * 0.30 +
        (df["waiting_time_min"] / 60.0) * 0.15 +
        (df["blocked_time_min"] / 60.0) * 0.10 +
        (df["buffer_fill_pct"] / 100.0) * 0.10
    )
    
    # Identify system bottleneck per timestamp (highest severity score at that hour)
    idx_max = df.groupby("timestamp")["severity_score"].idxmax()
    system_bn_series = df.loc[idx_max, ["timestamp", "workstation_id"]].set_index("timestamp")["workstation_id"]
    df["system_bottleneck_station"] = df["timestamp"].map(system_bn_series)
    df["is_current_bottleneck"] = (df["workstation_id"] == df["system_bottleneck_station"]).astype(int)
    
    # Risk classification:
    # High Risk (2): Either system bottleneck or severity >= 0.84 (critical stress)
    # Medium Risk (1): Severity between 0.74 and 0.84 (warning zone / creeping delay)
    # Normal (0): Severity < 0.74
    conditions = [
        (df["is_current_bottleneck"] == 1) | (df["severity_score"] >= 0.84),
        df["severity_score"] >= 0.74
    ]
    choices = [2, 1]
    df["bottleneck_risk_level"] = np.select(conditions, choices, default=0).astype(int)
    
    # -------------------------------------------------------------
    # Create Future Lead Targets (Predict 2 hours in advance)
    # -------------------------------------------------------------
    df = df.sort_values(["workstation_id", "timestamp"]).reset_index(drop=True)
    
    # Shift targets backwards by 2 hours within each workstation
    df["future_bottleneck_risk_2h"] = df.groupby("workstation_id")["bottleneck_risk_level"].shift(-2)
    df["future_is_bottleneck_2h"] = df.groupby("workstation_id")["is_current_bottleneck"].shift(-2)
    df["future_bottleneck_station_2h"] = df.groupby("workstation_id")["system_bottleneck_station"].shift(-2)
    
    # Fill tail values within workstation
    df["future_bottleneck_risk_2h"] = df.groupby("workstation_id")["future_bottleneck_risk_2h"].transform(lambda s: s.ffill().bfill()).fillna(0).astype(int)
    df["future_is_bottleneck_2h"] = df.groupby("workstation_id")["future_is_bottleneck_2h"].transform(lambda s: s.ffill().bfill()).fillna(0).astype(int)
    df["future_bottleneck_station_2h"] = df.groupby("workstation_id")["future_bottleneck_station_2h"].transform(lambda s: s.ffill().bfill()).fillna("ST2_CNC_MACHINING")
    
    # Drop temporary severity score if not needed, or keep for analysis
    df = df.sort_values(["timestamp", "workstation_id"]).reset_index(drop=True)
    
    return df

if __name__ == "__main__":
    print("Simulating Automotive Production Line discrete events...")
    df_raw = generate_manufacturing_dataset(days=90)
    output_path = RAW_DATA_DIR / "automotive_production_logs.csv"
    df_raw.to_csv(output_path, index=False)
    print(f"Successfully generated {len(df_raw):,} records.")
    print(f"Data saved to: {output_path}")
    print("\nSample records:")
    print(df_raw[["timestamp", "workstation_name", "actual_cycle_time", "machine_utilization_pct", "bottleneck_risk_level", "system_bottleneck_station"]].head(10))
