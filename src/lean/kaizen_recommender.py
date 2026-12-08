# src/lean/kaizen_recommender.py
"""
Intelligent Prescriptive Kaizen & Lean Action Recommendation Engine.
Analyzes machine learning bottleneck predictions, root-cause diagnostic metrics,
and operational anomalies to prescribe structured Lean Manufacturing countermeasures:
- Kaizen Continuous Improvement Actions
- 5S Workplace Standardization
- Single-Minute Exchange of Die (SMED) Setup Reduction
- Total Productive Maintenance (TPM)
- Poka-Yoke (Mistake Proofing)
- Line Balancing / Workload Leveling (Heijunka)
"""

from typing import Dict, Any, List
import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import TAKT_TIME_TARGET

def generate_kaizen_recommendations(
    station_data: Dict[str, Any],
    risk_level: int,
    risk_label: str,
    future_prob: float = 0.0
) -> List[Dict[str, Any]]:
    """
    Generates tailored Lean & Kaizen countermeasures based on workstation diagnostics.
    """
    recommendations = []
    
    st_id = station_data.get("workstation_id", "")
    st_name = station_data.get("workstation_name", "Workstation")
    ct = float(station_data.get("actual_cycle_time", 0.0))
    std_ct = float(station_data.get("standard_cycle_time", 0.0))
    downtime = float(station_data.get("downtime_min", 0.0))
    buffer_fill = float(station_data.get("buffer_fill_pct", 0.0))
    defect_rate = float(station_data.get("defect_rate_pct", 0.0))
    waiting_time = float(station_data.get("waiting_time_min", 0.0))
    blocked_time = float(station_data.get("blocked_time_min", 0.0))
    oee = float(station_data.get("oee_pct", 0.0))
    
    # 1. Critical Cycle Time Bottleneck (Exceeding Takt Time)
    if ct > TAKT_TIME_TARGET or ct > (std_ct * 1.15):
        ct_over = round(ct - TAKT_TIME_TARGET, 2)
        recommendations.append({
            "category": "Workload & Line Balancing",
            "lean_tool": "Heijunka & Standardized Work",
            "priority": "CRITICAL" if risk_level == 2 else "HIGH",
            "diagnosis": f"{st_name} cycle time ({ct:.1f} min) exceeds customer Takt Time ({TAKT_TIME_TARGET:.1f} min) by +{ct_over} min.",
            "action": (
                "Conduct Time-Motion study using Yamazumi charts. Split non-core tasks "
                "(e.g., pre-gauging, part de-burring, or serial stamping) and offload to adjacent stations. "
                "Deploy dynamic assistant operator during peak shifts."
            ),
            "expected_impact": f"Projected cycle time reduction of 15-25% (~{ct_over:.1f} min), matching Takt Time."
        })
        
    # 2. High Downtime / Unplanned Breakdowns
    if downtime >= 15.0 or station_data.get("availability_pct", 100.0) < 75.0:
        recommendations.append({
            "category": "Equipment Reliability",
            "lean_tool": "TPM (Total Productive Maintenance)",
            "priority": "HIGH",
            "diagnosis": f"{st_name} experienced {downtime:.1f} min downtime/hour (Availability < 75%).",
            "action": (
                "Initiate Autonomous Maintenance (Jishu Hozen). Operators perform daily cleaning, lubrication, "
                "and sensory inspection. Install condition-monitoring vibration/thermal sensors to alert on bearing wear."
            ),
            "expected_impact": "Reduces unplanned breakdowns by 40%, restoring machine availability above 90%."
        })
        
    # 3. Buffer Saturation & Upstream Blocking
    if buffer_fill >= 80.0 or blocked_time >= 10.0:
        recommendations.append({
            "category": "Flow & WIP Elimination",
            "lean_tool": "Kanban & Pull System (FIFO)",
            "priority": "HIGH",
            "diagnosis": f"Buffer fill level reached {buffer_fill:.1f}% with {blocked_time:.1f} min blocked time, causing WIP congestion.",
            "action": (
                "Establish strict Kanban buffer limits (CONWIP). When downstream queue exceeds 75% capacity, "
                "automatically trigger upstream throttle. Implement visual floor markings and Andon alert."
            ),
            "expected_impact": "Lowers inventory holding by 35% and prevents catastrophic upstream line stops."
        })
        
    # 4. Excessive Waiting Time (Starvation)
    if waiting_time >= 12.0:
        recommendations.append({
            "category": "Material Flow & Logistics",
            "lean_tool": "Mizusumashi (Water Spider) & 5S",
            "priority": "MEDIUM",
            "diagnosis": f"Station starved with {waiting_time:.1f} min waiting time per hour due to delayed parts delivery.",
            "action": (
                "Assign a dedicated internal logistics handler (Water Spider) for synchronized kit replenishment. "
                "Implement shadow boards and point-of-use tooling under 5S Seiton."
            ),
            "expected_impact": "Cuts non-value-added waiting time by >60%."
        })
        
    # 5. Elevated Quality Defect Rate
    if defect_rate >= 2.0:
        recommendations.append({
            "category": "Quality Assurance",
            "lean_tool": "Poka-Yoke (Mistake-Proofing) & Jidoka",
            "priority": "HIGH",
            "diagnosis": f"Defect rate reached {defect_rate:.2f}%, generating scrap and rework loops.",
            "action": (
                "Install optical guide sensors or go/no-go limit switches (Poka-Yoke) to physically prevent "
                "misaligned part clamping. Establish automated stop on defect (Jidoka) to prevent defect propagation."
            ),
            "expected_impact": "Reduces rework/scrap by 50% and improves First Pass Yield (FPY)."
        })
        
    # 6. Low OEE Performance
    if oee < 70.0 and len(recommendations) == 0:
        recommendations.append({
            "category": "Overall Equipment Effectiveness",
            "lean_tool": "Kaizen Blitz Event",
            "priority": "MEDIUM",
            "diagnosis": f"Station OEE is {oee:.1f}%, trailing the World-Class Lean target of 85%.",
            "action": (
                "Convene cross-functional Kaizen team (Operator, Production Engineer, Maintenance) for a 3-day Gemba walk. "
                "Identify minor micro-stops and optimize tooling feed rates."
            ),
            "expected_impact": "Expected +8-12% uplift in overall station OEE."
        })
        
    # Fallback normal recommendation if station is running smoothly
    if len(recommendations) == 0:
        recommendations.append({
            "category": "Continuous Monitoring",
            "lean_tool": "Standardized Work & 5S Sustenance",
            "priority": "NORMAL",
            "diagnosis": f"{st_name} is operating within normal Lean control boundaries (Cycle Time {ct:.1f} min, OEE {oee:.1f}%).",
            "action": "Maintain 5S audit routines, standardized operating procedures (SOP), and routine lubrication intervals.",
            "expected_impact": "Sustains optimal flow and prevents operational drift."
        })
        
    return recommendations

if __name__ == "__main__":
    sample_station = {
        "workstation_id": "ST4_INSPECTION",
        "workstation_name": "Quality Inspection & CMM",
        "actual_cycle_time": 8.8,
        "standard_cycle_time": 7.5,
        "downtime_min": 18.0,
        "buffer_fill_pct": 88.0,
        "defect_rate_pct": 2.8,
        "waiting_time_min": 5.0,
        "blocked_time_min": 14.0,
        "oee_pct": 62.4
    }
    recs = generate_kaizen_recommendations(sample_station, risk_level=2, risk_label="High Risk")
    print(f"Generated {len(recs)} Lean Recommendations for {sample_station['workstation_name']}:")
    for r in recs:
        print(f"  [{r['priority']}] {r['lean_tool']} - {r['diagnosis']}")
