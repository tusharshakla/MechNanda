# config.py
"""
Configuration settings for:
Machine Learning-Based Bottleneck Prediction and Lean Optimization of a Manufacturing Production Line
Automotive Component Manufacturing Case Study
"""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure directories exist
for p in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Manufacturing Line Stations (Automotive Case Study)
WORKSTATIONS = [
    {
        "id": "ST1_RAW_PREP",
        "name": "Raw Material Prep",
        "type": "Preparation",
        "standard_cycle_time": 4.5,   # minutes per component
        "design_capacity_uph": 13.3,   # Units per hour (60 / 4.5)
        "std_deviation": 0.4,
        "base_utilization": 0.72,
        "base_defect_rate": 0.008,     # 0.8%
        "mtbf_hours": 120.0,           # Mean Time Between Failures
        "mttr_minutes": 25.0,          # Mean Time To Repair
        "buffer_capacity": 40          # Downstream buffer capacity
    },
    {
        "id": "ST2_CNC_MACHINING",
        "name": "CNC Machining",
        "type": "Machining",
        "standard_cycle_time": 8.0,   # 8.0 min/component (heavy work center)
        "design_capacity_uph": 7.5,
        "std_deviation": 0.8,
        "base_utilization": 0.90,     # High baseline utilization
        "base_defect_rate": 0.025,    # 2.5%
        "mtbf_hours": 45.0,
        "mttr_minutes": 40.0,
        "buffer_capacity": 30
    },
    {
        "id": "ST3_GRINDING",
        "name": "Precision Grinding",
        "type": "Machining/Finishing",
        "standard_cycle_time": 6.0,   # 6.0 min/component
        "design_capacity_uph": 10.0,
        "std_deviation": 0.5,
        "base_utilization": 0.78,
        "base_defect_rate": 0.015,    # 1.5%
        "mtbf_hours": 80.0,
        "mttr_minutes": 30.0,
        "buffer_capacity": 35
    },
    {
        "id": "ST4_INSPECTION",
        "name": "Quality Inspection & CMM",
        "type": "Inspection & Testing",
        "standard_cycle_time": 7.5,   # Critical workstation prone to bottleneck
        "design_capacity_uph": 8.0,
        "std_deviation": 1.2,         # High variance due to manual CMM / dimensional checks
        "base_utilization": 0.86,
        "base_defect_rate": 0.010,    # Catches defects from upstream
        "mtbf_hours": 95.0,
        "mttr_minutes": 20.0,
        "buffer_capacity": 25         # Small buffer, creates rapid blocking
    },
    {
        "id": "ST5_ASSEMBLY",
        "name": "Sub-Assembly & Torquing",
        "type": "Assembly",
        "standard_cycle_time": 5.5,   # 5.5 min/component
        "design_capacity_uph": 10.9,
        "std_deviation": 0.6,
        "base_utilization": 0.75,
        "base_defect_rate": 0.012,
        "mtbf_hours": 150.0,
        "mttr_minutes": 15.0,
        "buffer_capacity": 35
    },
    {
        "id": "ST6_PACKAGING",
        "name": "Packaging & Dispatch",
        "type": "Packaging",
        "standard_cycle_time": 4.0,   # 4.0 min/component
        "design_capacity_uph": 15.0,
        "std_deviation": 0.3,
        "base_utilization": 0.65,
        "base_defect_rate": 0.003,
        "mtbf_hours": 200.0,
        "mttr_minutes": 12.0,
        "buffer_capacity": 50
    }
]

# Workstation lookup helper
STATION_IDS = [s["id"] for s in WORKSTATIONS]
STATION_NAMES = {s["id"]: s["name"] for s in WORKSTATIONS}
STATION_MAP = {s["id"]: s for s in WORKSTATIONS}

# Production Line Operational Parameters
SHIFT_HOURS = 8.0
SHIFTS_PER_DAY = 3
WORK_DAYS = 300                       # Annual workdays
TAKT_TIME_TARGET = 7.5                 # Customer demand takt time (minutes)
TARGET_OEE = 0.85                     # World Class Lean Target = 85%

# Bottleneck Classification Labels
RISK_LEVELS = {
    0: "Normal",
    1: "Medium Risk",
    2: "High Risk"
}

# Feature Engineering Settings
ROLLING_WINDOW_SIZES = [3, 6, 12]     # Hourly observations for trend analysis
FORECAST_HORIZON_HOURS = 2            # Predict bottleneck 2 hours ahead of time

# Random Seed for Reproducibility
RANDOM_SEED = 42

