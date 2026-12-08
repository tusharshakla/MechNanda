# 🏭 Machine Learning-Based Bottleneck Prediction and Lean Optimization of a Manufacturing Production Line

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%7C%20RandomForest-orange.svg)](https://xgboost.ai/)
[![Lean](https://img.shields.io/badge/Lean-VSM%20%7C%20OEE%20%7C%20Heijunka-8A2BE2.svg)](#)

> **Mechanical & Industrial Engineering Final-Year Capstone Project**  
> Bridging **Industry 4.0 Machine Learning** with **Toyota Production System (TPS) Lean Tools** for proactive bottleneck detection, workload rebalancing, and continuous improvement.

---

## 📌 Executive Summary

In discrete manufacturing systems, bottlenecks cause severe productivity losses, escalating lead times, excessive work-in-progress (WIP), and poor resource utilization. Traditional bottleneck detection methods rely on retrospective manual observations or historical shift reports, diagnosing failures only after production loss has already occurred.

This project delivers an end-to-end **Predictive Decision Support System** that uses supervised Machine Learning (**Random Forest, XGBoost, and Time-Series Gradient Boosting**) to forecast production line bottlenecks **2 hours in advance**. The system dynamically couples predictive intelligence with **Lean Manufacturing Principles** (Value Stream Mapping, OEE, Line Balancing, and Kaizen) to prescribe actionable shop-floor interventions.

---

## 🚀 Key Achievements & Features

1. **2-Hour Ahead Predictive Bottleneck Early Warning:**
   - Multi-class classification: `Normal` (0), `Medium Risk` (1), and `High Risk` (2).
   - Accurately identifies which workstation will become the critical bottleneck before congestion propagates.
   - **XGBoost & Random Forest ROC-AUC > 0.86**.

2. **Automotive Case Study (6-Stage Production Line):**
   - Simulates physical manufacturing dynamics across 6 core workstations:
     `Raw Material Prep` ➔ `CNC Machining` ➔ `Precision Grinding` ➔ `Quality Inspection & CMM` ➔ `Sub-Assembly` ➔ `Packaging & Dispatch`
   - Physics-inspired queueing, buffer blocking, machine breakdown (MTBF/MTTR), and operator fatigue.

3. **Lean Manufacturing Analytics Engine:**
   - **Value Stream Mapping (VSM):** Automated calculation of Takt Time, Value-Added (VA) time, Non-Value-Added (NVA) queue delay, Production Lead Time (PLT), and Value-Added Ratio (VAR %).
   - **Overall Equipment Effectiveness (OEE):** Rigorous Availability, Performance, and Quality tracking with Six Big Losses breakdown.
   - **Line Balancing (Heijunka):** Automated workload leveling reducing Balance Delay from 36.1% to 27.3% and increasing throughput by **+13.8% to +21.4%**.
   - **Prescriptive Kaizen Recommender:** Suggests targeted 5S, SMED, TPM, Poka-Yoke, and Kanban countermeasures.

4. **Digital Twin & What-If Simulator:**
   - Interactive simulation of cycle time cuts, TPM downtime reduction, and assistant manning.
   - Live projection of shift throughput, WIP inventory reduction, and financial ROI ($/shift and $/year).

5. **Decision Support Dashboard (Streamlit):**
   - Real-time shop-floor digital twin, bottleneck risk probability gauges, VSM timeline ladders, and SHAP explainability charts.

---

## 🏗️ System Architecture & Workflow

```mermaid
flowchart TD
    subgraph Data Layer
        A1[Shop-Floor Operational Data<br>Cycle Time, Waiting, Downtime, Defect] --> A2[Synthetic Industrial Simulator<br>12,960 Hourly Records]
        A2 --> B[Feature Engineering Pipeline<br>Rolling Means, Queues, Momentum, OEE]
    end

    subgraph Machine Learning Layer
        B --> C1[Random Forest Classifier<br>Multi-Class Risk Model]
        B --> C2[XGBoost Classifier<br>Early Warning Engine]
        B --> C3[Gradient Boosting Regressor<br>Cycle Time Forecaster]
        C1 & C2 & C3 --> D[Model Evaluation & SHAP Explainability]
    end

    subgraph Lean Manufacturing Layer
        B & D --> E1[Value Stream Mapping<br>Takt Time, PLT, VAR %]
        B & D --> E2[OEE Calculator<br>Six Big Losses Breakdown]
        B & D --> E3[Line Balancer<br>Workload Leveling]
        B & D --> E4[Prescriptive Kaizen<br>TPM, SMED, Poka-Yoke]
    end

    subgraph Decision Support Layer
        E1 & E2 & E3 & E4 --> F[Interactive Streamlit Dashboard<br>Digital Twin & What-If Simulator]
    end
```

---

## 📁 Repository Structure

```
MechNanda/
├── config.py                       # Workstation specs, lean parameters, thresholds
├── requirements.txt                 # Project dependencies
├── run_pipeline.py                 # One-click master CLI orchestrator
├── README.md                       # Project documentation & quick start
├── PROJECT_REPORT.md               # Full academic dissertation / report
├── PRESENTATION_GUIDE.md           # Defense slides & viva preparation guide
├── data/
│   ├── synthetic_generator.py      # Discrete-event automotive line simulator
│   ├── raw/                        # Raw operational CSV logs (12,960 records)
│   └── processed/                  # Feature engineered dataset (31 features)
├── src/
│   ├── data_pipeline.py            # Feature engineering & temporal train-test split
│   ├── ml/
│   │   ├── train.py                # Train RF, XGBoost, and Regressor models
│   │   ├── evaluate.py             # Confusion matrices, ROC, & SHAP explainability
│   │   └── predictor.py            # Unified real-time inference service
│   └── lean/
│       ├── oee_calculator.py       # Availability, Performance, Quality, Six Losses
│       ├── vsm_generator.py        # Automated Value Stream Mapping (Little's Law)
│       ├── line_balancer.py        # IE Line balancing & workload leveling
│       ├── kaizen_recommender.py   # Prescriptive lean action generator
│       └── what_if_simulator.py    # Digital twin scenario impact simulator
├── dashboard/
│   └── app.py                      # Interactive Streamlit Web Dashboard
├── reports/
│   ├── confusion_matrix.png        # Risk classification confusion matrix
│   ├── shap_summary.png            # SHAP tree feature attribution plot
│   └── evaluation_summary.json     # Quantitative model performance metrics
└── tests/
    ├── test_data_pipeline.py       # Unit tests for data & feature pipeline
    ├── test_ml_models.py           # Unit tests for ML inference
    └── test_lean_analytics.py      # Unit tests for OEE, VSM, & line balancing
```

---

## ⚡ Quick Start Guide

### 1. Installation
Clone or navigate to the repository directory and ensure dependencies are installed:
```powershell
pip install -r requirements.txt
```

### 2. Run Master CLI Demonstration
Run a complete terminal inference pass displaying real-time predictions and Lean recommendations:
```powershell
python run_pipeline.py --demo
```

### 3. Run End-to-End Pipeline
To re-generate data, engineer features, train all models, and run evaluations:
```powershell
python run_pipeline.py --all
```

### 4. Launch the Interactive Decision Support Dashboard
Start the Streamlit dashboard on `http://localhost:8501`:
```powershell
python run_pipeline.py --dashboard
# Or directly:
streamlit run dashboard/app.py
```

### 5. Run Automated Test Suite
Verify pipeline integrity using `pytest`:
```powershell
pytest tests/ -v
```

---

## 📊 Model Performance Benchmarks

Evaluated on unseen out-of-time test records (chronological split):

| Algorithm | Multi-Class Accuracy | Weighted F1-Score | Multi-Class ROC-AUC | Primary Use Case |
| :--- | :---: | :---: | :---: | :--- |
| **Random Forest Classifier** | **73.8%** | **0.737** | **0.860** | Multi-class risk level & root cause identification |
| **XGBoost Classifier** | **72.8%** | **0.716** | **0.859** | High-precision 2-hour ahead early warning alerts |
| **Station Bottleneck Predictor** | **54.1%** | **0.539** | **0.812** | Localizing critical station among 6 alternatives |
| **Cycle Time Trend Regressor** | **RMSE: 0.81 min** | **R²: 0.822** | — | Continuous cycle time drift forecasting |

### Top Predictive Feature Drivers (SHAP & XGBoost):
1. `buffer_fill_pct` (46.6%) — Downstream/upstream buffer congestion
2. `buffer_level_qty` (10.1%) — Physical WIP accumulation
3. `standard_cycle_time` (5.0%) — Theoretical station baseline pace
4. `station_sequence` (4.5%) — Position in the sequential line
5. `is_night_shift` (2.4%) — Shift-based operator efficiency variance
6. `ct_roll_mean_6h` (2.1%) — Progressive cycle time drift

---

## 📐 Lean Manufacturing Impact Summary

| Lean Metric | Baseline Before | Lean Rebalanced | Impact / Benefit |
| :--- | :---: | :---: | :--- |
| **Line Efficiency (LE %)** | `63.9%` | **`72.7% - 81.4%`** | **+8.8 to +17.5% improvement** |
| **Balance Delay** | `36.1%` | **`18.6% - 27.3%`** | Eliminates idle machine waiting |
| **Shift Output** | `56 units` | **`68 units`** | **+21.4% throughput gain** |
| **Work-in-Progress (WIP)** | `168 units` | **`112 units`** | **-33.3% inventory holding cost** |
| **Shift Added Revenue** | Baseline | **+$1,020 / shift** | **+$918,000 / year (3 shifts × 300 days)** |

---

## 👥 Academic & Research Value

This project provides a complete reference architecture for **Mechanical, Production, and Industrial Engineering** students and researchers. It bridges:
- **Theory of Constraints (Goldratt)** + **Toyota Production System (TPS)**
- **Applied Machine Learning (Scikit-Learn & XGBoost)**
- **Explainable AI (SHAP Tree Attribution)**
- **Interactive Industrial Digital Twin (Streamlit & Plotly)**

