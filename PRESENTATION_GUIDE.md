# 🎓 Final-Year Viva & Presentation Guide

## Project Title
> **“Machine Learning-Based Bottleneck Prediction and Lean Optimization of a Manufacturing Production Line”**

---

## 📽️ Recommended Slide Deck Structure (10 - 12 Slides)

### Slide 1: Title & Team Credentials
- **Title:** Machine Learning-Based Bottleneck Prediction and Lean Optimization of a Manufacturing Production Line
- **Subtitle:** Integrating Industry 4.0 Predictive Analytics with Toyota Production System (TPS) Lean Tools
- **Department:** Mechanical & Industrial Engineering
- **Supervisor & Presenter Details**

### Slide 2: Industrial Problem & Motivation
- **The Bottleneck Conundrum:** Bottlenecks dictate total factory throughput. A 10-minute loss at a bottleneck is a 10-minute loss for the entire facility.
- **The Core Flaw of Traditional Methods:** Conventional methods (time studies, shift tallies, MES alerts) are *retrospective*—they detect bottlenecks *after* the line has already stalled.
- **Key Pain Points:** Machine idle time, bloated WIP inventory, missed customer delivery targets.

### Slide 3: Proposed Cyber-Physical Architecture
- Show the 4-tier workflow diagram:
  1. *Shop-Floor Data Layer:* 6 workstations, 12,960 hourly logs.
  2. *Predictive Machine Learning Layer:* Random Forest, XGBoost, Regressors.
  3. *Lean Manufacturing Engine:* VSM, OEE, Line Balancing, Kaizen.
  4. *Decision Support Interface:* Interactive Streamlit Digital Twin.

### Slide 4: Automotive Manufacturing Case Study
- **Process Sequence:** Raw Prep ➔ CNC Machining ➔ Precision Grinding ➔ Quality Inspection & CMM ➔ Sub-Assembly ➔ Packaging.
- **Why Automotive?** High mix, high capital cost, strict takt times, and severe line stoppage penalties ($1,000s/min).
- Highlight the dynamic shifting bottleneck between **CNC Machining (Station 2)** and **Quality Inspection & CMM (Station 4)**.

### Slide 5: Industrial Feature Engineering & Little's Law
- 31 features engineered:
  - Queueing metrics (`buffer_fill_pct`, `buffer_growth_rate`, Little's Law lead time).
  - Volatility & trend metrics (3h & 6h rolling means, cycle time momentum).
  - Shift dynamics (Night shift fatigue factor).

### Slide 6: Machine Learning Models & Early Warning Results
- Present the 2-hour ahead prediction performance:
  - **Random Forest:** Accuracy 73.8%, ROC-AUC 0.860, Weighted F1 0.737.
  - **XGBoost:** High-precision early warning with 0.859 ROC-AUC.
  - **Cycle Time Trend Regressor:** $R^2 = 0.822$, RMSE = 0.81 min.
- Display the Confusion Matrix graphic from `reports/confusion_matrix.png`.

### Slide 7: Explainable AI in Smart Manufacturing (SHAP)
- Present `reports/shap_summary.png`.
- **Why Explainability Matters:** Plant managers will not trust "black box" AI. SHAP proves that predictions are driven by physical engineering realities: buffer fill levels (>75%), cycle time ratio (>1.10), and waiting time.

### Slide 8: Lean Value Stream Mapping (VSM)
- Show current state VSM:
  - Customer Takt Time = **7.5 min**.
  - Total Processing Time (VA) = **35.5 min**.
  - Production Lead Time (PLT) = **3.5 hours**.
  - Value-Added Ratio (VAR) = **~13.2%** (revealing massive queueing waste).

### Slide 9: Line Balancing & Workload Leveling (Heijunka)
- Show Before vs After Rebalancing comparison:
  - Offload datum milling prep from CNC to Raw Prep (-1.2 min).
  - Offload visual check from Inspection to Packaging (-1.4 min).
  - **Line Efficiency:** 63.9% ➔ **72.7% - 81.4%**.
  - **Balance Delay:** 36.1% ➔ **18.6% - 27.3%**.

### Slide 10: Prescriptive Kaizen & What-If Simulation
- Demonstrate how ML feeds classic Lean tools:
  - High Cycle Time ➔ Heijunka & Standardized Work.
  - Unplanned Downtime ➔ Total Productive Maintenance (TPM).
  - High Defects ➔ Poka-Yoke & Jidoka.
- Digital Twin simulation results: **+21.4% output gain**, **-$33.3% WIP**, and **+$918,000 annual value addition**.

### Slide 11: Live Decision Support Dashboard Demonstration
- Switch to the live Streamlit dashboard (`localhost:8501`).
- Walk through:
  1. Real-time Digital Twin flow with color-coded risk cards.
  2. Early warning dispatch table.
  3. Interactive What-If sliders.

### Slide 12: Conclusion & Future Scope
- **Key Takeaways:** Solved the reactive bottleneck dilemma using predictive ML and Lean principles.
- **Future Work:** Edge IIoT deployment on industrial gateways, Deep Reinforcement Learning for real-time AGV/conveyor dispatching, computer vision inspection.

---

## ❓ Tough Viva Questions & Winning Model Answers

### Q1: "Why do we need Machine Learning when Goldratt's Theory of Constraints already identifies bottlenecks?"
> **Model Answer:**
> "Goldratt’s Theory of Constraints is a fantastic managerial philosophy, but classic ToC identifies bottlenecks **after the fact** or in **static steady-state** systems. In real-world automotive lines, bottlenecks are **dynamic and shifting** due to tool wear, micro-stoppages, operator fatigue, and buffer dynamics. Machine Learning enables us to model complex multi-variable nonlinear relationships across the entire line, giving production engineers a **predictive 2-hour advance lead time** rather than a post-incident retrospective diagnosis."

### Q2: "How did you establish the ground truth for training the bottleneck classifier?"
> **Model Answer:**
> "We implemented a rigorous multi-criteria severity metric grounded in queuing theory and Roser's active bottleneck method. For each operational hour, a station's bottleneck severity score combines:
> 1. Normalized cycle time $(C/T_{actual} / C/T_{std})$
> 2. Machine utilization percentage
> 3. Starvation waiting time and downstream blocking time
> 4. Buffer saturation percentage
> The station with maximum active constraint score is labeled as the system bottleneck, and conditions are categorized into Normal, Medium Risk, and High Risk. We shifted these labels backwards by 2 hours within each workstation to formulate the supervised early-warning target."

### Q3: "What is the practical significance of SHAP values in a manufacturing facility?"
> **Model Answer:**
> "In an industrial manufacturing plant, machine operators and shop-floor supervisors are hesitant to take costly actions (like reassigning operators or throttling upstream CNCs) based on a black-box AI model. SHAP (SHapley Additive exPlanations) provides mathematical transparency by quantifying the exact marginal contribution of each physical feature (such as buffer level or cycle time drift) to the risk score. This builds trust and directly points engineers to the root cause."

### Q4: "How does your Line Balancing algorithm actually rebalance the line without buying expensive new machines?"
> **Model Answer:**
> "In Industrial Engineering, workload leveling (Heijunka) focuses on work content re-allocation rather than capital expenditure. In our automotive case study, CNC Machining and Inspection were overloaded. We broke down their tasks using Yamazumi principles:
> 1. Preliminary datum face milling and rough deburring can be performed by the underutilized Raw Prep station.
> 2. Final visual cosmetic inspection, barcode scanning, and serial stamping can be performed by the downstream Packaging station.
> This redistributes 2.6 minutes of work content without any capital investment, boosting Line Efficiency by +8.8 to +17.5%."

---

## 🖥️ Live Demonstration Script (2-Minute Walkthrough)

1. **Step 1:** Open browser to `http://localhost:8501`.
2. **Step 2:** Point to the top **Red Early Warning Banner**:
   > *"Notice our early warning alert: The ML model has detected that the Quality Inspection station has an 71% probability of becoming the critical line bottleneck within the next 2 hours."*
3. **Step 3:** Show the **Live Shop Floor Digital Twin** tab:
   > *"Here is our 6-station line topology. Color coding shows Normal stations in green and the emerging bottleneck in red. The table below lists cycle times, buffer fills, and root causes."*
4. **Step 4:** Navigate to **Lean VSM & Line Balancing**:
   > *"Our VSM ladder shows that while processing takes 35 minutes, parts wait over 3 hours in buffers. When we click our Heijunka optimizer, work content is redistributed from CNC and Inspection to Prep and Packaging, increasing line efficiency to over 76%."*
5. **Step 5:** Navigate to **Prescriptive Kaizen & What-If Simulator**:
   > *"Finally, in our What-If simulator, if we adjust the sliders to reduce inspection cycle time by 20% and downtime by 40%, the model instantly simulates a +21.4% gain in shift output, saving $1,020 per shift, or over $918,000 annually."*

