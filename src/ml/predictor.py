# src/ml/predictor.py
"""
Production Inference Engine for Machine Learning Bottleneck Prediction.
Provides real-time prediction:
- Multi-class Bottleneck Risk Level (Normal, Medium Risk, High Risk)
- 2-Hour Early Warning Probability
- Workstation Bottleneck Localization (Which station is at risk?)
- Cycle Time Trend Forecasting
- Root-cause Explainability Diagnostics
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List
import joblib
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import MODELS_DIR, RISK_LEVELS, WORKSTATIONS, TAKT_TIME_TARGET
from src.lean.kaizen_recommender import generate_kaizen_recommendations

class BottleneckPredictor:
    """
    Unified inference service for shop-floor bottleneck early-warning.
    """
    def __init__(self):
        self._load_or_retrain_models()

        self.feature_cols = self.metadata["features"]
        self.id_to_station = {int(k): v for k, v in self.metadata["id_to_station"].items()}
        self.station_to_id = self.metadata["station_to_id"]

    def _load_artifacts(self):
        self.rf_model = joblib.load(MODELS_DIR / "rf_bottleneck_model.joblib")
        self.xgb_model = joblib.load(MODELS_DIR / "xgb_bottleneck_model.joblib")
        self.station_model = joblib.load(MODELS_DIR / "station_bottleneck_model.joblib")
        self.ct_regressor = joblib.load(MODELS_DIR / "ct_regressor_model.joblib")

        with open(MODELS_DIR / "model_metadata.json", "r") as f:
            self.metadata = json.load(f)

    def _load_or_retrain_models(self):
        """Load serialized models, retraining automatically on runtime/pickle mismatch."""
        try:
            self._load_artifacts()
        except Exception as exc:
            print(f"Model artifact load failed ({type(exc).__name__}: {exc}); retraining for current runtime...")
            from src.ml.train import train_bottleneck_models
            train_bottleneck_models()
            self._load_artifacts()
        
    def predict_workstations(self, df_snapshot: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Takes a snapshot of current operational features across all workstations
        and generates multi-level bottleneck predictions and early warning alerts.
        """
        results = []
        X = df_snapshot[self.feature_cols].values
        
        # Risk predictions (using ensemble of RF and XGBoost probabilities)
        rf_probs = self.rf_model.predict_proba(X)
        xgb_probs = self.xgb_model.predict_proba(X)
        ensemble_probs = (rf_probs * 0.45) + (xgb_probs * 0.55)
        
        risk_preds = np.argmax(ensemble_probs, axis=1)
        future_ct_forecasts = self.ct_regressor.predict(X)
        
        for idx, row in df_snapshot.reset_index(drop=True).iterrows():
            st_id = row["workstation_id"]
            st_name = row["workstation_name"]
            risk_class = int(risk_preds[idx])
            risk_label = RISK_LEVELS.get(risk_class, "Normal")
            probs = ensemble_probs[idx]
            
            p_normal = float(probs[0])
            p_medium = float(probs[1])
            p_high = float(probs[2])
            
            bottleneck_prob = p_high + (p_medium * 0.5)
            
            # Root causes identification
            root_causes = []
            ct = float(row["actual_cycle_time"])
            std_ct = float(row["standard_cycle_time"])
            if ct > TAKT_TIME_TARGET:
                root_causes.append(f"Cycle time ({ct:.1f} min) exceeds Takt Time ({TAKT_TIME_TARGET:.1f} min)")
            elif ct > std_ct * 1.10:
                root_causes.append(f"Cycle time ({ct:.1f} min) exceeds standard ({std_ct:.1f} min)")
                
            if float(row["buffer_fill_pct"]) > 75.0:
                root_causes.append(f"Buffer congestion ({row['buffer_fill_pct']:.1f}% capacity)")
            if float(row["machine_utilization_pct"]) > 88.0:
                root_causes.append(f"High machine utilization ({row['machine_utilization_pct']:.1f}%)")
            if float(row["waiting_time_min"]) > 10.0:
                root_causes.append(f"High upstream waiting time ({row['waiting_time_min']:.1f} min/hr)")
            if float(row["blocked_time_min"]) > 8.0:
                root_causes.append(f"Blocked by downstream station ({row['blocked_time_min']:.1f} min/hr)")
            if float(row["downtime_min"]) > 12.0:
                root_causes.append(f"Downtime accumulation ({row['downtime_min']:.1f} min/hr)")
                
            # Early warning condition
            is_early_warning = (risk_class == 2) or (p_high >= 0.35)
            
            # Prescriptive Kaizen recommendations
            kaizen_actions = generate_kaizen_recommendations(
                station_data=row.to_dict(),
                risk_level=risk_class,
                risk_label=risk_label,
                future_prob=p_high
            )
            
            results.append({
                "workstation_id": st_id,
                "workstation_name": st_name,
                "current_status": "Congested" if risk_class == 2 else ("Elevated" if risk_class == 1 else "Normal"),
                "prediction": risk_label,
                "risk_level": risk_class,
                "p_normal": round(p_normal * 100.0, 1),
                "p_medium": round(p_medium * 100.0, 1),
                "p_high": round(p_high * 100.0, 1),
                "bottleneck_probability_pct": round(bottleneck_prob * 100.0, 1),
                "is_early_warning": is_early_warning,
                "warning_message": f"Risk in next 2 hours ({p_high*100:.0f}% high-risk confidence)" if is_early_warning else "No immediate bottleneck risk",
                "forecasted_cycle_time_2h": round(float(future_ct_forecasts[idx]), 2),
                "current_cycle_time": round(ct, 2),
                "machine_utilization_pct": round(float(row["machine_utilization_pct"]), 1),
                "buffer_fill_pct": round(float(row["buffer_fill_pct"]), 1),
                "oee_pct": round(float(row["oee_pct"]), 1),
                "root_causes": root_causes if root_causes else ["Operational parameters within stable nominal limits"],
                "kaizen_recommendations": kaizen_actions
            })
            
        return results

    def predict_line_bottleneck(self, df_snapshot: pd.DataFrame) -> Dict[str, Any]:
        """
        Determines which single workstation across the entire line has the highest
        probability of being the line-level bottleneck in the next 2 hours.
        """
        station_results = self.predict_workstations(df_snapshot)
        # Select station with highest high-risk probability
        critical_station = max(station_results, key=lambda s: s["p_high"])
        
        return {
            "predicted_bottleneck_station_id": critical_station["workstation_id"],
            "predicted_bottleneck_station_name": critical_station["workstation_name"],
            "probability_pct": critical_station["p_high"],
            "early_warning_lead_time": "2 Hours Advance Notice",
            "station_details": station_results
        }

if __name__ == "__main__":
    from src.data_pipeline import prepare_train_test_data
    _, test_df = prepare_train_test_data()
    # Grab latest snapshot across 6 stations
    latest_ts = test_df["timestamp"].max()
    snapshot = test_df[test_df["timestamp"] == latest_ts]
    
    predictor = BottleneckPredictor()
    line_pred = self_res = predictor.predict_line_bottleneck(snapshot)
    print("=" * 70)
    print("LIVE BOTTLENECK PREDICTION SNAPSHOT:")
    print(f"Predicted Bottleneck Station: {line_pred['predicted_bottleneck_station_name']}")
    print(f"Probability: {line_pred['probability_pct']}% | Lead Time: {line_pred['early_warning_lead_time']}")
    print("=" * 70)
    for st in line_pred["station_details"]:
        print(f"[{st['prediction']:<11}] {st['workstation_name']:<28} | High Risk: {st['p_high']}% | CT: {st['current_cycle_time']}m -> 2h Forecast: {st['forecasted_cycle_time_2h']}m")

