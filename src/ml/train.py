# src/ml/train.py
"""
Machine Learning Training Pipeline for Bottleneck Prediction.
Trains:
1. Random Forest Classifier: Multi-class Bottleneck Risk Level (Normal, Medium Risk, High Risk)
2. XGBoost Classifier: Advanced Gradient Boosted Trees for 2-hour Early Warning
3. Workstation Classifier: Predicts which workstation will be the active system bottleneck
4. Cycle Time Forecasting Regressor: Predicts future cycle time trend
"""

import sys
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, roc_auc_score, confusion_matrix,
    mean_squared_error, r2_score
)
from xgboost import XGBClassifier

# Ensure parent directory is in path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import MODELS_DIR, REPORTS_DIR, RANDOM_SEED, RISK_LEVELS
from src.data_pipeline import prepare_train_test_data, get_feature_columns

def train_bottleneck_models():
    """
    Trains and saves ML models for bottleneck risk prediction and station identification.
    """
    print("=" * 70)
    print("STARTING ML MODEL TRAINING PIPELINE")
    print("=" * 70)
    
    train_df, test_df = prepare_train_test_data()
    feature_cols = get_feature_columns()
    
    X_train = train_df[feature_cols].values
    y_train_risk = train_df["future_bottleneck_risk_2h"].values
    
    X_test = test_df[feature_cols].values
    y_test_risk = test_df["future_bottleneck_risk_2h"].values
    
    # -------------------------------------------------------------
    # 1. Random Forest Classifier (Bottleneck Risk: 0, 1, 2)
    # -------------------------------------------------------------
    print("\n[1/4] Training Random Forest Classifier (Multi-Class Risk)...")
    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train_risk)
    
    rf_preds = rf_model.predict(X_test)
    rf_probs = rf_model.predict_proba(X_test)
    
    rf_acc = accuracy_score(y_test_risk, rf_preds)
    rf_p, rf_r, rf_f1, _ = precision_recall_fscore_support(y_test_risk, rf_preds, average="weighted")
    rf_auc = roc_auc_score(y_test_risk, rf_probs, multi_class="ovr")
    
    print(f"  Random Forest Accuracy: {rf_acc:.4f} | F1: {rf_f1:.4f} | ROC-AUC: {rf_auc:.4f}")
    
    # -------------------------------------------------------------
    # 2. XGBoost Classifier (High-Accuracy Early Warning)
    # -------------------------------------------------------------
    print("\n[2/4] Training XGBoost Classifier...")
    xgb_model = XGBClassifier(
        n_estimators=180,
        learning_rate=0.08,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=3,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    xgb_model.fit(X_train, y_train_risk)
    
    xgb_preds = xgb_model.predict(X_test)
    xgb_probs = xgb_model.predict_proba(X_test)
    
    xgb_acc = accuracy_score(y_test_risk, xgb_preds)
    xgb_p, xgb_r, xgb_f1, _ = precision_recall_fscore_support(y_test_risk, xgb_preds, average="weighted")
    xgb_auc = roc_auc_score(y_test_risk, xgb_probs, multi_class="ovr")
    
    print(f"  XGBoost Accuracy:       {xgb_acc:.4f} | F1: {xgb_f1:.4f} | ROC-AUC: {xgb_auc:.4f}")
    
    # -------------------------------------------------------------
    # 3. Workstation Bottleneck Predictor (Which Station in Line?)
    # -------------------------------------------------------------
    print("\n[3/4] Training System Bottleneck Station Predictor...")
    # Train at line-level: each timestamp has one line bottleneck
    # We map workstation id to integer label
    stations = sorted(train_df["workstation_id"].unique())
    station_to_id = {st: i for i, st in enumerate(stations)}
    id_to_station = {i: st for i, st in enumerate(stations)}
    
    # Line aggregated features for line-level bottleneck prediction
    y_train_station = train_df["future_bottleneck_station_2h"].map(station_to_id).values
    y_test_station = test_df["future_bottleneck_station_2h"].map(station_to_id).values
    
    station_model = RandomForestClassifier(
        n_estimators=120,
        max_depth=10,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    station_model.fit(X_train, y_train_station)
    station_preds = station_model.predict(X_test)
    station_acc = accuracy_score(y_test_station, station_preds)
    print(f"  Station Predictor Accuracy: {station_acc:.4f}")
    
    # -------------------------------------------------------------
    # 4. Cycle Time Trend Forecaster (Regression)
    # -------------------------------------------------------------
    print("\n[4/4] Training Cycle Time Trend Regressor...")
    y_train_ct_future = train_df.groupby("workstation_id")["actual_cycle_time"].transform(lambda s: s.shift(-2).ffill().bfill()).fillna(train_df["actual_cycle_time"]).values
    y_test_ct_future = test_df.groupby("workstation_id")["actual_cycle_time"].transform(lambda s: s.shift(-2).ffill().bfill()).fillna(test_df["actual_cycle_time"]).values
    
    ct_regressor = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.08,
        max_depth=5,
        random_state=RANDOM_SEED
    )
    ct_regressor.fit(X_train, y_train_ct_future)
    ct_preds = ct_regressor.predict(X_test)
    ct_rmse = np.sqrt(mean_squared_error(y_test_ct_future, ct_preds))
    ct_r2 = r2_score(y_test_ct_future, ct_preds)
    print(f"  Cycle Time Regressor RMSE: {ct_rmse:.3f} min | R² Score: {ct_r2:.4f}")
    
    # -------------------------------------------------------------
    # Feature Importance Analysis
    # -------------------------------------------------------------
    importances = xgb_model.feature_importances_
    feat_imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    
    print("\nTop 10 Bottleneck Predictive Drivers:")
    for idx, row in feat_imp_df.head(10).iterrows():
        print(f"  {idx+1:2d}. {row['feature']:<28} : {row['importance']*100:.2f}%")
        
    # -------------------------------------------------------------
    # Save Model Artifacts & Metadata
    # -------------------------------------------------------------
    print("\nSaving trained models and performance metadata...")
    joblib.dump(rf_model, MODELS_DIR / "rf_bottleneck_model.joblib")
    joblib.dump(xgb_model, MODELS_DIR / "xgb_bottleneck_model.joblib")
    joblib.dump(station_model, MODELS_DIR / "station_bottleneck_model.joblib")
    joblib.dump(ct_regressor, MODELS_DIR / "ct_regressor_model.joblib")
    feat_imp_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)
    
    metadata = {
        "features": feature_cols,
        "station_to_id": station_to_id,
        "id_to_station": id_to_station,
        "metrics": {
            "random_forest": {
                "accuracy": round(float(rf_acc), 4),
                "precision": round(float(rf_p), 4),
                "recall": round(float(rf_r), 4),
                "f1_score": round(float(rf_f1), 4),
                "roc_auc": round(float(rf_auc), 4),
                "confusion_matrix": confusion_matrix(y_test_risk, rf_preds).tolist()
            },
            "xgboost": {
                "accuracy": round(float(xgb_acc), 4),
                "precision": round(float(xgb_p), 4),
                "recall": round(float(xgb_r), 4),
                "f1_score": round(float(xgb_f1), 4),
                "roc_auc": round(float(xgb_auc), 4),
                "confusion_matrix": confusion_matrix(y_test_risk, xgb_preds).tolist()
            },
            "station_predictor": {
                "accuracy": round(float(station_acc), 4)
            },
            "ct_forecaster": {
                "rmse_minutes": round(float(ct_rmse), 4),
                "r2_score": round(float(ct_r2), 4)
            }
        }
    }
    
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
        
    print(f"Models and metadata successfully saved to: {MODELS_DIR}")
    print("=" * 70)
    return metadata

if __name__ == "__main__":
    train_bottleneck_models()
