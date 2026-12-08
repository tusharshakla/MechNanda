# src/ml/evaluate.py
"""
Model Evaluation, Diagnostic Reporting, and SHAP Explainability Engine.
Generates:
- Confusion Matrix & Classification Reports
- Multi-class ROC & PR Metrics
- SHAP (SHapley Additive exPlanations) for Shop-Floor Decision Transparency
- Diagnostic Plots (saved to reports/)
"""

import sys
import os
from pathlib import Path
os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent.parent.parent / "reports")
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import shap

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import MODELS_DIR, REPORTS_DIR, RANDOM_SEED, RISK_LEVELS
from src.data_pipeline import prepare_train_test_data, get_feature_columns

def evaluate_models_and_explainability():
    """
    Evaluates trained models and computes SHAP feature attribution.
    """
    print("=" * 70)
    print("RUNNING COMPREHENSIVE MODEL EVALUATION & EXPLAINABILITY")
    print("=" * 70)
    
    # 1. Load Data & Models
    train_df, test_df = prepare_train_test_data()
    feature_cols = get_feature_columns()
    
    X_train = train_df[feature_cols].values
    X_test = test_df[feature_cols].values
    y_test = test_df["future_bottleneck_risk_2h"].values
    
    rf_model = joblib.load(MODELS_DIR / "rf_bottleneck_model.joblib")
    xgb_model = joblib.load(MODELS_DIR / "xgb_bottleneck_model.joblib")
    
    # 2. Predictions & Metrics
    rf_preds = rf_model.predict(X_test)
    xgb_preds = xgb_model.predict(X_test)
    
    target_names = [RISK_LEVELS[i] for i in range(3)]
    
    print("\n--- RANDOM FOREST CLASSIFICATION REPORT ---")
    rf_report = classification_report(y_test, rf_preds, target_names=target_names, output_dict=True)
    print(classification_report(y_test, rf_preds, target_names=target_names))
    
    print("\n--- XGBOOST CLASSIFICATION REPORT ---")
    xgb_report = classification_report(y_test, xgb_preds, target_names=target_names, output_dict=True)
    print(classification_report(y_test, xgb_preds, target_names=target_names))
    
    # 3. Confusion Matrix Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    cm_rf = confusion_matrix(y_test, rf_preds)
    sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=target_names, yticklabels=target_names)
    axes[0].set_title("Random Forest - Bottleneck Risk Matrix")
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("True Ground Truth")
    
    cm_xgb = confusion_matrix(y_test, xgb_preds)
    sns.heatmap(cm_xgb, annot=True, fmt="d", cmap="Greens", ax=axes[1],
                xticklabels=target_names, yticklabels=target_names)
    axes[1].set_title("XGBoost - Bottleneck Risk Matrix")
    axes[1].set_xlabel("Predicted Class")
    axes[1].set_ylabel("True Ground Truth")
    
    plt.tight_layout()
    cm_plot_path = REPORTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()
    print(f"Confusion Matrix plot saved to: {cm_plot_path}")
    
    # 4. SHAP Feature Attribution (Explainable AI for Manufacturing)
    print("\nComputing SHAP values for root-cause explainability...")
    sample_indices = np.random.choice(len(X_test), size=min(250, len(X_test)), replace=False)
    X_sample = X_test[sample_indices]
    
    # Use Random Forest for TreeExplainer for robust multi-class support across SHAP versions
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_sample)
    
    plt.figure(figsize=(10, 6))
    if isinstance(shap_values, list) and len(shap_values) >= 3:
        # Class 2 (High Risk) SHAP summary
        shap.summary_plot(shap_values[2], X_sample, feature_names=feature_cols, show=False, max_display=12)
    elif len(shap_values.shape) == 3:
        shap.summary_plot(shap_values[:, :, 2], X_sample, feature_names=feature_cols, show=False, max_display=12)
    else:
        shap.summary_plot(shap_values, X_sample, feature_names=feature_cols, show=False, max_display=12)
        
    plt.title("SHAP Feature Importance (High Risk Bottleneck Prediction)", fontsize=13)
    plt.tight_layout()
    shap_plot_path = REPORTS_DIR / "shap_summary.png"
    plt.savefig(shap_plot_path, dpi=200)
    plt.close()
    print(f"SHAP summary plot saved to: {shap_plot_path}")
    
    # 5. Export comprehensive evaluation summary JSON
    eval_summary = {
        "random_forest": rf_report,
        "xgboost": xgb_report,
        "confusion_matrix_rf": cm_rf.tolist(),
        "confusion_matrix_xgb": cm_xgb.tolist()
    }
    
    with open(REPORTS_DIR / "evaluation_summary.json", "w") as f:
        json.dump(eval_summary, f, indent=2)
        
    print(f"Evaluation report saved to: {REPORTS_DIR / 'evaluation_summary.json'}")
    print("=" * 70)
    return eval_summary

if __name__ == "__main__":
    evaluate_models_and_explainability()
