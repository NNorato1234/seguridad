# Utility functions for data handling and model operations
# Feature 2: Utility functions

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import json
from pathlib import Path

def load_data(filepath):
    """Load CSV data from file."""
    return pd.read_csv(filepath)

def save_data(df, filepath):
    """Save DataFrame to CSV file."""
    df.to_csv(filepath, index=False)

def normalize_features(X_train, X_test):
    """Normalize features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

def evaluate_model(y_true, y_pred, y_pred_proba=None):
    """Generate comprehensive model evaluation metrics."""
    metrics = {
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    
    if y_pred_proba is not None:
        metrics["roc_auc_score"] = roc_auc_score(y_true, y_pred_proba)
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        metrics["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thresholds.tolist()}
    
    return metrics

def save_metrics(metrics, filepath):
    """Save metrics to JSON file."""
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=4)

def load_metrics(filepath):
    """Load metrics from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)
