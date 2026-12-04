import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, precision_score

def tpr_at_fpr(y_true, scores, target_fpr=0.01):
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    valid = np.flatnonzero(fpr <= target_fpr)
    if len(valid) == 0:
        return 0.0, float("inf")
    idx = valid[-1]
    return float(tpr[idx]), float(thresholds[idx])

def binary_metrics(y_true, scores, threshold, target_fpr=0.01):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predictions = (scores >= threshold).astype(int)
    auc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) == 2 else float("nan")
    tpr, _ = tpr_at_fpr(y_true, scores, target_fpr)
    precision = precision_score(y_true, predictions, zero_division=0)
    return {
        "roc_auc": float(auc),
        "tpr_at_target_fpr": tpr,
        "precision": float(precision),
        "threshold": float(threshold),
    }
