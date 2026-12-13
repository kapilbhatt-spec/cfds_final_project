# Evaluation metrics. To add one, put it in the matching dict.

import numpy as np
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)

THRESHOLD = 0.5

PROBA_METRICS = {"roc_auc": roc_auc_score, "log_loss": log_loss, "brier": brier_score_loss}
LABEL_METRICS = {"accuracy": accuracy_score, "precision": precision_score, "recall": recall_score, "f1": f1_score}


def evaluate(y_true, y_proba):
    y_pred = (np.asarray(y_proba) >= THRESHOLD).astype(int)
    scores = {name: fn(y_true, y_proba) for name, fn in PROBA_METRICS.items()}
    scores |= {name: fn(y_true, y_pred) for name, fn in LABEL_METRICS.items()}
    return {name: round(float(value), 4) for name, value in scores.items()}
