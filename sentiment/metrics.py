import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

LABEL_NAMES = ["Negative", "Positive", "Neutral"]


THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def tune_thresholds(y_true, probs, grid=THRESHOLD_GRID):
    y_true = y_true.astype(int)
    thresholds = []
    for j in range(y_true.shape[1]):
        scores = [
            f1_score(y_true[:, j], (probs[:, j] >= t).astype(int), zero_division=0)
            for t in grid
        ]
        thresholds.append(float(grid[int(np.argmax(scores))]))
    return np.array(thresholds)


def probs_to_labels(probs, thresholds):
    y_pred = (probs >= thresholds).astype(int)
    empty = y_pred.sum(axis=1) == 0
    y_pred[empty, probs[empty].argmax(axis=1)] = 1
    return y_pred


def multilabel_metrics(y_true, probs, thresholds):
    y_true = y_true.astype(int)
    y_pred = probs_to_labels(probs, thresholds)
    metrics = {
        "Micro F1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Samples F1": f1_score(y_true, y_pred, average="samples", zero_division=0),
        "Micro Precision": precision_score(
            y_true, y_pred, average="micro", zero_division=0
        ),
        "Micro Recall": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "Subset Accuracy": accuracy_score(y_true, y_pred),
        "Hamming Loss": hamming_loss(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, probs, average="macro"),
    }
    per_label_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    for name, value in zip(LABEL_NAMES, per_label_f1):
        metrics[f"F1 {name}"] = value
    return metrics, y_pred
