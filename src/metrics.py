"""Shared AMOR evaluation with fixed class order."""
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.data import LABELS


def score_metrics(target, predicted):
    squared = (target - predicted) ** 2
    mse = squared.mean(axis=0)
    mae = np.abs(target - predicted).mean(axis=0)
    residual = squared.sum(axis=0)
    total = ((target - target.mean(axis=0)) ** 2).sum(axis=0)
    return {
        "macro_mse": float(mse.mean()), "macro_mae": float(mae.mean()),
        "per_class": {label: {
            "mse": float(mse[i]), "mae": float(mae[i]),
            "r_squared": None if np.ptp(target[:, i]) == 0 else float(1 - residual[i] / total[i]),
        } for i, label in enumerate(LABELS)},
    }


def label_metrics(target, predicted):
    labels = np.arange(len(LABELS))
    precision, recall, f1, support = precision_recall_fscore_support(
        target, predicted, labels=labels, zero_division=0)
    # A missing or invalid label counts as a miss and gets its own matrix column.
    has_invalid = bool(np.any(predicted == -1))
    columns = np.append(labels, -1) if has_invalid else labels
    return {
        "macro_f1": float(f1.mean()), "accuracy": float(np.mean(target == predicted)),
        "confusion_matrix": confusion_matrix(target, predicted, labels=columns)[:len(LABELS)].tolist(),
        "confusion_matrix_columns": [*LABELS, None] if has_invalid else list(LABELS),
        "zero_division": 0,
        "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                              "f1": float(f1[i]), "support": int(support[i])}
                      for i, label in enumerate(LABELS)},
    }


def decisions(values):
    indices = values.argmax(axis=1)
    ties = (values == values.max(axis=1, keepdims=True)).sum(axis=1) > 1
    return indices, ties


def score_argmax(values, valid=None):
    """Take the highest of ten scores. A rejected vector yields label index -1."""
    scores = np.asarray(values)
    if scores.ndim != 2 or scores.shape[1] != len(LABELS):
        raise ValueError("Expected one ten-component score vector per row")
    accepted = (np.isfinite(scores) & (scores >= 0) & (scores <= 1)).all(axis=1)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != accepted.shape:
            raise ValueError("Expected one score validity flag per row")
        accepted &= valid
    indices = np.full(len(scores), -1, dtype=int)
    ties = np.zeros(len(scores), dtype=bool)
    indices[accepted], ties[accepted] = decisions(scores[accepted])
    return indices, ties


def evaluate_labels(rows, indices, predicted):
    gold = np.array([LABELS.index(rows[i]["gold_label"]) if rows[i]["gold_label"] else -1
                     for i in indices])
    resolved = gold >= 0
    report = label_metrics(gold[resolved], predicted[resolved])
    hits = [p >= 0 and LABELS[p] in rows[i]["gold_label_candidates"]
            for i, p, is_resolved in zip(indices, predicted, resolved) if not is_resolved]
    report["tied_rows"] = len(hits)
    report["candidate_set_accuracy"] = sum(hits) / len(hits) if hits else None
    return report
