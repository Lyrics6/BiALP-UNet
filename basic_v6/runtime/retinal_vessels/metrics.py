"""Strict pixel metrics in the declared FOV, without boundary tolerance."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_metrics(truth: np.ndarray, prediction: np.ndarray, fov: np.ndarray,
                   score: np.ndarray | None = None) -> dict:
    if truth.shape != prediction.shape or truth.shape != fov.shape:
        raise ValueError("Truth, prediction and FOV shapes differ")
    y = truth[fov].astype(bool); p = prediction[fov].astype(bool)
    tp = int(np.sum(y & p)); fp = int(np.sum(~y & p))
    fn = int(np.sum(y & ~p)); tn = int(np.sum(~y & ~p))
    ratio = lambda a, b: float(a / b) if b else 0.0
    result = {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "evaluated_pixels": int(len(y)),
              "dice": ratio(2 * tp, 2 * tp + fp + fn), "iou": ratio(tp, tp + fp + fn),
              "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
              "specificity": ratio(tn, tn + fp), "accuracy": ratio(tp + tn, len(y))}
    if score is not None and np.unique(y).size == 2:
        result["roc_auc"] = float(roc_auc_score(y, score[fov]))
        # AP is sklearn's stepwise average precision, not trapezoidal PR-AUC.
        result["average_precision"] = float(average_precision_score(y, score[fov]))
    return result


def summarize_rows(rows: list[dict]) -> dict:
    if not rows:
        return {"images": 0}
    metrics = [k for k in ["dice", "iou", "precision", "recall", "specificity", "accuracy",
                           "roc_auc", "average_precision"] if k in rows[0]]
    macro = {k: {"mean": float(np.mean([r[k] for r in rows])),
                 "std": float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0}
             for k in metrics}
    tp, fp, fn, tn = [sum(r[k] for r in rows) for k in ["tp", "fp", "fn", "tn"]]
    d = lambda a, b: float(a / b) if b else 0.0
    return {"images": len(rows), "macro": macro,
            "micro": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                      "dice": d(2 * tp, 2 * tp + fp + fn), "iou": d(tp, tp + fp + fn),
                      "precision": d(tp, tp + fp), "recall": d(tp, tp + fn),
                      "specificity": d(tn, tn + fp), "accuracy": d(tp + tn, tp + fp + fn + tn)}}

