"""Tie-aware ranking and binary mask metrics."""

import numpy as np
from scipy import ndimage


def mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def binary_curve(scores, target, weights=None):
    """Cumulative true and false positives at each distinct score threshold."""
    scores = np.asarray(scores).ravel()
    target = np.asarray(target, dtype=bool).ravel()
    if scores.shape != target.shape or not np.isfinite(scores).all():
        raise ValueError("Metric inputs must have matching shapes and finite scores")
    if not scores.size:
        return np.array([0]), np.array([0])
    order = np.argsort(scores, kind="stable")[::-1]
    ordered_scores = scores[order]
    ends = np.r_[np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]), scores.size - 1]
    positives = target[order]
    fp = ends + 1 - np.cumsum(positives)[ends]
    tp = np.cumsum(positives if weights is None else np.asarray(weights).ravel()[order])[ends]
    return np.r_[0, tp], np.r_[0, fp]


def integrate(y, x):
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))


def roc(tp, fp):
    return integrate(tp / tp[-1], fp / fp[-1]) if tp[-1] and fp[-1] else None


def refusal(scores, present):
    tp, fp = binary_curve(scores, present)
    if not tp[-1] or not fp[-1]:
        return {"AUROC": None, "FPR@95": None}
    point = np.searchsorted(tp / tp[-1], 0.95)
    return {"AUROC": roc(tp, fp), "FPR@95": float(fp[point] / fp[-1])}


def retrieval_pr_auc(scores, target):
    tp, fp = binary_curve(scores, target)
    if not tp[-1]:
        return None
    recall = tp[1:] / tp[-1]
    precision = tp[1:] / (tp[1:] + fp[1:])
    # Step integral of the precision-recall curve (average precision).
    return float(np.sum(np.diff(recall, prepend=0) * precision))


def optimal_iou(scores, target):
    tp, fp = binary_curve(scores, target)
    union = tp[-1] + fp
    return float(np.max(np.divide(tp, union, out=np.ones_like(tp, dtype=float), where=union > 0)))


def pixel_metrics(scores, target):
    tp, fp = binary_curve(scores, target)
    denominator = tp + fp + tp[-1]
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)
    return {"ROC_P": roc(tp, fp), "F1max": float(f1.max()) if tp[-1] else None}


def intersection_union(prediction, target):
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    return int(np.count_nonzero(prediction & target)), int(np.count_nonzero(prediction | target))


def per_region_overlap(scores, targets, cutoff=0.3):
    """Integrate the exact, tie-grouped equal-region-weight curve up to cutoff."""
    score = np.concatenate([x.ravel() for x in scores])
    target = np.concatenate([x.ravel() for x in targets]).astype(bool)
    weights = np.zeros(score.size, dtype=np.float64)
    offset = 0
    for mask in targets:
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        counts = np.bincount(labels.ravel())
        counts[0] = 1
        weights[offset:offset + mask.size] = (labels > 0).ravel() / counts[labels.ravel()]
        offset += mask.size
    tp, fp = binary_curve(score, target, weights)
    if not tp[-1] or not fp[-1]:
        return None
    fpr, pro = fp / fp[-1], tp / tp[-1]
    right = np.searchsorted(fpr, cutoff, side="right")
    y = np.interp(cutoff, fpr, pro)
    return integrate(np.r_[pro[:right], y], np.r_[fpr[:right], cutoff]) / cutoff
