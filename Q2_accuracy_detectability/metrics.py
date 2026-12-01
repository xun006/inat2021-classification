"""Metrics for Q2 with errors consistently treated as the positive class."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve


def sigmoid(values):
    values = np.asarray(values, dtype=np.float64)
    result = np.empty_like(values)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponent = np.exp(values[~positive])
    result[~positive] = exponent / (1.0 + exponent)
    return result


def margin_confidence(top1_logit, top2_logit):
    """Locked Q2 primary confidence: sigmoid(top1_logit - top2_logit)."""
    top1 = np.asarray(top1_logit, dtype=np.float64)
    top2 = np.asarray(top2_logit, dtype=np.float64)
    if top1.shape != top2.shape or top1.ndim != 1 or top1.size == 0:
        raise ValueError("top1_logit and top2_logit must be non-empty equal 1-D arrays")
    if not np.isfinite(top1).all() or not np.isfinite(top2).all():
        raise ValueError("logits must be finite")
    if np.any(top1 < top2):
        raise ValueError("top1_logit must be greater than or equal to top2_logit")
    return sigmoid(top1 - top2)


def _validate(error, confidence):
    error = np.asarray(error)
    confidence = np.asarray(confidence, dtype=np.float64)
    if error.ndim != 1 or confidence.ndim != 1 or len(error) != len(confidence) or not len(error):
        raise ValueError("error and confidence must be non-empty equal 1-D arrays")
    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("confidence must be finite and in [0, 1]")
    if not set(np.unique(error).tolist()).issubset({False, True, 0, 1}):
        raise ValueError("error must be binary")
    return error.astype(bool), confidence


def risk_coverage_curve(error, confidence):
    """Tie-aware expected selective risk at every retained coverage."""
    error, confidence = _validate(error, confidence)
    order = np.argsort(-confidence, kind="stable")
    score = confidence[order]
    sorted_error = error[order]
    ends = np.r_[np.flatnonzero(np.diff(score)) + 1, len(error)]
    risk = np.empty(len(error), dtype=np.float64)
    start = 0
    previous_errors = 0.0
    for end in ends:
        group_errors = float(sorted_error[start:end].sum())
        within = np.arange(1, end - start + 1, dtype=np.float64)
        expected_errors = previous_errors + within * group_errors / (end - start)
        risk[start:end] = expected_errors / (start + within)
        previous_errors += group_errors
        start = end
    coverage = np.arange(1, len(error) + 1, dtype=np.float64) / len(error)
    return coverage, risk


def fpr_at_tpr(error, risk_score, target_tpr=0.95):
    error = np.asarray(error, dtype=bool)
    risk_score = np.asarray(risk_score, dtype=np.float64)
    if not 0 < target_tpr <= 1:
        raise ValueError("target_tpr must be in (0, 1]")
    if len(np.unique(error)) != 2:
        return None
    fpr, tpr, _ = roc_curve(error, risk_score)
    return float(np.interp(target_tpr, tpr, fpr))


def detection_metrics(error, confidence, target_tpr=0.95):
    error, confidence = _validate(error, confidence)
    risk_score = 1.0 - confidence
    has_both = len(np.unique(error)) == 2
    coverage, risk = risk_coverage_curve(error, confidence)
    _, oracle_risk = risk_coverage_curve(error, (~error).astype(np.float64))
    aurc = float(risk.mean())
    oracle_aurc = float(oracle_risk.mean())
    prevalence = float(error.mean())
    auprc = float(average_precision_score(error, risk_score)) if has_both else None
    normalized_auprc = None
    if auprc is not None and prevalence < 1:
        normalized_auprc = float((auprc - prevalence) / (1.0 - prevalence))
    return {
        "auroc_error": float(roc_auc_score(error, risk_score)) if has_both else None,
        "error_auprc": auprc,
        "normalized_error_auprc": normalized_auprc,
        "fpr_at_95_tpr": fpr_at_tpr(error, risk_score, target_tpr),
        "aurc": aurc,
        "oracle_aurc": oracle_aurc,
        "eaurc": float(aurc - oracle_aurc),
        "error_rate": prevalence,
        "coverage": coverage,
        "risk": risk,
    }


def classification_metrics(ground_truth, prediction, num_classes=None):
    truth = np.asarray(ground_truth, dtype=np.int64)
    pred = np.asarray(prediction, dtype=np.int64)
    if truth.ndim != 1 or pred.shape != truth.shape or not len(truth):
        raise ValueError("ground_truth and prediction must be non-empty equal 1-D arrays")
    if num_classes is None:
        num_classes = int(max(truth.max(), pred.max()) + 1)
    return {
        "accuracy": float(np.mean(truth == pred)),
        "macro_f1": float(f1_score(
            truth, pred, labels=np.arange(num_classes), average="macro", zero_division=0
        )),
    }


def select_low_confidence_threshold(error, confidence, target_tpr=0.95):
    """Select the smallest strict c < tau threshold reaching target error recall."""
    error, confidence = _validate(error, confidence)
    total_errors = int(error.sum())
    if total_errors == 0 or total_errors == len(error):
        raise ValueError("threshold calibration requires correct and erroneous samples")
    order = np.argsort(confidence, kind="stable")
    scores = confidence[order]
    labels = error[order]
    ends = np.r_[np.flatnonzero(np.diff(scores)) + 1, len(scores)]
    cumulative_errors = np.cumsum(labels)
    required = int(np.ceil(target_tpr * total_errors))
    selected_end = next(end for end in ends if cumulative_errors[end - 1] >= required)
    boundary = float(scores[selected_end - 1])
    return float(np.nextafter(boundary, np.inf)), boundary


def threshold_metrics(error, confidence, threshold):
    error, confidence = _validate(error, confidence)
    alarm = confidence < threshold
    tp = int(np.sum(alarm & error))
    fp = int(np.sum(alarm & ~error))
    tn = int(np.sum(~alarm & ~error))
    fn = int(np.sum(~alarm & error))
    accepted = tn + fn
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "error_recall": tp / (tp + fn) if tp + fn else None,
        "error_precision": tp / (tp + fp) if tp + fp else None,
        "correct_prediction_fpr": fp / (fp + tn) if fp + tn else None,
        "prediction_rejection_rate": float(alarm.mean()),
        "accepted_residual_error_rate": fn / accepted if accepted else None,
    }
