"""Q2 supplementary experiments 1-3.

Experiment 1: four-way paired transition/confidence analysis.
Experiment 2: review workload at 80/90/95% calibration-set error recall.
Experiment 3: scalar temperature scaling and probability calibration.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "q2_supp_mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .finegrained import AlignedLogits, STRATEGIES, _load_logits
    from .metrics import select_low_confidence_threshold, threshold_metrics
    from .q2_pipeline import GROUPS, load_export, stable_json_digest, write_csv, write_json
else:
    from finegrained import AlignedLogits, STRATEGIES, _load_logits
    from metrics import select_low_confidence_threshold, threshold_metrics
    from q2_pipeline import GROUPS, load_export, stable_json_digest, write_csv, write_json


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_ROOT = REPO_ROOT / "Classifier" / "outputs"
TARGET_RECALLS = (0.80, 0.90, 0.95)
TRANSITIONS = (
    "both_correct", "both_wrong", "corrected_by_candidate", "introduced_by_candidate",
)


def _run_dir(root: Path, group: str, seed: int) -> Path:
    return root / group / f"seed_{seed}"


def _fingerprint(run) -> str:
    return stable_json_digest([
        [str(sample), int(label)] for sample, label in zip(run.sample_id, run.ground_truth)
    ])


def _metadata(run) -> dict:
    return {
        "model": run.group, "strategy": STRATEGIES[run.group], "seed": run.seed,
        "checkpoint_hash": run.provenance.get("checkpoint_sha256", ""),
        "data_fingerprint": _fingerprint(run), "sample_count": len(run.sample_id),
    }


def load_inputs(root: Path, seeds: list[int], official_name: str, calibration_name: str):
    official, calibration, official_paths, calibration_paths = {}, {}, {}, {}
    mapping = None
    for seed in seeds:
        reference_ids = reference_truth = None
        for group in GROUPS:
            run = _run_dir(root, group, seed)
            official_path = run / official_name
            calibration_path = run / calibration_name
            current_mapping = json.loads((run / "class_to_idx.json").read_text(encoding="utf-8"))
            if mapping is None:
                mapping = current_mapping
            elif mapping != current_mapping:
                raise ValueError(f"class mapping differs for {group} seed {seed}")
            test = load_export(official_path, group, "official_val", seed=seed)
            cal = load_export(calibration_path, group, "detector_calibration", seed=seed)
            if test.provenance.get("checkpoint_sha256") != cal.provenance.get("checkpoint_sha256"):
                raise ValueError(f"{group} seed {seed}: calibration and official checkpoints differ")
            if reference_ids is None:
                reference_ids, reference_truth = test.sample_id, test.ground_truth
            elif not np.array_equal(test.sample_id, reference_ids) or not np.array_equal(test.ground_truth, reference_truth):
                raise ValueError(f"official_val pairing failed at {group} seed {seed}")
            official[(group, seed)], calibration[(group, seed)] = test, cal
            official_paths[(group, seed)], calibration_paths[(group, seed)] = official_path, calibration_path
    return official, calibration, official_paths, calibration_paths, mapping


def _describe(values: np.ndarray, prefix: str) -> dict:
    if not len(values):
        return {f"{prefix}_{key}": None for key in ("mean", "median", "q1", "q3")}
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_q1": float(np.quantile(values, 0.25)),
        f"{prefix}_q3": float(np.quantile(values, 0.75)),
    }


def _transition_masks(reference, candidate) -> dict[str, np.ndarray]:
    return {
        "both_correct": reference.correct & candidate.correct,
        "both_wrong": reference.error & candidate.error,
        "corrected_by_candidate": reference.error & candidate.correct,
        "introduced_by_candidate": reference.correct & candidate.error,
    }


def _species_aggregate(values: np.ndarray, mask: np.ndarray, inverse: np.ndarray, count: int):
    sums = np.bincount(inverse[mask], weights=values[mask], minlength=count).astype(np.float64)
    counts = np.bincount(inverse[mask], minlength=count).astype(np.float64)
    return sums, counts


def _bootstrap_group_mean_difference(values_a, mask_a, values_b, mask_b, truth,
                                     replicates, rng, batch_size=256):
    species, inverse = np.unique(truth, return_inverse=True)
    a_sum, a_count = _species_aggregate(values_a, mask_a, inverse, len(species))
    b_sum, b_count = _species_aggregate(values_b, mask_b, inverse, len(species))
    output = []
    probabilities = np.full(len(species), 1.0 / len(species))
    for start in range(0, replicates, batch_size):
        size = min(batch_size, replicates - start)
        weights = rng.multinomial(len(species), probabilities, size=size)
        ac, bc = weights @ a_count, weights @ b_count
        valid = (ac > 0) & (bc > 0)
        delta = np.full(size, np.nan)
        delta[valid] = (weights[valid] @ a_sum) / ac[valid] - (weights[valid] @ b_sum) / bc[valid]
        output.append(delta)
    return np.concatenate(output)


def transition_analysis(plan, runs, replicates, random_seed, sample_output: Path | None = None):
    sample_rows, summary_rows, bootstrap_rows = [], [], []
    sample_handle = None
    sample_writer = None
    sample_fields = [
        "contrast", "reference", "candidate", "controlled", "factor", "seed",
        "transition", "reference_checkpoint_hash", "candidate_checkpoint_hash",
        "data_fingerprint", "sample_count", "sample_id", "species_id",
        "reference_prediction", "candidate_prediction", "reference_confidence",
        "candidate_confidence", "reference_risk", "candidate_risk",
        "reference_logit_margin", "candidate_logit_margin",
    ]
    if sample_output is not None:
        sample_handle = sample_output.open("w", newline="", encoding="utf-8")
        sample_writer = csv.DictWriter(sample_handle, fieldnames=sample_fields)
        sample_writer.writeheader()
    rng = np.random.default_rng(random_seed)
    try:
        for seed in sorted({value[1] for value in runs}):
          for comparison in plan["comparisons"]:
            reference = runs[(comparison["reference"], seed)]
            candidate = runs[(comparison["candidate"], seed)]
            masks = _transition_masks(reference, candidate)
            reference_conf = reference.confidence["sigmoid_logit_gap"]
            candidate_conf = candidate.confidence["sigmoid_logit_gap"]
            reference_for_log = np.clip(reference_conf, np.finfo(float).eps, 1 - np.finfo(float).eps)
            candidate_for_log = np.clip(candidate_conf, np.finfo(float).eps, 1 - np.finfo(float).eps)
            reference_risk, candidate_risk = 1 - reference_conf, 1 - candidate_conf
            for transition, mask in masks.items():
                base = {
                    "contrast": comparison["label"], "reference": comparison["reference"],
                    "candidate": comparison["candidate"], "controlled": comparison["controlled"],
                    "factor": comparison["factor"], "seed": seed, "transition": transition,
                    "reference_checkpoint_hash": reference.provenance.get("checkpoint_sha256", ""),
                    "candidate_checkpoint_hash": candidate.provenance.get("checkpoint_sha256", ""),
                    "data_fingerprint": _fingerprint(reference), "sample_count": len(reference.sample_id),
                }
                for index in np.flatnonzero(mask):
                    sample_row = {
                        **base, "sample_id": str(reference.sample_id[index]),
                        "species_id": int(reference.ground_truth[index]),
                        "reference_prediction": int(reference.prediction[index]),
                        "candidate_prediction": int(candidate.prediction[index]),
                        "reference_confidence": float(reference_conf[index]),
                        "candidate_confidence": float(candidate_conf[index]),
                        "reference_risk": float(reference_risk[index]),
                        "candidate_risk": float(candidate_risk[index]),
                        "reference_logit_margin": float(np.log(reference_for_log[index]) - np.log1p(-reference_for_log[index])),
                        "candidate_logit_margin": float(np.log(candidate_for_log[index]) - np.log1p(-candidate_for_log[index])),
                    }
                    if sample_writer is not None:
                        sample_writer.writerow(sample_row)
                    else:
                        sample_rows.append(sample_row)
                row = {**base, "samples": int(mask.sum()), "fraction": float(mask.mean())}
                row.update(_describe(reference_conf[mask], "reference_confidence"))
                row.update(_describe(candidate_conf[mask], "candidate_confidence"))
                row.update(_describe(reference_risk[mask], "reference_risk"))
                row.update(_describe(candidate_risk[mask], "candidate_risk"))
                summary_rows.append(row)
            definitions = (
                ("corrected_vs_persistent_reference_risk", reference_risk,
                 masks["corrected_by_candidate"], reference_risk, masks["both_wrong"]),
                ("introduced_vs_persistent_candidate_confidence", candidate_conf,
                 masks["introduced_by_candidate"], candidate_conf, masks["both_wrong"]),
            )
            for metric, values_a, mask_a, values_b, mask_b in definitions:
                point = (
                    float(values_a[mask_a].mean() - values_b[mask_b].mean())
                    if mask_a.any() and mask_b.any() else None
                )
                values = _bootstrap_group_mean_difference(
                    values_a, mask_a, values_b, mask_b, reference.ground_truth,
                    replicates, rng,
                )
                valid = values[np.isfinite(values)]
                lower, upper = np.quantile(valid, [0.025, 0.975]) if len(valid) else (None, None)
                bootstrap_rows.append({
                    "contrast": comparison["label"], "reference": comparison["reference"],
                    "candidate": comparison["candidate"], "controlled": comparison["controlled"],
                    "seed": seed, "metric": metric, "delta": point,
                    "ci_lower": float(lower) if lower is not None else None,
                    "ci_upper": float(upper) if upper is not None else None,
                    "valid_bootstrap_replicates": int(len(valid)), "replicates": replicates,
                    "data_fingerprint": _fingerprint(reference), "sample_count": len(reference.sample_id),
                })
    finally:
        if sample_handle is not None:
            sample_handle.close()
    return sample_rows, summary_rows, bootstrap_rows


def _temperature_stats(view: AlignedLogits, labels: np.ndarray, inverse_temperature: float,
                       device: str, batch_size: int, moments: bool):
    if device == "cpu":
        total_loss = total_gradient = total_hessian = 0.0
        n = len(labels)
        u = float(inverse_temperature)
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            z = np.asarray(view[np.arange(start, stop), slice(None)], dtype=np.float64)
            y = labels[start:stop]
            scaled = z * u
            maximum = scaled.max(axis=1, keepdims=True)
            exp_values = np.exp(scaled - maximum)
            normalizer = exp_values.sum(axis=1)
            logsumexp = maximum[:, 0] + np.log(normalizer)
            true = z[np.arange(len(y)), y]
            total_loss += float(np.sum(logsumexp - u * true))
            if moments:
                probabilities = exp_values / normalizer[:, None]
                mean = np.sum(probabilities * z, axis=1)
                second = np.sum(probabilities * z * z, axis=1)
                total_gradient += float(np.sum(mean - true))
                total_hessian += float(np.sum(second - mean * mean))
        return total_loss / n, total_gradient / n, total_hessian / n
    import torch
    total_loss = total_gradient = total_hessian = 0.0
    n = len(labels)
    torch_device = torch.device(device)
    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        row_indices = np.arange(start, stop)
        z = torch.as_tensor(
            np.asarray(view[row_indices, slice(None)], dtype=np.float32), device=torch_device
        )
        y = torch.as_tensor(labels[start:stop], dtype=torch.long, device=torch_device)
        u = float(inverse_temperature)
        scaled = z * u
        lse = torch.logsumexp(scaled, dim=1)
        true = z.gather(1, y[:, None]).squeeze(1)
        total_loss += float((lse - u * true).sum().item())
        if moments:
            probabilities = torch.softmax(scaled, dim=1)
            mean = (probabilities * z).sum(dim=1)
            second = (probabilities * z.square()).sum(dim=1)
            total_gradient += float((mean - true).sum().item())
            total_hessian += float((second - mean.square()).sum().item())
    return total_loss / n, total_gradient / n, total_hessian / n


def fit_temperature(view: AlignedLogits, labels: np.ndarray, device: str,
                    batch_size: int, max_iterations: int, tolerance: float = 1e-6):
    inverse = 1.0
    history = []
    converged = False
    for iteration in range(max_iterations):
        loss, gradient, hessian = _temperature_stats(
            view, labels, inverse, device, batch_size, moments=True
        )
        history.append((inverse, loss, gradient, hessian))
        if hessian <= 0 or not np.isfinite((loss, gradient, hessian)).all():
            raise ValueError("invalid temperature optimization curvature")
        proposal = inverse - gradient / hessian
        if proposal <= 0 or not np.isfinite(proposal):
            proposal = inverse / 2
        proposal = float(np.clip(proposal, inverse * 0.25, inverse * 4.0))
        proposal_loss, _, _ = _temperature_stats(
            view, labels, proposal, device, batch_size, moments=False
        )
        while proposal_loss > loss and abs(proposal - inverse) > tolerance * max(1.0, inverse):
            proposal = (proposal + inverse) / 2
            proposal_loss, _, _ = _temperature_stats(
                view, labels, proposal, device, batch_size, moments=False
            )
        if abs(proposal - inverse) <= tolerance * max(1.0, inverse):
            inverse = proposal
            converged = True
            break
        inverse = proposal
    final_loss, _, _ = _temperature_stats(view, labels, inverse, device, batch_size, moments=False)
    return 1.0 / inverse, final_loss, len(history), converged, history[0][1]


def _sigmoid_margin_confidence(confidence: np.ndarray, temperature: float) -> np.ndarray:
    confidence = np.clip(confidence, np.finfo(float).eps, 1 - np.finfo(float).eps)
    gap = np.log(confidence) - np.log1p(-confidence)
    scaled = gap / temperature
    positive = scaled >= 0
    result = np.empty_like(scaled)
    result[positive] = 1 / (1 + np.exp(-scaled[positive]))
    exponent = np.exp(scaled[~positive])
    result[~positive] = exponent / (1 + exponent)
    return result


def _reliability_bins(confidence, correct, bins=15, mode="equal_frequency"):
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    assignments = np.empty(len(confidence), dtype=np.int64)
    if mode == "equal_width":
        assignments[:] = np.minimum((confidence * bins).astype(int), bins - 1)
    elif mode == "equal_frequency":
        order = np.argsort(confidence, kind="stable")
        for bin_index, indices in enumerate(np.array_split(order, bins)):
            assignments[indices] = bin_index
    else:
        raise ValueError(mode)
    rows, ece = [], 0.0
    for bin_index in range(bins):
        mask = assignments == bin_index
        if not mask.any():
            rows.append({"bin": bin_index, "count": 0, "lower": None, "upper": None,
                         "mean_confidence": None, "empirical_accuracy": None, "absolute_gap": None})
            continue
        mean_conf, accuracy = float(confidence[mask].mean()), float(correct[mask].mean())
        gap = abs(accuracy - mean_conf)
        ece += mask.mean() * gap
        rows.append({
            "bin": bin_index, "count": int(mask.sum()),
            "lower": float(confidence[mask].min()), "upper": float(confidence[mask].max()),
            "mean_confidence": mean_conf, "empirical_accuracy": accuracy,
            "absolute_gap": gap,
        })
    return float(ece), rows, assignments


def evaluate_probabilities(view: AlignedLogits, labels: np.ndarray, temperature: float,
                           device: str, batch_size: int):
    n = len(labels)
    confidence = np.empty(n, dtype=np.float64)
    prediction = np.empty(n, dtype=np.int64)
    nll = np.empty(n, dtype=np.float64)
    brier = np.empty(n, dtype=np.float64)
    if device == "cpu":
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            z = np.asarray(view[np.arange(start, stop), slice(None)], dtype=np.float64) / float(temperature)
            maximum = z.max(axis=1, keepdims=True)
            exp_values = np.exp(z - maximum)
            probabilities = exp_values / exp_values.sum(axis=1, keepdims=True)
            y = labels[start:stop]
            predicted = probabilities.argmax(axis=1)
            true_probability = probabilities[np.arange(len(y)), y]
            confidence[start:stop] = probabilities[np.arange(len(y)), predicted]
            prediction[start:stop] = predicted
            nll[start:stop] = -np.log(np.clip(true_probability, 1e-30, None))
            brier[start:stop] = np.sum(probabilities * probabilities, axis=1) - 2 * true_probability + 1
    else:
        import torch
        torch_device = torch.device(device)
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            row_indices = np.arange(start, stop)
            z = torch.as_tensor(
                np.asarray(view[row_indices, slice(None)], dtype=np.float32), device=torch_device
            ) / float(temperature)
            y = torch.as_tensor(labels[start:stop], dtype=torch.long, device=torch_device)
            probabilities = torch.softmax(z, dim=1)
            max_values, predicted = probabilities.max(dim=1)
            true_probability = probabilities.gather(1, y[:, None]).squeeze(1)
            confidence[start:stop] = max_values.cpu().numpy()
            prediction[start:stop] = predicted.cpu().numpy()
            nll[start:stop] = (-torch.log(true_probability.clamp_min(1e-30))).cpu().numpy()
            brier[start:stop] = (
                probabilities.square().sum(dim=1) - 2 * true_probability + 1
            ).cpu().numpy()
    correct = prediction == labels
    ece_frequency, frequency_rows, assignments = _reliability_bins(
        confidence, correct, 15, "equal_frequency"
    )
    ece_width, width_rows, _ = _reliability_bins(confidence, correct, 15, "equal_width")
    return {
        "confidence": confidence, "prediction": prediction, "correct": correct,
        "nll_values": nll, "brier_values": brier,
        "accuracy": float(correct.mean()), "nll": float(nll.mean()),
        "brier": float(brier.mean()), "ece_equal_frequency_15": ece_frequency,
        "adaptive_ece_15": ece_frequency, "ece_equal_width_15": ece_width,
        "frequency_bins": frequency_rows, "width_bins": width_rows,
        "frequency_assignments": assignments,
    }


def fit_all_temperatures(calibration, calibration_paths, device, batch_size, max_iterations):
    temperatures, rows = {}, []
    for key in sorted(calibration, key=lambda value: (value[1], GROUPS.index(value[0]))):
        run = calibration[key]
        view = _load_logits(calibration_paths[key], run)
        temperature, final_nll, iterations, converged, initial_nll = fit_temperature(
            view, run.ground_truth, device, batch_size, max_iterations
        )
        view.close()
        if not converged:
            raise RuntimeError(f"{key}: temperature optimization did not converge")
        if final_nll > initial_nll + 1e-8:
            raise RuntimeError(f"{key}: temperature scaling increased calibration NLL")
        temperatures[key] = temperature
        rows.append({
            **_metadata(run), "temperature": temperature, "initial_nll": initial_nll,
            "final_nll": final_nll, "iterations": iterations, "converged": int(converged),
            "optimization": "exact_multiclass_NLL_Newton_inverse_temperature",
            "device": device,
        })
    return temperatures, rows


def _bootstrap_paired_means(ref_values, cand_values, truth, replicates, rng, batch_size=256):
    species, inverse = np.unique(truth, return_inverse=True)
    ref_sum = np.bincount(inverse, weights=ref_values, minlength=len(species))
    cand_sum = np.bincount(inverse, weights=cand_values, minlength=len(species))
    counts = np.bincount(inverse, minlength=len(species))
    probabilities = np.full(len(species), 1 / len(species))
    output = []
    for start in range(0, replicates, batch_size):
        size = min(batch_size, replicates - start)
        weights = rng.multinomial(len(species), probabilities, size=size)
        total = weights @ counts
        output.append(((weights @ cand_sum) - (weights @ ref_sum)) / total)
    return np.concatenate(output)


def select_review_thresholds(calibration, temperatures):
    thresholds, state = [], {}
    for key in sorted(calibration, key=lambda value: (value[1], GROUPS.index(value[0]))):
        cal, temperature = calibration[key], temperatures[key]
        cal_conf = _sigmoid_margin_confidence(cal.confidence["sigmoid_logit_gap"], temperature)
        for target in TARGET_RECALLS:
            threshold, boundary = select_low_confidence_threshold(cal.error, cal_conf, target)
            cal_metrics = threshold_metrics(cal.error, cal_conf, threshold)
            base = {**_metadata(cal), "target_error_recall": target}
            thresholds.append({
                **base, "temperature": temperature, "confidence_threshold": threshold,
                "boundary_confidence": boundary,
                "calibration_actual_error_recall": cal_metrics["error_recall"],
                "tie_rule": "include_all_boundary_ties",
            })
            state[(key[0], key[1], target)] = threshold
    return thresholds, state


def review_workload(plan, official, temperatures, threshold_state, replicates, random_seed):
    workload, state = [], {}
    for key in sorted(official, key=lambda value: (value[1], GROUPS.index(value[0]))):
        test, temperature = official[key], temperatures[key]
        test_conf = _sigmoid_margin_confidence(test.confidence["sigmoid_logit_gap"], temperature)
        for target in TARGET_RECALLS:
            threshold = threshold_state[(key[0], key[1], target)]
            metrics = threshold_metrics(test.error, test_conf, threshold)
            base = {**_metadata(test), "target_error_recall": target}
            alarm = test_conf < threshold
            workload.append({
                **base, "temperature": temperature, "confidence_threshold": threshold,
                "actual_error_recall": metrics["error_recall"],
                "review_fraction": metrics["prediction_rejection_rate"],
                "review_count": int(alarm.sum()), "error_precision": metrics["error_precision"],
                "correct_prediction_fpr": metrics["correct_prediction_fpr"],
                "unreviewed_remaining_errors": metrics["fn"],
                "unreviewed_residual_error_rate": metrics["accepted_residual_error_rate"],
            })
            state[(key[0], key[1], target)] = alarm.astype(float)
    contrasts = []
    rng = np.random.default_rng(random_seed)
    for seed in sorted({key[1] for key in official}):
        for comparison in plan["comparisons"]:
            reference = official[(comparison["reference"], seed)]
            candidate = official[(comparison["candidate"], seed)]
            for target in TARGET_RECALLS:
                ref_alarm = state[(comparison["reference"], seed, target)]
                cand_alarm = state[(comparison["candidate"], seed, target)]
                values = _bootstrap_paired_means(
                    ref_alarm, cand_alarm, reference.ground_truth, replicates, rng
                )
                lower, upper = np.quantile(values, [0.025, 0.975])
                delta_fraction = float(cand_alarm.mean() - ref_alarm.mean())
                for metric, point, lo, hi in (
                    ("review_fraction", delta_fraction, lower, upper),
                    ("review_count", delta_fraction * len(ref_alarm),
                     lower * len(ref_alarm), upper * len(ref_alarm)),
                ):
                    contrasts.append({
                        "contrast": comparison["label"], "reference": comparison["reference"],
                        "candidate": comparison["candidate"], "controlled": comparison["controlled"],
                        "factor": comparison["factor"], "seed": seed,
                        "target_error_recall": target, "metric": metric, "delta": point,
                        "ci_lower": float(lo), "ci_upper": float(hi), "replicates": replicates,
                        "data_fingerprint": _fingerprint(reference), "sample_count": len(ref_alarm),
                    })
    return workload, contrasts


def _fixed_bin_species_aggregates(result, truth):
    species, inverse = np.unique(truth, return_inverse=True)
    bins = 15
    count = np.zeros((len(species), bins), dtype=np.float64)
    confidence = np.zeros_like(count)
    correct = np.zeros_like(count)
    assignments = result["frequency_assignments"]
    for bin_index in range(bins):
        mask = assignments == bin_index
        count[:, bin_index] = np.bincount(inverse[mask], minlength=len(species))
        confidence[:, bin_index] = np.bincount(
            inverse[mask], weights=result["confidence"][mask], minlength=len(species)
        )
        correct[:, bin_index] = np.bincount(
            inverse[mask], weights=result["correct"][mask], minlength=len(species)
        )
    return species, count, confidence, correct


def _weighted_ece(weights, aggregates):
    _, count, confidence, correct = aggregates
    bin_count = weights @ count
    conf_sum = weights @ confidence
    correct_sum = weights @ correct
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.abs(correct_sum / bin_count - conf_sum / bin_count)
    gap[~np.isfinite(gap)] = 0
    return np.sum(gap * bin_count, axis=1) / np.sum(bin_count, axis=1)


def calibration_analysis(plan, official, official_paths, temperatures, device,
                         batch_size, replicates, random_seed):
    metrics_rows, bin_rows, results = [], [], {}
    for key in sorted(official, key=lambda value: (value[1], GROUPS.index(value[0]))):
        run = official[key]
        view = _load_logits(official_paths[key], run)
        for phase, temperature in (("before", 1.0), ("after", temperatures[key])):
            result = evaluate_probabilities(view, run.ground_truth, temperature, device, batch_size)
            if not np.array_equal(result["prediction"], run.prediction):
                raise RuntimeError(f"{key}: temperature scaling changed or disagreed with Top-1 prediction")
            results[(key[0], key[1], phase)] = result
            metrics_rows.append({
                **_metadata(run), "phase": phase, "temperature": temperature,
                "accuracy": result["accuracy"], "nll": result["nll"],
                "brier": result["brier"],
                "ece_equal_frequency_15": result["ece_equal_frequency_15"],
                "adaptive_ece_15": result["adaptive_ece_15"],
                "ece_equal_width_15": result["ece_equal_width_15"],
            })
            for binning, rows in (("equal_frequency", result["frequency_bins"]),
                                  ("equal_width", result["width_bins"])):
                for row in rows:
                    bin_rows.append({**_metadata(run), "phase": phase,
                                     "temperature": temperature, "binning": binning, **row})
        view.close()
    contrast_rows = []
    rng = np.random.default_rng(random_seed)
    for seed in sorted({key[1] for key in official}):
        for comparison in plan["comparisons"]:
            reference_run = official[(comparison["reference"], seed)]
            species = np.unique(reference_run.ground_truth)
            probabilities = np.full(len(species), 1 / len(species))
            for phase in ("before", "after"):
                reference = results[(comparison["reference"], seed, phase)]
                candidate = results[(comparison["candidate"], seed, phase)]
                ref_ece_agg = _fixed_bin_species_aggregates(reference, reference_run.ground_truth)
                cand_ece_agg = _fixed_bin_species_aggregates(candidate, reference_run.ground_truth)
                delta_samples = {"nll": [], "brier": [], "ece_equal_frequency_15": []}
                _, inverse = np.unique(reference_run.ground_truth, return_inverse=True)
                counts = np.bincount(inverse, minlength=len(species))
                ref_nll = np.bincount(inverse, weights=reference["nll_values"], minlength=len(species))
                cand_nll = np.bincount(inverse, weights=candidate["nll_values"], minlength=len(species))
                ref_brier = np.bincount(inverse, weights=reference["brier_values"], minlength=len(species))
                cand_brier = np.bincount(inverse, weights=candidate["brier_values"], minlength=len(species))
                for start in range(0, replicates, 256):
                    size = min(256, replicates - start)
                    weights = rng.multinomial(len(species), probabilities, size=size)
                    total = weights @ counts
                    delta_samples["nll"].append(((weights @ cand_nll) - (weights @ ref_nll)) / total)
                    delta_samples["brier"].append(((weights @ cand_brier) - (weights @ ref_brier)) / total)
                    delta_samples["ece_equal_frequency_15"].append(
                        _weighted_ece(weights, cand_ece_agg) - _weighted_ece(weights, ref_ece_agg)
                    )
                points = {
                    "nll": candidate["nll"] - reference["nll"],
                    "brier": candidate["brier"] - reference["brier"],
                    "ece_equal_frequency_15": (
                        candidate["ece_equal_frequency_15"] - reference["ece_equal_frequency_15"]
                    ),
                }
                for metric, chunks in delta_samples.items():
                    values = np.concatenate(chunks)
                    lower, upper = np.quantile(values, [0.025, 0.975])
                    contrast_rows.append({
                        "contrast": comparison["label"], "reference": comparison["reference"],
                        "candidate": comparison["candidate"], "controlled": comparison["controlled"],
                        "factor": comparison["factor"], "seed": seed, "phase": phase,
                        "metric": metric, "delta": points[metric],
                        "ci_lower": float(lower), "ci_upper": float(upper),
                        "replicates": replicates, "data_fingerprint": _fingerprint(reference_run),
                        "sample_count": len(reference_run.sample_id),
                    })
    for key, run in official.items():
        before = results[(key[0], key[1], "before")]
        after = results[(key[0], key[1], "after")]
        species, inverse = np.unique(run.ground_truth, return_inverse=True)
        probabilities = np.full(len(species), 1 / len(species))
        counts = np.bincount(inverse, minlength=len(species))
        before_ece = _fixed_bin_species_aggregates(before, run.ground_truth)
        after_ece = _fixed_bin_species_aggregates(after, run.ground_truth)
        per_species = {
            "nll": (
                np.bincount(inverse, weights=before["nll_values"], minlength=len(species)),
                np.bincount(inverse, weights=after["nll_values"], minlength=len(species)),
            ),
            "brier": (
                np.bincount(inverse, weights=before["brier_values"], minlength=len(species)),
                np.bincount(inverse, weights=after["brier_values"], minlength=len(species)),
            ),
        }
        samples = {"nll": [], "brier": [], "ece_equal_frequency_15": []}
        for start in range(0, replicates, 256):
            size = min(256, replicates - start)
            weights = rng.multinomial(len(species), probabilities, size=size)
            total = weights @ counts
            for metric in ("nll", "brier"):
                before_sum, after_sum = per_species[metric]
                samples[metric].append(((weights @ after_sum) - (weights @ before_sum)) / total)
            samples["ece_equal_frequency_15"].append(
                _weighted_ece(weights, after_ece) - _weighted_ece(weights, before_ece)
            )
        points = {
            "nll": after["nll"] - before["nll"],
            "brier": after["brier"] - before["brier"],
            "ece_equal_frequency_15": (
                after["ece_equal_frequency_15"] - before["ece_equal_frequency_15"]
            ),
        }
        for metric, chunks in samples.items():
            values = np.concatenate(chunks)
            lower, upper = np.quantile(values, [0.025, 0.975])
            contrast_rows.append({
                "contrast": f"{key[0]}_after-before", "reference": "before",
                "candidate": "after", "controlled": True,
                "factor": "temperature_scaling", "seed": key[1], "phase": "within_model",
                "metric": metric, "delta": points[metric],
                "ci_lower": float(lower), "ci_upper": float(upper),
                "replicates": replicates, "data_fingerprint": _fingerprint(run),
                "sample_count": len(run.sample_id),
            })
    return metrics_rows, bin_rows, contrast_rows, results


def make_transition_plot(plan, runs, output: Path, random_seed: int):
    rng = np.random.default_rng(random_seed)
    controlled = [item for item in plan["comparisons"] if item["controlled"]]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), squeeze=False)
    for ax, comparison in zip(axes.flat, controlled):
        values = {name: [] for name in TRANSITIONS}
        for seed in sorted({key[1] for key in runs}):
            ref, cand = runs[(comparison["reference"], seed)], runs[(comparison["candidate"], seed)]
            masks = _transition_masks(ref, cand)
            risk = 1 - cand.confidence["sigmoid_logit_gap"]
            for name, mask in masks.items():
                values[name].extend(risk[mask].tolist())
        data, positions = [], []
        for position, name in enumerate(TRANSITIONS, 1):
            current = np.asarray(values[name])
            if len(current) > 2000:
                current = rng.choice(current, 2000, replace=False)
            if len(current):
                data.append(current)
                positions.append(position)
        if data:
            ax.violinplot(data, positions=positions, showmedians=True, showextrema=False)
        ax.set_xticks(range(1, 5), ("Both\ncorrect", "Both\nwrong", "Corrected", "Introduced"), fontsize=8)
        ax.set_title(comparison["label"])
        ax.set_ylabel("Candidate error risk")
        ax.grid(axis="y", alpha=0.2)
    for ax in axes.flat[len(controlled):]:
        ax.axis("off")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output.with_suffix(f".{suffix}"), dpi=220)
    plt.close(fig)


def make_workload_plot(rows, output: Path):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for group in GROUPS:
        group_rows = [row for row in rows if row["model"] == group]
        x, y = [], []
        for target in TARGET_RECALLS:
            selected = [row["review_fraction"] for row in group_rows if row["target_error_recall"] == target]
            x.append(target); y.append(float(np.mean(selected)))
        ax.plot(x, y, marker="o", label=group)
    ax.set_xlabel("Target error recall")
    ax.set_ylabel("Official-val review fraction")
    ax.set_xticks(TARGET_RECALLS)
    ax.grid(alpha=0.2)
    ax.legend(ncol=4, frameon=False)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output.with_suffix(f".{suffix}"), dpi=220)
    plt.close(fig)


def make_reliability_plot(bin_rows, output: Path):
    fig, axes = plt.subplots(4, 2, figsize=(11, 16))
    for ax, group in zip(axes.flat, GROUPS):
        ax.plot([0, 1], [0, 1], "--", color="black", lw=1)
        for phase, color in (("before", "#E45756"), ("after", "#4C78A8")):
            selected = [row for row in bin_rows if row["model"] == group and row["phase"] == phase
                        and row["binning"] == "equal_frequency" and row["count"]]
            by_bin = {}
            for row in selected:
                by_bin.setdefault(row["bin"], []).append(row)
            x = [np.mean([item["mean_confidence"] for item in by_bin[index]]) for index in sorted(by_bin)]
            y = [np.mean([item["empirical_accuracy"] for item in by_bin[index]]) for index in sorted(by_bin)]
            ax.plot(x, y, marker="o", ms=3, color=color, label=phase)
        ax.set_title(group); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy"); ax.grid(alpha=0.2); ax.legend(frameon=False)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output.with_suffix(f".{suffix}"), dpi=220)
    plt.close(fig)


def analyze_supplemental(classifier_root: Path, seeds: list[int], official_name: str,
                         calibration_name: str, output: Path, plan_path: Path,
                         bootstrap_replicates: int, random_seed: int,
                         temperature_device: str, calibration_batch_size: int,
                         temperature_iterations: int):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite result directory: {output}")
    output.mkdir(parents=True)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    official, calibration, official_paths, calibration_paths, mapping = load_inputs(
        classifier_root, seeds, official_name, calibration_name
    )
    temperatures, temperature_rows = fit_all_temperatures(
        calibration, calibration_paths, temperature_device,
        calibration_batch_size, temperature_iterations,
    )
    write_csv(output / "temperature_parameters.csv", temperature_rows)
    thresholds, threshold_state = select_review_thresholds(calibration, temperatures)
    write_csv(output / "review_thresholds.csv", thresholds)

    transition_samples, transition_summary, transition_bootstrap = transition_analysis(
        plan, official, bootstrap_replicates, random_seed,
        sample_output=output / "transition_samples.csv",
    )
    write_csv(output / "transition_summary.csv", transition_summary)
    write_csv(output / "transition_bootstrap.csv", transition_bootstrap)

    workload, workload_contrasts = review_workload(
        plan, official, temperatures, threshold_state, bootstrap_replicates, random_seed + 1
    )
    write_csv(output / "review_workload.csv", workload)
    write_csv(output / "review_workload_contrasts.csv", workload_contrasts)

    calibration_metrics, calibration_bins, calibration_contrasts, _ = calibration_analysis(
        plan, official, official_paths, temperatures, temperature_device,
        calibration_batch_size, bootstrap_replicates, random_seed + 2,
    )
    write_csv(output / "calibration_metrics.csv", calibration_metrics)
    write_csv(output / "calibration_bins.csv", calibration_bins)
    write_csv(output / "calibration_contrasts.csv", calibration_contrasts)
    figures = output / "figures"
    figures.mkdir()
    make_transition_plot(plan, official, figures / "transition_confidence", random_seed)
    make_workload_plot(workload, figures / "review_workload")
    make_reliability_plot(calibration_bins, figures / "reliability_diagrams")
    shutil.copy2(plan_path, output / "analysis_plan.json")
    write_json(output / "environment.json", {
        "python": sys.version, "platform": platform.platform(), "command": sys.argv,
        "seeds": seeds, "bootstrap_replicates": bootstrap_replicates,
        "random_seed": random_seed, "temperature_device": temperature_device,
        "calibration_batch_size": calibration_batch_size,
        "temperature_iterations": temperature_iterations,
        "class_mapping_sha256": stable_json_digest(mapping),
    })
    write_json(output / "complete.json", {
        "status": "complete", "experiments": [
            "four_way_transition_confidence", "fixed_recall_review_workload",
            "probability_calibration",
        ],
        "groups": list(GROUPS), "seeds": seeds,
        "target_error_recalls": list(TARGET_RECALLS),
        "temperature_source": "detector_calibration",
        "final_evaluation_split": "official_val",
    })
    return output


def parse_args():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--classifier-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--official-export-name", default="official_val_export")
    parser.add_argument("--calibration-export-name", default="detector_calibration_export")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=HERE / "analysis_plan.json")
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--random-seed", type=int, default=20261201)
    parser.add_argument("--temperature-device", default="cuda")
    parser.add_argument("--calibration-batch-size", type=int, default=1024)
    parser.add_argument("--temperature-iterations", type=int, default=15)
    return parser.parse_args()


def main():
    args = parse_args()
    if min(args.bootstrap_replicates, args.calibration_batch_size, args.temperature_iterations) <= 0:
        raise ValueError("replicates, batch size, and temperature iterations must be positive")
    print(analyze_supplemental(
        args.classifier_root, sorted(set(args.seeds)), args.official_export_name,
        args.calibration_export_name, args.output, args.plan,
        args.bootstrap_replicates, args.random_seed, args.temperature_device,
        args.calibration_batch_size, args.temperature_iterations,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
