"""Seed-42 Q2 pipeline: audit, paired analysis, bootstrap, plots, and report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "q2_mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .metrics import (
        classification_metrics,
        detection_metrics,
        margin_confidence,
        select_low_confidence_threshold,
        threshold_metrics,
    )
else:
    from metrics import (
        classification_metrics,
        detection_metrics,
        margin_confidence,
        select_low_confidence_threshold,
        threshold_metrics,
    )


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_PLAN = HERE / "analysis_plan.json"
DEFAULT_CLASSIFIER_ROOT = REPO_ROOT / "Classifier" / "outputs"
DEFAULT_RESULTS = HERE / "results"
GROUPS = ("A", "B", "C", "D", "G", "H", "I")
SEED = 42
REQUIRED_RUN_FILES = (
    "config.json", "best.pt", "class_to_idx.json", "data_audit.json",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path, block_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def stable_json_digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def run_dir(root, group):
    return Path(root) / group / f"seed_{SEED}"


def export_dir(root, group, name):
    return run_dir(root, group) / name


def validate_plan(plan):
    scope = plan.get("scope", {})
    if tuple(scope.get("groups", ())) != GROUPS or scope.get("seeds") != [SEED]:
        raise ValueError("Q2 plan must contain exactly A/B/C/D/G/H/I at seed 42")
    definition = plan.get("primary_score", {}).get("confidence_definition")
    if definition != "sigmoid(top1_logit - top2_logit)":
        raise ValueError("Primary score definition drifted from the locked Q2 plan")
    if plan.get("delta_convention") != "candidate_minus_reference":
        raise ValueError("Unexpected delta convention")


def audit_runs(classifier_root, official_export_name, output, hash_checkpoints=True):
    classifier_root = Path(classifier_root)
    reports = []
    mapping_digests = []
    data_digests = []
    for group in GROUPS:
        run = run_dir(classifier_root, group)
        missing = [name for name in REQUIRED_RUN_FILES if not (run / name).is_file()]
        official = run / official_export_name
        export_missing = [name for name in ("samples.csv", "complete.json", "provenance.json")
                          if not (official / name).is_file()]
        item = {
            "group": group,
            "seed": SEED,
            "run_dir": str(run.resolve()),
            "official_export": str(official.resolve()),
            "missing_run_files": missing,
            "missing_export_files": export_missing,
            "status": "complete" if not missing and not export_missing else "incomplete",
        }
        if (run / "config.json").is_file():
            cfg = read_json(run / "config.json")
            item["config_group"] = cfg.get("group")
            item["config_seed"] = cfg.get("seed")
            if cfg.get("group") != group or cfg.get("seed") != SEED:
                item.setdefault("errors", []).append("config group/seed mismatch")
                item["status"] = "invalid"
        if (run / "class_to_idx.json").is_file():
            mapping = read_json(run / "class_to_idx.json")
            item["class_mapping_sha256"] = stable_json_digest(mapping)
            item["classes"] = len(mapping)
            mapping_digests.append(item["class_mapping_sha256"])
        if (run / "data_audit.json").is_file():
            item["data_audit_sha256"] = stable_json_digest(read_json(run / "data_audit.json"))
            data_digests.append(item["data_audit_sha256"])
        if (run / "best.pt").is_file():
            item["checkpoint_bytes"] = (run / "best.pt").stat().st_size
            item["checkpoint_sha256"] = (
                sha256_file(run / "best.pt") if hash_checkpoints else "skipped"
            )
        if (official / "complete.json").is_file():
            complete = read_json(official / "complete.json")
            item["official_rows"] = complete.get("rows")
        if (official / "provenance.json").is_file():
            provenance = read_json(official / "provenance.json")
            item["export_checkpoint_sha256"] = provenance.get("checkpoint_sha256")
            item["export_split_dir"] = provenance.get("split_dir")
            if provenance.get("group") not in (None, group):
                item.setdefault("errors", []).append("provenance group mismatch")
                item["status"] = "invalid"
            if hash_checkpoints and item.get("checkpoint_sha256") and provenance.get("checkpoint_sha256"):
                if item["checkpoint_sha256"] != provenance["checkpoint_sha256"]:
                    item.setdefault("errors", []).append("checkpoint hash mismatch")
                    item["status"] = "invalid"
        reports.append(item)

    mappings_match = len(mapping_digests) == len(GROUPS) and len(set(mapping_digests)) == 1
    data_audits_match = len(data_digests) == len(GROUPS) and len(set(data_digests)) == 1
    ready = all(item["status"] == "complete" for item in reports)
    payload = {
        "created_utc": utc_now(),
        "classifier_root": str(classifier_root.resolve()),
        "official_export_name": official_export_name,
        "groups": list(GROUPS),
        "seeds": [SEED],
        "runs": reports,
        "class_mappings_match": mappings_match,
        "data_audits_match": data_audits_match,
        "analysis_ready": bool(ready and mappings_match and data_audits_match),
    }
    if ready and not mappings_match:
        payload.setdefault("errors", []).append("class mappings differ across groups")
    if ready and not data_audits_match:
        payload.setdefault("errors", []).append("data audits differ across groups")
    write_json(output, payload)
    return payload


@dataclass
class RunData:
    group: str
    seed: int
    sample_id: np.ndarray
    ground_truth: np.ndarray
    prediction: np.ndarray
    correct: np.ndarray
    frequency_group: np.ndarray
    confidence: dict
    provenance: dict
    num_classes: int

    @property
    def error(self):
        return ~self.correct


def _float_column(rows, name):
    try:
        result = np.asarray([float(row[name]) for row in rows], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid or missing numeric column {name!r}") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"column {name!r} contains non-finite values")
    return result


def load_export(path, group, expected_split="official_val", seed=SEED):
    path = Path(path)
    for name in ("samples.csv", "complete.json", "provenance.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    complete = read_json(path / "complete.json")
    provenance = read_json(path / "provenance.json")
    split_name = Path(provenance.get("split_dir", "")).name
    if split_name != expected_split:
        raise ValueError(f"{group}: expected split {expected_split!r}, got {split_name!r}")
    with (path / "samples.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        required = {"sample_id", "ground_truth", "prediction", "correct", "top1_logit", "top2_logit"}
        missing = sorted(required - fieldnames)
        if missing:
            raise ValueError(f"{path / 'samples.csv'} missing columns {missing}")
        rows = list(reader)
    if len(rows) != int(complete.get("rows", -1)):
        raise ValueError(f"{group}: samples.csv row count disagrees with complete.json")
    ids = np.asarray([row["sample_id"] for row in rows], dtype=str)
    if len(set(ids.tolist())) != len(ids):
        raise ValueError(f"{group}: duplicate sample_id")
    order = np.argsort(ids, kind="stable")
    rows = [rows[index] for index in order]
    ids = ids[order]
    truth = np.asarray([int(row["ground_truth"]) for row in rows], dtype=np.int64)
    prediction = np.asarray([int(row["prediction"]) for row in rows], dtype=np.int64)
    correct = np.asarray([int(row["correct"]) for row in rows], dtype=np.int8)
    if not set(np.unique(correct).tolist()).issubset({0, 1}):
        raise ValueError(f"{group}: correct must be binary")
    if not np.array_equal(correct.astype(bool), truth == prediction):
        raise ValueError(f"{group}: correct column disagrees with ground_truth/prediction")
    top1 = _float_column(rows, "top1_logit")
    top2 = _float_column(rows, "top2_logit")
    confidence = {"sigmoid_logit_gap": margin_confidence(top1, top2)}
    if "max_softmax" in fieldnames:
        confidence["max_softmax"] = _float_column(rows, "max_softmax")
    sigmoid_name = "max_sigmoid" if "max_sigmoid" in fieldnames else (
        "max_sigmoid_probability" if "max_sigmoid_probability" in fieldnames else None
    )
    if sigmoid_name:
        confidence["max_sigmoid"] = _float_column(rows, sigmoid_name)
    for name, values in confidence.items():
        if np.any((values < 0) | (values > 1)):
            raise ValueError(f"{group}: {name} must be in [0, 1]")
    frequency = np.asarray([
        row.get("class_frequency_group", "") or "unknown" for row in rows
    ], dtype=str)
    mapping = provenance.get("class_to_idx")
    num_classes = len(mapping) if isinstance(mapping, dict) else int(max(truth.max(), prediction.max()) + 1)
    return RunData(
        group=group, seed=int(seed), sample_id=ids, ground_truth=truth,
        prediction=prediction, correct=correct.astype(bool), frequency_group=frequency,
        confidence=confidence, provenance=provenance, num_classes=num_classes,
    )


def assert_paired(runs, expected_samples, expected_species):
    reference = runs[GROUPS[0]]
    errors = []
    for group, run in runs.items():
        if not np.array_equal(run.sample_id, reference.sample_id):
            errors.append(f"{group}: sample_id set/order differs")
        if not np.array_equal(run.ground_truth, reference.ground_truth):
            errors.append(f"{group}: ground_truth differs")
        if expected_samples is not None and len(run.sample_id) != expected_samples:
            errors.append(f"{group}: expected {expected_samples} samples, got {len(run.sample_id)}")
    species = len(np.unique(reference.ground_truth))
    if expected_species is not None and species != expected_species:
        errors.append(f"expected {expected_species} species, got {species}")
    if errors:
        raise ValueError("paired input audit failed: " + "; ".join(errors))


def score_metrics(run, score):
    result = detection_metrics(run.error, run.confidence[score])
    return {key: value for key, value in result.items() if key not in ("coverage", "risk")}


def per_run_row(run):
    row = {"group": run.group, "seed": run.seed, "samples": len(run.sample_id)}
    row.update(classification_metrics(run.ground_truth, run.prediction, run.num_classes))
    primary = detection_metrics(run.error, run.confidence["sigmoid_logit_gap"])
    for key, value in primary.items():
        if key not in ("coverage", "risk"):
            row[key] = value
    for score in ("max_softmax", "max_sigmoid"):
        if score in run.confidence:
            secondary = detection_metrics(run.error, run.confidence[score])
            for key, value in secondary.items():
                if key not in ("coverage", "risk"):
                    row[f"{score}_{key}"] = value
    for frequency in ("head", "medium", "tail"):
        mask = run.frequency_group == frequency
        row[f"{frequency}_accuracy"] = float(run.correct[mask].mean()) if mask.any() else None
        row[f"{frequency}_samples"] = int(mask.sum())
    return row


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_canonical_predictions(output_dir, run):
    path = Path(output_dir) / f"{run.group}_seed_{run.seed}.csv"
    fieldnames = [
        "sample_id", "ground_truth", "prediction", "correct", "error",
        "class_frequency_group", "sigmoid_logit_gap_confidence",
        "sigmoid_logit_gap_risk", "max_softmax", "max_sigmoid",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(len(run.sample_id)):
            primary = float(run.confidence["sigmoid_logit_gap"][index])
            writer.writerow({
                "sample_id": run.sample_id[index],
                "ground_truth": int(run.ground_truth[index]),
                "prediction": int(run.prediction[index]),
                "correct": int(run.correct[index]),
                "error": int(run.error[index]),
                "class_frequency_group": run.frequency_group[index],
                "sigmoid_logit_gap_confidence": primary,
                "sigmoid_logit_gap_risk": 1.0 - primary,
                "max_softmax": (
                    float(run.confidence["max_softmax"][index])
                    if "max_softmax" in run.confidence else ""
                ),
                "max_sigmoid": (
                    float(run.confidence["max_sigmoid"][index])
                    if "max_sigmoid" in run.confidence else ""
                ),
            })


def delta_row(comparison, metrics_by_group):
    ref = metrics_by_group[comparison["reference"]]
    cand = metrics_by_group[comparison["candidate"]]
    row = {
        "contrast": comparison["label"],
        "reference": comparison["reference"],
        "candidate": comparison["candidate"],
        "controlled": comparison["controlled"],
        "factor": comparison["factor"],
        "seed": SEED,
    }
    for metric in ("accuracy", "auroc_error", "fpr_at_95_tpr", "eaurc"):
        row[f"reference_{metric}"] = ref[metric]
        row[f"candidate_{metric}"] = cand[metric]
        row[f"delta_{metric}"] = cand[metric] - ref[metric]
    da, du, de = row["delta_accuracy"], row["delta_auroc_error"], row["delta_eaurc"]
    if da > 0 and du > 0 and de < 0:
        row["consistency_class"] = "consistent_improvement"
    elif da > 0 and (du < 0 or de > 0):
        row["consistency_class"] = "accuracy_detectability_tradeoff"
    elif da < 0 and du > 0:
        row["consistency_class"] = "reverse_tradeoff"
    else:
        row["consistency_class"] = "mixed_or_no_change"
    return row


def frequency_metric_rows(runs):
    rows = []
    for group in GROUPS:
        run = runs[group]
        for frequency in ("head", "medium", "tail"):
            mask = run.frequency_group == frequency
            row = {
                "group": group, "seed": SEED, "frequency_group": frequency,
                "samples": int(mask.sum()),
            }
            if not mask.any():
                row.update({
                    "accuracy": None, "error_rate": None, "auroc_error": None,
                    "fpr_at_95_tpr": None, "error_auprc": None,
                    "normalized_error_auprc": None, "aurc": None, "eaurc": None,
                })
            else:
                metrics = detection_metrics(
                    run.error[mask], run.confidence["sigmoid_logit_gap"][mask]
                )
                row["accuracy"] = float(run.correct[mask].mean())
                for key in (
                    "error_rate", "auroc_error", "fpr_at_95_tpr", "error_auprc",
                    "normalized_error_auprc", "aurc", "eaurc",
                ):
                    row[key] = metrics[key]
            rows.append(row)
    return rows


def transition_rows(plan, runs):
    rows = []
    for comparison in plan["comparisons"]:
        reference = runs[comparison["reference"]]
        candidate = runs[comparison["candidate"]]
        masks = {
            "both_correct": reference.correct & candidate.correct,
            "both_wrong": reference.error & candidate.error,
            "corrected_by_candidate": reference.error & candidate.correct,
            "introduced_by_candidate": reference.correct & candidate.error,
        }
        for transition, mask in masks.items():
            ref_values = reference.confidence["sigmoid_logit_gap"][mask]
            cand_values = candidate.confidence["sigmoid_logit_gap"][mask]
            rows.append({
                "contrast": comparison["label"],
                "reference": comparison["reference"],
                "candidate": comparison["candidate"],
                "controlled": comparison["controlled"],
                "transition": transition,
                "samples": int(mask.sum()),
                "fraction": float(mask.mean()),
                "reference_confidence_mean": float(ref_values.mean()) if len(ref_values) else None,
                "reference_confidence_median": float(np.median(ref_values)) if len(ref_values) else None,
                "candidate_confidence_mean": float(cand_values.mean()) if len(cand_values) else None,
                "candidate_confidence_median": float(np.median(cand_values)) if len(cand_values) else None,
            })
    return rows


def factorial_rows(metrics_by_group):
    """A-D 2x2 effects: BCE-CE, LoRA-Head, and difference-in-differences."""
    rows = []
    for metric in ("accuracy", "auroc_error", "fpr_at_95_tpr", "eaurc"):
        values = {group: metrics_by_group[group][metric] for group in "ABCD"}
        effects = {
            "classification_objective_BCE_minus_CE": ((values["B"] + values["D"]) - (values["A"] + values["C"])) / 2,
            "trainable_scope_LoRA_minus_Head": ((values["C"] + values["D"]) - (values["A"] + values["B"])) / 2,
            "interaction_difference_in_differences": (values["D"] - values["C"]) - (values["B"] - values["A"]),
        }
        for effect, estimate in effects.items():
            rows.append({
                "seed": SEED, "metric": metric, "effect": effect,
                "estimate": estimate,
                "interpretation": "descriptive_single_seed",
            })
    return rows


def _metric_triplet(run, indices):
    error = run.error[indices]
    confidence = run.confidence["sigmoid_logit_gap"][indices]
    detection = detection_metrics(error, confidence)
    return np.asarray([
        float(run.correct[indices].mean()),
        detection["auroc_error"],
        detection["eaurc"],
    ], dtype=np.float64)


def bootstrap_comparison(reference, candidate, replicates, rng):
    if not np.array_equal(reference.ground_truth, candidate.ground_truth):
        raise ValueError("bootstrap requires paired ground-truth arrays")
    species, inverse = np.unique(reference.ground_truth, return_inverse=True)
    rows_by_species = [np.flatnonzero(inverse == index) for index in range(len(species))]
    deltas = np.empty((replicates, 3), dtype=np.float64)
    for replicate in range(replicates):
        sampled = rng.integers(0, len(species), size=len(species))
        indices = np.concatenate([rows_by_species[index] for index in sampled])
        deltas[replicate] = _metric_triplet(candidate, indices) - _metric_triplet(reference, indices)
    return deltas


def bootstrap_rows(plan, runs, replicates, random_seed):
    rows = []
    raw = {}
    rng = np.random.default_rng(random_seed)
    metrics = ("accuracy", "auroc_error", "eaurc")
    for comparison in plan["comparisons"]:
        values = bootstrap_comparison(
            runs[comparison["reference"]], runs[comparison["candidate"]], replicates, rng
        )
        raw[comparison["label"]] = values
        for column, metric in enumerate(metrics):
            sample = values[:, column]
            lower, upper = np.quantile(sample, [0.025, 0.975])
            row = {
                "contrast": comparison["label"], "reference": comparison["reference"],
                "candidate": comparison["candidate"], "controlled": comparison["controlled"],
                "seed": SEED, "metric": metric, "replicates": replicates,
                "bootstrap_mean_delta": float(sample.mean()),
                "ci_lower": float(lower), "ci_upper": float(upper),
            }
            if metric == "auroc_error":
                left = (np.sum(sample <= 0) + 1) / (len(sample) + 1)
                right = (np.sum(sample >= 0) + 1) / (len(sample) + 1)
                row["two_sided_p"] = float(min(1.0, 2.0 * min(left, right)))
            rows.append(row)
    controlled_auroc = [row for row in rows if row["controlled"] and row["metric"] == "auroc_error"]
    order = sorted(range(len(controlled_auroc)), key=lambda i: controlled_auroc[i]["two_sided_p"])
    running = 0.0
    m = len(order)
    for rank, index in enumerate(order):
        adjusted = min(1.0, (m - rank) * controlled_auroc[index]["two_sided_p"])
        running = max(running, adjusted)
        controlled_auroc[index]["holm_adjusted_p"] = running
    return rows, raw


def threshold_supplement(classifier_root, official_name, calibration_name, runs, target_tpr):
    rows = []
    for group in GROUPS:
        path = export_dir(classifier_root, group, calibration_name)
        if not path.is_dir():
            continue
        calibration = load_export(path, group, expected_split="detector_calibration")
        official = runs[group]
        cal_hash = calibration.provenance.get("checkpoint_sha256")
        test_hash = official.provenance.get("checkpoint_sha256")
        if cal_hash and test_hash and cal_hash != test_hash:
            raise ValueError(f"{group}: calibration and official exports use different checkpoints")
        threshold, boundary = select_low_confidence_threshold(
            calibration.error, calibration.confidence["sigmoid_logit_gap"], target_tpr
        )
        cal_metrics = threshold_metrics(
            calibration.error, calibration.confidence["sigmoid_logit_gap"], threshold
        )
        test_metrics = threshold_metrics(
            official.error, official.confidence["sigmoid_logit_gap"], threshold
        )
        rows.append({
            "group": group, "seed": SEED, "target_error_recall": target_tpr,
            "confidence_threshold": threshold, "observed_boundary_confidence": boundary,
            "calibration_error_recall": cal_metrics["error_recall"], **test_metrics,
        })
    return rows


def make_accuracy_auroc_plot(rows, comparisons, output_stem):
    by_group = {row["group"]: row for row in rows}
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for row in rows:
        ax.scatter(row["accuracy"], row["auroc_error"], s=60)
        ax.annotate(row["group"], (row["accuracy"], row["auroc_error"]),
                    xytext=(5, 5), textcoords="offset points", fontsize=9)
    for comp in comparisons:
        if not comp["controlled"]:
            continue
        a, b = by_group[comp["reference"]], by_group[comp["candidate"]]
        ax.annotate("", xy=(b["accuracy"], b["auroc_error"]),
                    xytext=(a["accuracy"], a["auroc_error"]),
                    arrowprops={"arrowstyle": "->", "alpha": 0.35, "lw": 1})
    ax.set_xlabel("Top-1 accuracy")
    ax.set_ylabel("AUROC-error using sigmoid logit gap")
    ax.set_title("Seed 42 accuracy and misclassification detectability")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(f"{output_stem}.{suffix}", dpi=220)
    plt.close(fig)


def make_forest_plot(contrast_rows, bootstrap, output_stem):
    lookup = {(row["contrast"], row["metric"]): row for row in bootstrap}
    metrics = [("accuracy", "Δ accuracy"), ("auroc_error", "Δ AUROC"), ("eaurc", "Δ E-AURC")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.4), sharey=True)
    labels = [row["contrast"] for row in contrast_rows]
    y = np.arange(len(labels))
    for ax, (metric, title) in zip(axes, metrics):
        points, low, high = [], [], []
        for row in contrast_rows:
            point = row[f"delta_{metric}"]
            interval = lookup[(row["contrast"], metric)]
            points.append(point)
            low.append(point - interval["ci_lower"])
            high.append(interval["ci_upper"] - point)
        ax.errorbar(points, y, xerr=np.asarray([low, high]), fmt="o", capsize=3)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    fig.suptitle("Paired species-cluster bootstrap, seed 42")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(f"{output_stem}.{suffix}", dpi=220)
    plt.close(fig)


def make_risk_coverage_plot(runs, contrasts, output_stem):
    preferred = [row for row in contrasts if row["consistency_class"] == "consistent_improvement"]
    tradeoff = [row for row in contrasts if "tradeoff" in row["consistency_class"]]
    selected = (preferred[:1] + tradeoff[:1])
    if not selected:
        selected = contrasts[:1]
    elif len(selected) == 1:
        selected += [row for row in contrasts if row is not selected[0]][:1]
    fig, axes = plt.subplots(1, len(selected), figsize=(6.2 * len(selected), 4.7), squeeze=False)
    for ax, contrast in zip(axes[0], selected):
        for role in ("reference", "candidate"):
            group = contrast[role]
            result = detection_metrics(runs[group].error, runs[group].confidence["sigmoid_logit_gap"])
            ax.plot(result["coverage"], result["risk"], label=group)
        ax.set_title(f"{contrast['contrast']}: {contrast['consistency_class']}")
        ax.set_xlabel("Coverage")
        ax.set_ylabel("Selective risk")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(f"{output_stem}.{suffix}", dpi=220)
    plt.close(fig)


def write_report(path, rows, contrasts, bootstrap_replicates, threshold_rows):
    controlled = [row for row in contrasts if row["controlled"]]
    lines = [
        "# Q2 seed 42 analysis report", "",
        "This report is restricted to seed 42. Seeds 43 and 44 must be added before any cross-seed conclusion.", "",
        "## Locked primary analysis", "",
        "The primary confidence is `sigmoid(top1_logit - top2_logit)` and the error risk is one minus this confidence. Misclassification is the positive class. Deltas are candidate minus reference.", "",
        "## Per-run results", "",
        "| Group | Accuracy | AUROC-error | FPR@95TPR | E-AURC |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['group']} | {row['accuracy']:.6f} | {row['auroc_error']:.6f} | "
            f"{row['fpr_at_95_tpr']:.6f} | {row['eaurc']:.6f} |"
        )
    lines += ["", "## Controlled paired contrasts", "",
              "| Contrast | Δ accuracy | Δ AUROC | Δ E-AURC | Classification |",
              "|---|---:|---:|---:|---|"]
    for row in controlled:
        lines.append(
            f"| {row['contrast']} | {row['delta_accuracy']:.6f} | "
            f"{row['delta_auroc_error']:.6f} | {row['delta_eaurc']:.6f} | "
            f"{row['consistency_class']} |"
        )
    lines += [
        "", "## Interpretation boundary", "",
        f"Confidence intervals use {bootstrap_replicates:,} paired species-cluster bootstrap replicates. "
        "Because only one random seed is available, the current output describes within-seed paired effects and must not be presented as evidence of cross-seed directional consistency.",
    ]
    if threshold_rows:
        lines += ["", "The detector-calibration threshold supplement was executed for the available groups."]
    else:
        lines += ["", "No detector-calibration threshold supplement was produced because no complete calibration exports were found."]
    lines += ["", "## Reproducibility", "",
              f"Generated UTC: {utc_now()}", f"Git revision: {git_revision() or 'unavailable'}",
              f"Python: {platform.python_version()}", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def analyze(classifier_root, official_export_name, calibration_export_name, output,
            plan_path, bootstrap_replicates=None, random_seed=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite results directory: {output}")
    output.mkdir(parents=True)
    plan = read_json(plan_path)
    validate_plan(plan)
    shutil.copy2(plan_path, output / "analysis_plan.json")
    audit = audit_runs(
        classifier_root, official_export_name, output / "run_audit.json", hash_checkpoints=True
    )
    if not audit["analysis_ready"]:
        write_json(output / "blocked.json", {
            "status": "blocked", "reason": "run audit failed",
            "run_audit": str((output / "run_audit.json").resolve()),
        })
        raise RuntimeError("Q2 analysis stopped because run_audit.json is not analysis-ready")

    runs = {
        group: load_export(export_dir(classifier_root, group, official_export_name), group)
        for group in GROUPS
    }
    expected_samples = plan["scope"].get("expected_samples")
    expected_species = plan["scope"].get("expected_species")
    assert_paired(runs, expected_samples, expected_species)
    sample_fingerprint = stable_json_digest([
        [str(sample_id), int(label)]
        for sample_id, label in zip(runs["A"].sample_id, runs["A"].ground_truth)
    ])
    write_json(output / "input_fingerprint.json", {
        "sample_and_label_sha256": sample_fingerprint,
        "samples": len(runs["A"].sample_id),
        "species": len(np.unique(runs["A"].ground_truth)),
    })

    predictions_dir = output / "sample_predictions"
    predictions_dir.mkdir()
    curves_dir = output / "risk_curves"
    curves_dir.mkdir()
    rows = []
    for group in GROUPS:
        run = runs[group]
        write_canonical_predictions(predictions_dir, run)
        primary = detection_metrics(run.error, run.confidence["sigmoid_logit_gap"])
        np.savez_compressed(
            curves_dir / f"{group}_seed_{SEED}.npz",
            coverage=primary["coverage"], risk=primary["risk"],
        )
        rows.append(per_run_row(run))
    write_csv(output / "per_run_metrics.csv", rows)
    summary_metrics = (
        "accuracy", "macro_f1", "error_rate", "auroc_error", "error_auprc",
        "normalized_error_auprc", "fpr_at_95_tpr", "aurc", "eaurc",
    )
    summary_rows = []
    for row in rows:
        summary = {"group": row["group"], "seeds": str(SEED), "n_seeds": 1}
        for metric in summary_metrics:
            summary[f"{metric}_mean"] = row.get(metric)
            summary[f"{metric}_std"] = None
        summary_rows.append(summary)
    write_csv(output / "group_summary.csv", summary_rows)
    metrics_by_group = {row["group"]: row for row in rows}
    contrasts = [delta_row(comp, metrics_by_group) for comp in plan["comparisons"]]
    write_csv(output / "paired_contrasts.csv", contrasts)
    write_csv(output / "frequency_stratified_metrics.csv", frequency_metric_rows(runs))
    write_csv(output / "transition_analysis.csv", transition_rows(plan, runs))
    write_csv(output / "factorial_effects_ad.csv", factorial_rows(metrics_by_group))

    bootstrap_cfg = plan["bootstrap"]
    replicates = bootstrap_replicates or int(bootstrap_cfg["replicates"])
    seed = random_seed if random_seed is not None else int(bootstrap_cfg["random_seed"])
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    intervals, _ = bootstrap_rows(plan, runs, replicates, seed)
    write_csv(output / "bootstrap_intervals.csv", intervals)

    target_tpr = float(plan["threshold_supplement"]["target_error_recall"])
    thresholds = threshold_supplement(
        classifier_root, official_export_name, calibration_export_name, runs, target_tpr
    )
    write_csv(output / "threshold_results.csv", thresholds, fieldnames=[
        "group", "seed", "target_error_recall", "confidence_threshold",
        "observed_boundary_confidence", "calibration_error_recall", "tp", "fp", "tn", "fn",
        "error_recall", "error_precision", "correct_prediction_fpr",
        "prediction_rejection_rate", "accepted_residual_error_rate",
    ])

    figures = output / "figures"
    figures.mkdir()
    make_accuracy_auroc_plot(rows, plan["comparisons"], figures / "accuracy_auroc")
    make_forest_plot(contrasts, intervals, figures / "paired_delta_forest")
    make_risk_coverage_plot(runs, contrasts, figures / "risk_coverage")
    write_report(output / "analysis_report.md", rows, contrasts, replicates, thresholds)
    write_json(output / "environment.json", {
        "created_utc": utc_now(), "git_revision": git_revision(),
        "python": sys.version, "platform": platform.platform(),
        "command": sys.argv, "bootstrap_replicates": replicates,
        "bootstrap_random_seed": seed,
    })
    write_json(output / "complete.json", {
        "status": "complete", "groups": list(GROUPS), "seeds": [SEED],
        "primary_score": "sigmoid(top1_logit - top2_logit)",
        "primary_endpoint": "auroc_error",
    })
    return output


def parse_args():
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "analyze"):
        item = sub.add_parser(command)
        item.add_argument("--classifier-root", type=Path, default=DEFAULT_CLASSIFIER_ROOT)
        item.add_argument("--official-export-name", default="official_val_export")
    audit = sub.choices["audit"]
    audit.add_argument("--output", type=Path, default=DEFAULT_RESULTS / "run_audit.json")
    audit.add_argument("--skip-checkpoint-hash", action="store_true")
    analysis = sub.choices["analyze"]
    analysis.add_argument("--calibration-export-name", default="detector_calibration_export")
    analysis.add_argument("--output", type=Path, default=DEFAULT_RESULTS)
    analysis.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    analysis.add_argument("--bootstrap-replicates", type=int)
    analysis.add_argument("--random-seed", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "audit":
        report = audit_runs(
            args.classifier_root, args.official_export_name, args.output,
            hash_checkpoints=not args.skip_checkpoint_hash,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if report["analysis_ready"] else 2
    output = analyze(
        args.classifier_root, args.official_export_name, args.calibration_export_name,
        args.output, args.plan, args.bootstrap_replicates, args.random_seed,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
