"""Fine-grained taxonomy experiments for Q2.

The command implements four locked components: taxonomy audit, taxonomic-error
decomposition, within-genus error detectability, and frozen hard-pair analysis.
Hard pairs must come from classifier_train prototypes, a pre-frozen CSV, or a
classifier_val baseline export. official_val is never accepted as a selector.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "q2_fg_mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score

if __package__:
    from .metrics import detection_metrics
    from .q2_pipeline import GROUPS, load_export, stable_json_digest, write_csv, write_json
    from .taxonomy import (
        Taxon, build_taxonomy, genus_sizes, taxonomy_audit_rows, taxonomy_relation,
    )
else:
    from metrics import detection_metrics
    from q2_pipeline import GROUPS, load_export, stable_json_digest, write_csv, write_json
    from taxonomy import Taxon, build_taxonomy, genus_sizes, taxonomy_audit_rows, taxonomy_relation


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_CLASSIFIER_ROOT = REPO_ROOT / "Classifier" / "outputs"
STRATEGIES = {
    "A": "PlantCLEF-MAE_CE_Head", "B": "PlantCLEF-MAE_BCE_Head",
    "C": "PlantCLEF-MAE_CE_LoRA", "D": "PlantCLEF-MAE_BCE_LoRA",
    "G": "PlantCLEF-MAE_BCE_Full", "H": "Random_BCE_Full",
    "I": "ImageNet-MAE_BCE_Full",
}
RELATIONS = ("same_genus", "same_family_different_genus", "different_family", "unparsed")


def file_sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_mapping(path: Path) -> dict[str, int]:
    mapping = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict):
        raise ValueError(f"invalid class mapping: {path}")
    return {str(name): int(index) for name, index in mapping.items()}


def _run_dir(root: Path, group: str, seed: int) -> Path:
    return root / group / f"seed_{seed}"


class AlignedLogits:
    """Read-only view aligning an export memmap to the canonical sample order."""

    def __init__(self, path: Path, order: np.ndarray, expected_rows: int, expected_columns: int):
        self.array = np.load(path, mmap_mode="r")
        if self.array.ndim != 2 or self.array.shape != (expected_rows, expected_columns):
            raise ValueError(f"unexpected logits shape {self.array.shape} in {path}")
        self.order = np.asarray(order, dtype=np.int64)

    def __getitem__(self, key):
        rows, columns = key
        return self.array[self.order[rows], columns]

    def close(self):
        mmap = getattr(getattr(self, "array", None), "_mmap", None)
        if mmap is not None:
            mmap.close()

    def __del__(self):
        self.close()


def _load_logits(export: Path, run) -> AlignedLogits:
    path = export / "logits.npy"
    if not path.is_file():
        raise FileNotFoundError(f"hard-pair analysis requires {path}")
    with (export / "samples.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if "row" not in (rows[0] if rows else {}):
        raise ValueError(f"{export / 'samples.csv'} requires the row column to align logits.npy")
    row_by_id = {row["sample_id"]: int(row["row"]) for row in rows}
    if len(row_by_id) != len(rows):
        raise ValueError(f"{export}: duplicate sample IDs")
    try:
        order = np.asarray([row_by_id[value] for value in run.sample_id], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"logit/sample alignment failed for {export}") from exc
    return AlignedLogits(path, order, len(rows), run.num_classes)


def load_runs(classifier_root: Path, seeds: list[int], official_name: str):
    runs, logits, metadata = {}, {}, {}
    common_mapping = None
    common_sample_fingerprint = {}
    for seed in seeds:
        for group in GROUPS:
            run_path = _run_dir(classifier_root, group, seed)
            export = run_path / official_name
            mapping = _read_mapping(run_path / "class_to_idx.json")
            if common_mapping is None:
                common_mapping = mapping
            elif mapping != common_mapping:
                raise ValueError(f"class mapping differs for {group} seed {seed}")
            run = load_export(export, group, expected_split="official_val", seed=seed)
            fingerprint = stable_json_digest([
                [str(sample), int(label)] for sample, label in zip(run.sample_id, run.ground_truth)
            ])
            if seed not in common_sample_fingerprint:
                common_sample_fingerprint[seed] = fingerprint
            elif common_sample_fingerprint[seed] != fingerprint:
                raise ValueError(f"official_val sample/label mismatch at seed {seed}")
            runs[(group, seed)] = run
            logits[(group, seed)] = _load_logits(export, run)
            metadata[(group, seed)] = {
                "model": group, "strategy": STRATEGIES[group], "seed": seed,
                "checkpoint_hash": run.provenance.get("checkpoint_sha256", ""),
                "data_fingerprint": fingerprint, "sample_count": len(run.sample_id),
            }
    return runs, logits, metadata, common_mapping


def _taxon_arrays(taxonomy: dict[int, Taxon], truth: np.ndarray, prediction: np.ndarray):
    true_taxa = [taxonomy[int(value)] for value in truth]
    pred_taxa = [taxonomy[int(value)] for value in prediction]
    relation = np.asarray([
        taxonomy_relation(a, b) for a, b in zip(true_taxa, pred_taxa)
    ], dtype=object)
    return true_taxa, pred_taxa, relation


def _safe_detection(error: np.ndarray, confidence: np.ndarray) -> dict:
    if len(error) == 0 or len(np.unique(error.astype(int))) < 2:
        return {key: None for key in (
            "auroc_error", "fpr_at_95_tpr", "error_auprc",
            "normalized_error_auprc", "aurc", "eaurc", "error_rate",
        )}
    result = detection_metrics(error, confidence)
    return {key: result[key] for key in (
        "auroc_error", "fpr_at_95_tpr", "error_auprc",
        "normalized_error_auprc", "aurc", "eaurc", "error_rate",
    )}


def _base(metadata: dict, **extra) -> dict:
    return {**metadata, **extra}


def analyze_run(run, taxonomy: dict[int, Taxon], metadata: dict,
                sample_rows: list[dict] | None = None):
    sizes = genus_sizes(taxonomy)
    true_taxa, pred_taxa, relation = _taxon_arrays(
        taxonomy, run.ground_truth, run.prediction
    )
    risk = 1.0 - run.confidence["sigmoid_logit_gap"]
    errors = run.error
    error_total = int(errors.sum())
    if sample_rows is not None:
        for index in range(len(run.sample_id)):
            true, pred = true_taxa[index], pred_taxa[index]
            sample_rows.append(_base(
                metadata, sample_id=str(run.sample_id[index]),
                ground_truth=int(run.ground_truth[index]), prediction=int(run.prediction[index]),
                true_class_name=true.class_name, predicted_class_name=pred.class_name,
                true_genus=true.genus, predicted_genus=pred.genus,
                true_family=true.family, predicted_family=pred.family,
                taxonomy_relation=str(relation[index]), correct=int(run.correct[index]),
                confidence=float(run.confidence["sigmoid_logit_gap"][index]),
                risk=float(risk[index]),
            ))
    summary = []
    for name in RELATIONS:
        count = int(np.sum(relation == name))
        summary.append(_base(
            metadata, taxonomy_relation=name, count=count,
            fraction_of_errors=(count / error_total if error_total else None),
            rate_per_sample=count / len(run.sample_id), total_errors=error_total,
        ))
    eligible_classes = np.asarray([
        index for index, taxon in taxonomy.items()
        if taxon.parse_status == "ok" and sizes.get(taxon.genus, 0) >= 2
    ], dtype=np.int64)
    eligible = np.isin(run.ground_truth, eligible_classes)
    eligible_truth = run.ground_truth[eligible]
    eligible_prediction = run.prediction[eligible]
    correct = run.correct & eligible
    fine_error = (relation == "same_genus") & eligible
    detection_mask = correct | fine_error
    labels = np.unique(eligible_truth)
    within = _base(
        metadata, eligible_samples=int(eligible.sum()),
        eligible_species=int(len(labels)),
        species_accuracy=float(np.mean(run.correct[eligible])) if eligible.any() else None,
        macro_f1=float(f1_score(
            eligible_truth, eligible_prediction, labels=labels,
            average="macro", zero_division=0,
        )) if eligible.any() else None,
        genus_accuracy=float(np.mean([
            true_taxa[index].genus == pred_taxa[index].genus
            for index in np.flatnonzero(eligible)
        ])) if eligible.any() else None,
        finegrained_errors=int(fine_error.sum()),
        finegrained_error_rate=float(fine_error.sum() / eligible.sum()) if eligible.any() else None,
        finegrained_fraction_of_eligible_errors=(
            float(fine_error.sum() / np.sum(errors & eligible)) if np.sum(errors & eligible) else None
        ),
        detection_samples=int(detection_mask.sum()),
    )
    detection = _safe_detection(
        fine_error[detection_mask], run.confidence["sigmoid_logit_gap"][detection_mask]
    )
    within.update({f"finegrained_{key}": value for key, value in detection.items()})
    by_genus = []
    for genus in sorted({taxonomy[int(value)].genus for value in eligible_truth}):
        mask = eligible & np.asarray([taxon.genus == genus for taxon in true_taxa])
        genus_errors = fine_error & mask
        genus_detection = mask & (run.correct | genus_errors)
        row = _base(
            metadata, genus=genus, samples=int(mask.sum()),
            species_count=sizes[genus], species_accuracy=float(run.correct[mask].mean()),
            finegrained_errors=int(genus_errors.sum()),
            finegrained_error_rate=float(genus_errors.sum() / mask.sum()),
        )
        metrics = _safe_detection(
            genus_errors[genus_detection],
            run.confidence["sigmoid_logit_gap"][genus_detection],
        )
        row.update({f"finegrained_{key}": value for key, value in metrics.items()})
        by_genus.append(row)
    return summary, within, by_genus, relation


def _unique_pairs(candidates: list[tuple[float, int, int]], count: int,
                  unique_species: bool) -> list[tuple[float, int, int]]:
    selected, used = [], set()
    for score, a, b in sorted(candidates, key=lambda row: (-row[0], row[1], row[2])):
        if unique_species and (a in used or b in used):
            continue
        selected.append((float(score), int(a), int(b)))
        used.update((a, b))
        if len(selected) == count:
            break
    if len(selected) < count:
        raise ValueError(f"only {len(selected)} valid hard pairs; requested {count}")
    return selected


def select_pairs_from_prototypes(path: Path, taxonomy: dict[int, Taxon], count: int,
                                 unique_species: bool):
    metadata_path = path.with_suffix(".json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"prototype provenance is required: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("source_split") != "classifier_train" or metadata.get("fine_tuned_checkpoint_used"):
        raise ValueError("hard-pair prototypes must come from classifier_train and a frozen pretraining model")
    expected_mapping = {taxon.class_name: index for index, taxon in taxonomy.items()}
    if metadata.get("class_to_idx") != expected_mapping:
        raise ValueError("prototype class mapping differs from classifier class mapping")
    values = np.load(path)
    indices = np.asarray(values["class_indices"], dtype=np.int64)
    prototypes = np.asarray(values["prototypes"], dtype=np.float64)
    if prototypes.ndim != 2 or len(indices) != len(prototypes):
        raise ValueError("prototype NPZ requires aligned class_indices and 2-D prototypes")
    if set(indices.tolist()) != set(taxonomy):
        raise ValueError("prototype NPZ does not cover the complete class mapping")
    norms = np.linalg.norm(prototypes, axis=1)
    if np.any(norms == 0) or not np.isfinite(prototypes).all():
        raise ValueError("invalid prototypes")
    prototypes = prototypes / norms[:, None]
    position = {int(value): i for i, value in enumerate(indices)}
    by_genus: dict[str, list[int]] = defaultdict(list)
    for index, taxon in taxonomy.items():
        if taxon.parse_status == "ok" and index in position:
            by_genus[taxon.genus].append(index)
    candidates = []
    for members in by_genus.values():
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                score = float(prototypes[position[a]] @ prototypes[position[b]])
                candidates.append((score, min(a, b), max(a, b)))
    return _unique_pairs(candidates, count, unique_species), "classifier_train_prototype_cosine", file_sha256(path)


def select_pairs_from_baseline(export: Path, taxonomy: dict[int, Taxon], count: int,
                               unique_species: bool):
    provenance = json.loads((export / "provenance.json").read_text(encoding="utf-8"))
    if Path(provenance.get("split_dir", "")).name != "classifier_val":
        raise ValueError("baseline hard-pair selection is restricted to classifier_val")
    expected_mapping = {taxon.class_name: index for index, taxon in taxonomy.items()}
    if provenance.get("class_to_idx") != expected_mapping:
        raise ValueError("baseline export class mapping differs from official classifier mapping")
    baseline = load_export(export, provenance.get("group", "baseline"), "classifier_val")
    counts = Counter()
    for truth, pred in zip(baseline.ground_truth, baseline.prediction):
        truth, pred = int(truth), int(pred)
        if truth != pred and taxonomy_relation(taxonomy[truth], taxonomy[pred]) == "same_genus":
            counts[(min(truth, pred), max(truth, pred))] += 1
    candidates = [(float(value), a, b) for (a, b), value in counts.items()]
    return _unique_pairs(candidates, count, unique_species), "classifier_val_mutual_confusion", file_sha256(export / "samples.csv")


def load_frozen_pairs(path: Path, taxonomy: dict[int, Taxon], count: int):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    pairs = []
    for row in rows[:count]:
        a, b = int(row["class_a_index"]), int(row["class_b_index"])
        if a == b or taxonomy[a].genus != taxonomy[b].genus:
            raise ValueError(f"invalid frozen hard pair {a}, {b}")
        pairs.append((float(row.get("selection_score", 0.0)), min(a, b), max(a, b)))
    if len(pairs) != count or len({(a, b) for _, a, b in pairs}) != count:
        raise ValueError(f"frozen pair file must contain {count} unique pairs")
    return pairs, "frozen_csv", file_sha256(path)


def hard_pair_rows(pairs, taxonomy, method, source_hash):
    rows = []
    for rank, (score, a, b) in enumerate(pairs, 1):
        ta, tb = taxonomy[a], taxonomy[b]
        rows.append({
            "rank": rank, "class_a_index": a, "class_b_index": b,
            "class_a_name": ta.class_name, "class_b_name": tb.class_name,
            "genus": ta.genus, "family": ta.family, "selection_method": method,
            "selection_score": score, "selection_source_sha256": source_hash,
        })
    return rows


def hard_pair_metrics(run, logits: AlignedLogits, pairs, metadata: dict):
    rows, union = [], np.zeros(len(run.sample_id), dtype=bool)
    reciprocal = np.zeros(len(run.sample_id), dtype=bool)
    pair_lookup = {}
    for _, a, b in pairs:
        pair_lookup[a] = b
        pair_lookup[b] = a
        mask = np.isin(run.ground_truth, (a, b))
        union |= mask
        predicted_other = np.asarray([
            int(pred) == (b if int(truth) == a else a)
            for truth, pred in zip(run.ground_truth[mask], run.prediction[mask])
        ], dtype=bool)
        indices = np.flatnonzero(mask)
        reciprocal[indices] = predicted_other
        closed = np.where(logits[mask, a] >= logits[mask, b], a, b)
        det = _safe_detection(run.error[mask], run.confidence["sigmoid_logit_gap"][mask])
        row = _base(
            metadata, scope="pair", class_a_index=a, class_b_index=b,
            samples=int(mask.sum()), top1_accuracy=float(run.correct[mask].mean()),
            closed_pair_accuracy=float(np.mean(closed == run.ground_truth[mask])),
            pairwise_confusion_rate=float(predicted_other.mean()),
            reciprocal_confusions=int(predicted_other.sum()),
        )
        row.update(det)
        rows.append(row)
    pair_indices = np.flatnonzero(union)
    closed_predictions = []
    for index in pair_indices:
        truth = int(run.ground_truth[index])
        other = pair_lookup[truth]
        closed_predictions.append(truth if logits[index, truth] >= logits[index, other] else other)
    det = _safe_detection(run.error[union], run.confidence["sigmoid_logit_gap"][union])
    aggregate = _base(
        metadata, scope="all_pairs", class_a_index="", class_b_index="",
        samples=int(union.sum()), top1_accuracy=float(run.correct[union].mean()),
        closed_pair_accuracy=float(np.mean(np.asarray(closed_predictions) == run.ground_truth[union])),
        pairwise_confusion_rate=float(reciprocal[union].mean()),
        reciprocal_confusions=int(reciprocal[union].sum()),
    )
    aggregate.update(det)
    rows.append(aggregate)
    return rows, aggregate


def _prepare_core(run, logits, taxonomy, pairs):
    truth, pred = run.ground_truth, run.prediction
    confidence = run.confidence["sigmoid_logit_gap"]
    correct = truth == pred
    sizes = genus_sizes(taxonomy)
    true_taxa, pred_taxa, relation = _taxon_arrays(taxonomy, truth, pred)
    eligible = np.asarray([
        taxon.parse_status == "ok" and sizes.get(taxon.genus, 0) >= 2 for taxon in true_taxa
    ], dtype=bool)
    fine_error = (relation == "same_genus") & eligible
    pair_members = {value for _, a, b in pairs for value in (a, b)}
    other = {a: b for _, a, b in pairs for a, b in ((a, b), (b, a))}
    pair_mask = np.isin(truth, list(pair_members))
    closed_correct = np.zeros(len(truth), dtype=bool)
    reciprocal = np.zeros(len(truth), dtype=bool)
    for index in np.flatnonzero(pair_mask):
        true = int(truth[index])
        paired = other[true]
        closed_correct[index] = logits[index, true] >= logits[index, paired]
        reciprocal[index] = int(pred[index]) == paired
    return {
        "truth": truth, "confidence": confidence, "correct": correct,
        "eligible": eligible, "fine_error": fine_error, "relation": relation,
        "pair_mask": pair_mask, "closed_correct": closed_correct,
        "reciprocal": reciprocal,
    }


def _core_metrics(prepared, indices=None):
    if indices is None:
        indices = np.arange(len(prepared["truth"]))
    confidence = prepared["confidence"][indices]
    correct = prepared["correct"][indices]
    eligible = prepared["eligible"][indices]
    fine_error = prepared["fine_error"][indices]
    relation = prepared["relation"][indices]
    pair_mask = prepared["pair_mask"][indices]
    closed_correct = prepared["closed_correct"][indices]
    reciprocal = prepared["reciprocal"][indices]
    detection_mask = (correct & eligible) | fine_error
    fg = _safe_detection(fine_error[detection_mask], confidence[detection_mask])
    pair_det = _safe_detection(~correct[pair_mask], confidence[pair_mask])
    return {
        "same_genus_error_rate": float(np.mean(relation == "same_genus")),
        "within_genus_accuracy": float(correct[eligible].mean()) if eligible.any() else None,
        "finegrained_auroc_error": fg["auroc_error"],
        "finegrained_eaurc": fg["eaurc"],
        "hard_pair_top1_accuracy": float(correct[pair_mask].mean()) if pair_mask.any() else None,
        "hard_pair_closed_pair_accuracy": float(closed_correct[pair_mask].mean()) if pair_mask.any() else None,
        "hard_pair_confusion_rate": float(reciprocal[pair_mask].mean()) if pair_mask.any() else None,
        "hard_pair_auroc_error": pair_det["auroc_error"],
        "hard_pair_eaurc": pair_det["eaurc"],
    }


def contrast_and_bootstrap(plan: dict, runs, logits, taxonomy, pairs,
                           replicates: int, random_seed: int):
    contrast_rows, bootstrap_rows = [], []
    rng = np.random.default_rng(random_seed)
    prepared = {
        key: _prepare_core(run, logits[key], taxonomy, pairs)
        for key, run in runs.items()
    }
    for seed in sorted({key[1] for key in runs}):
        for comparison in plan["comparisons"]:
            reference = runs[(comparison["reference"], seed)]
            candidate = runs[(comparison["candidate"], seed)]
            reference_meta = {
                "reference_strategy": STRATEGIES[comparison["reference"]],
                "candidate_strategy": STRATEGIES[comparison["candidate"]],
                "reference_checkpoint_hash": reference.provenance.get("checkpoint_sha256", ""),
                "candidate_checkpoint_hash": candidate.provenance.get("checkpoint_sha256", ""),
                "data_fingerprint": stable_json_digest([
                    [str(sample), int(label)]
                    for sample, label in zip(reference.sample_id, reference.ground_truth)
                ]),
                "sample_count": len(reference.sample_id),
            }
            ref_point = _core_metrics(prepared[(comparison["reference"], seed)])
            cand_point = _core_metrics(prepared[(comparison["candidate"], seed)])
            species = np.unique(reference.ground_truth)
            rows_by_species = {
                int(value): np.flatnonzero(reference.ground_truth == value) for value in species
            }
            samples = {metric: [] for metric in ref_point}
            for replicate in range(replicates):
                selected = rng.choice(species, size=len(species), replace=True)
                indices = np.concatenate([rows_by_species[int(value)] for value in selected])
                ref = _core_metrics(prepared[(comparison["reference"], seed)], indices)
                cand = _core_metrics(prepared[(comparison["candidate"], seed)], indices)
                raw = {
                    "contrast": comparison["label"], "reference": comparison["reference"],
                    "candidate": comparison["candidate"], "controlled": comparison["controlled"],
                    "seed": seed, "replicate": replicate, **reference_meta,
                }
                for metric in ref_point:
                    delta = None if ref[metric] is None or cand[metric] is None else cand[metric] - ref[metric]
                    raw[f"delta_{metric}"] = delta
                    if delta is not None and np.isfinite(delta):
                        samples[metric].append(float(delta))
                bootstrap_rows.append(raw)
            for metric, ref_value in ref_point.items():
                cand_value = cand_point[metric]
                values = np.asarray(samples[metric], dtype=np.float64)
                lower, upper = (np.quantile(values, [0.025, 0.975]) if len(values) else (None, None))
                contrast_rows.append({
                    "contrast": comparison["label"], "reference": comparison["reference"],
                    "candidate": comparison["candidate"], "controlled": comparison["controlled"],
                    "factor": comparison["factor"], "seed": seed, "metric": metric,
                    **reference_meta,
                    "reference_value": ref_value, "candidate_value": cand_value,
                    "delta": (cand_value - ref_value if ref_value is not None and cand_value is not None else None),
                    "ci_lower": float(lower) if lower is not None else None,
                    "ci_upper": float(upper) if upper is not None else None,
                    "valid_bootstrap_replicates": int(len(values)),
                })
    return contrast_rows, bootstrap_rows


def make_error_composition_plot(rows, output: Path):
    groups = list(GROUPS)
    values = {relation: [] for relation in RELATIONS[:3]}
    for group in groups:
        selected = [row for row in rows if row["model"] == group]
        seeds = sorted({row["seed"] for row in selected})
        for relation in values:
            per_seed = [next(row["fraction_of_errors"] for row in selected
                             if row["seed"] == seed and row["taxonomy_relation"] == relation)
                        for seed in seeds]
            values[relation].append(float(np.mean(per_seed)))
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    bottom = np.zeros(len(groups))
    labels = {
        "same_genus": "Same genus", "same_family_different_genus": "Same family",
        "different_family": "Different family",
    }
    for relation in RELATIONS[:3]:
        current = np.asarray(values[relation])
        ax.bar(groups, current, bottom=bottom, label=labels[relation])
        bottom += current
    ax.set_ylabel("Fraction of all errors")
    ax.set_xlabel("Classifier strategy")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output.with_suffix(f".{suffix}"), dpi=220)
    plt.close(fig)


def make_risk_distribution_plot(runs, taxonomy, output: Path, random_seed: int):
    rng = np.random.default_rng(random_seed)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    data, positions, colors = [], [], []
    for gi, group in enumerate(GROUPS):
        correct_values, error_values = [], []
        for (key_group, _), run in runs.items():
            if key_group != group:
                continue
            _, _, relation = _taxon_arrays(taxonomy, run.ground_truth, run.prediction)
            risk = 1.0 - run.confidence["sigmoid_logit_gap"]
            correct_values.extend(risk[run.correct].tolist())
            error_values.extend(risk[relation == "same_genus"].tolist())
        for offset, values, color in ((-0.16, correct_values, "#4C78A8"), (0.16, error_values, "#E45756")):
            values = np.asarray(values, dtype=np.float64)
            if len(values) > 5000:
                values = rng.choice(values, size=5000, replace=False)
            data.append(values)
            positions.append(gi + offset)
            colors.append(color)
    parts = ax.violinplot(data, positions=positions, widths=0.28, showmedians=True, showextrema=False)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_alpha(0.65)
    ax.set_xticks(range(len(GROUPS)), GROUPS)
    ax.set_ylabel("Sigmoid logit-gap risk")
    ax.set_xlabel("Classifier strategy")
    ax.plot([], [], color="#4C78A8", lw=8, alpha=0.65, label="Correct")
    ax.plot([], [], color="#E45756", lw=8, alpha=0.65, label="Within-genus error")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output.with_suffix(f".{suffix}"), dpi=220)
    plt.close(fig)


def make_hard_pair_forest(rows, output: Path):
    selected = [row for row in rows if row["controlled"] and row["metric"] in (
        "hard_pair_closed_pair_accuracy", "hard_pair_confusion_rate"
    )]
    labels = sorted({f"{row['contrast']} s{row['seed']}" for row in selected})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, max(4.5, len(labels) * 0.3)), sharey=True)
    for ax, metric, title in zip(
        axes, ("hard_pair_closed_pair_accuracy", "hard_pair_confusion_rate"),
        ("Δ closed-pair accuracy", "Δ reciprocal confusion rate"),
    ):
        lookup = {f"{row['contrast']} s{row['seed']}": row for row in selected if row["metric"] == metric}
        y, points, low, high, shown = [], [], [], [], []
        for position, label in enumerate(labels):
            row = lookup.get(label)
            if row is None or row["delta"] is None or row["ci_lower"] is None:
                continue
            y.append(position); shown.append(label); points.append(row["delta"])
            low.append(row["delta"] - row["ci_lower"]); high.append(row["ci_upper"] - row["delta"])
        ax.errorbar(points, y, xerr=np.asarray([low, high]), fmt="o", capsize=2)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
        if ax is axes[0]:
            ax.set_yticks(y, shown)
    axes[0].invert_yaxis()
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output.with_suffix(f".{suffix}"), dpi=220)
    plt.close(fig)


def write_report(path: Path, seeds, method, pair_count, bootstrap_replicates):
    path.write_text(
        "\n".join([
            "# Q2 fine-grained analysis", "",
            f"Seeds: {', '.join(map(str, seeds))}.",
            f"Frozen hard pairs: {pair_count}, selected by `{method}` without official_val.",
            "The core positive class is a wrong species prediction within the correct genus; "
            "correct predictions from eligible multi-species genera are the negative class.",
            f"Confidence intervals use {bootstrap_replicates:,} paired species-cluster bootstrap replicates.",
            "Deltas are candidate minus reference. A single-seed result is provisional.", "",
        ]), encoding="utf-8"
    )


def analyze_finegrained(classifier_root: Path, official_name: str, output: Path,
                        plan_path: Path, seeds: list[int], prototypes: Path | None,
                        hard_pairs_path: Path | None, baseline_export: Path | None,
                        pair_count: int, unique_pair_species: bool,
                        bootstrap_replicates: int, random_seed: int) -> Path:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite result directory: {output}")
    if sum(value is not None for value in (prototypes, hard_pairs_path, baseline_export)) != 1:
        raise ValueError("choose exactly one of --prototypes, --hard-pairs, or --baseline-export")
    output.mkdir(parents=True)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    runs, logits, metadata, mapping = load_runs(classifier_root, seeds, official_name)
    taxonomy = build_taxonomy(mapping)
    audit = taxonomy_audit_rows(taxonomy)
    unparsed = [row for row in audit if row["parse_status"] != "ok"]
    duplicates = [row for row in audit if row["duplicate_taxon_id"]]
    write_csv(output / "taxonomy_mapping_audit.csv", audit)
    if unparsed or duplicates:
        write_json(output / "blocked.json", {
            "status": "blocked", "unparsed_classes": len(unparsed),
            "duplicate_taxon_ids": len(duplicates),
        })
        raise RuntimeError("taxonomy audit failed; see taxonomy_mapping_audit.csv")
    if prototypes is not None:
        pairs, method, source_hash = select_pairs_from_prototypes(
            prototypes, taxonomy, pair_count, unique_pair_species
        )
    elif hard_pairs_path is not None:
        pairs, method, source_hash = load_frozen_pairs(hard_pairs_path, taxonomy, pair_count)
    else:
        pairs, method, source_hash = select_pairs_from_baseline(
            baseline_export, taxonomy, pair_count, unique_pair_species
        )
    pair_rows = hard_pair_rows(pairs, taxonomy, method, source_hash)
    write_csv(output / "fixed_hard_pairs.csv", pair_rows)

    taxonomy_summary, within_rows, genus_rows = [], [], []
    hard_rows = []
    relations = {}
    sample_handle = (output / "taxonomic_error_samples.csv").open(
        "w", newline="", encoding="utf-8"
    )
    sample_writer = None
    try:
        for key in sorted(runs, key=lambda value: (value[1], GROUPS.index(value[0]))):
            run_sample_rows = []
            summary, within, by_genus, relation = analyze_run(
                runs[key], taxonomy, metadata[key], run_sample_rows
            )
            if sample_writer is None and run_sample_rows:
                sample_writer = csv.DictWriter(sample_handle, fieldnames=list(run_sample_rows[0]))
                sample_writer.writeheader()
            if sample_writer is not None:
                sample_writer.writerows(run_sample_rows)
            taxonomy_summary.extend(summary); within_rows.append(within); genus_rows.extend(by_genus)
            relations[key] = relation
            rows, _ = hard_pair_metrics(runs[key], logits[key], pairs, metadata[key])
            hard_rows.extend(rows)
    finally:
        sample_handle.close()
    write_csv(output / "taxonomic_error_summary.csv", taxonomy_summary)
    write_csv(output / "within_genus_metrics.csv", within_rows)
    write_csv(output / "within_genus_by_genus.csv", genus_rows)
    write_csv(output / "finegrained_error_metrics.csv", [{
        key: value for key, value in row.items()
        if key in metadata[(row["model"], row["seed"])] or key.startswith("finegrained_")
        or key in ("eligible_samples", "eligible_species", "detection_samples")
    } for row in within_rows])
    write_csv(output / "hard_pair_metrics.csv", hard_rows)

    contrasts, bootstraps = contrast_and_bootstrap(
        plan, runs, logits, taxonomy, pairs,
        bootstrap_replicates, random_seed,
    )
    write_csv(output / "finegrained_contrasts.csv", contrasts)
    write_csv(output / "finegrained_bootstrap.csv", bootstraps)
    figures = output / "figures"
    figures.mkdir()
    make_error_composition_plot(taxonomy_summary, figures / "taxonomic_error_composition")
    make_risk_distribution_plot(runs, taxonomy, figures / "finegrained_risk_distribution", random_seed)
    make_hard_pair_forest(contrasts, figures / "hard_pair_paired_forest")
    shutil.copy2(plan_path, output / "analysis_plan.json")
    write_report(output / "finegrained_report.md", seeds, method, pair_count, bootstrap_replicates)
    write_json(output / "environment.json", {
        "python": sys.version, "platform": platform.platform(), "command": sys.argv,
        "seeds": seeds, "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_random_seed": random_seed, "hard_pair_method": method,
        "hard_pair_source_sha256": source_hash,
        "class_mapping_sha256": stable_json_digest(mapping),
    })
    write_json(output / "complete.json", {
        "status": "complete", "experiments": [
            "taxonomy_mapping_audit", "taxonomic_error_decomposition",
            "within_genus_detectability", "fixed_hard_pairs",
        ],
        "groups": list(GROUPS), "seeds": seeds, "hard_pairs": pair_count,
        "hard_pair_selection": method, "official_val_used_for_pair_selection": False,
    })
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--classifier-root", type=Path, default=DEFAULT_CLASSIFIER_ROOT)
    parser.add_argument("--official-export-name", default="official_val_export")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=HERE / "analysis_plan.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prototypes", type=Path)
    source.add_argument("--hard-pairs", type=Path)
    source.add_argument("--baseline-export", type=Path)
    parser.add_argument("--pair-count", type=int, default=50)
    parser.add_argument("--allow-reused-pair-species", action="store_true")
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--random-seed", type=int, default=20261201)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.pair_count <= 0 or args.bootstrap_replicates <= 0:
        raise ValueError("pair count and bootstrap replicates must be positive")
    print(analyze_finegrained(
        args.classifier_root, args.official_export_name, args.output, args.plan,
        sorted(set(args.seeds)), args.prototypes, args.hard_pairs, args.baseline_export,
        args.pair_count, not args.allow_reused_pair_species,
        args.bootstrap_replicates, args.random_seed,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
