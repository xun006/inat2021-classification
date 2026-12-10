# Q2 accuracy and misclassification detectability

This folder contains the standalone Q2 experiment for classifiers A, B, C, D, G, H, and I. It does not train a detector or modify Q1 checkpoints. The original seed-42 pipeline is retained, and `finegrained.py` adds the four locked fine-grained experiments for seeds 42/43/44.

The primary confidence is locked before evaluation as:

```text
confidence = sigmoid(top1_logit - top2_logit)
risk = 1 - confidence
positive class = misclassification
```

The loader accepts both `max_sigmoid` and the historical alias `max_sigmoid_probability`, but these are secondary scores. It deliberately does not use the incompatible definition `sigmoid(top1_logit) - sigmoid(top2_logit)` as the primary score.

## Expected input layout

```text
Classifier/outputs/<GROUP>/seed_42/
├── best.pt
├── class_to_idx.json
├── config.json
├── data_audit.json
└── official_val_export/
    ├── complete.json
    ├── logits.npy
    ├── provenance.json
    └── samples.csv
```

Optional threshold results require a sibling `detector_calibration_export` made with the same checkpoint.

## Run

Audit first:

```bash
python -m Q2_accuracy_detectability.q2_pipeline audit \
  --classifier-root Classifier/outputs \
  --official-export-name official_val_export \
  --output Q2_accuracy_detectability/results/run_audit.json
```

Run the locked analysis after the audit is complete:

```bash
python -m Q2_accuracy_detectability.q2_pipeline analyze \
  --classifier-root Classifier/outputs \
  --official-export-name official_val_export \
  --calibration-export-name detector_calibration_export \
  --output Q2_accuracy_detectability/results
```

For a quick code check, use a small bootstrap count in a temporary output directory. Formal results must retain the 10,000 replicates in `analysis_plan.json`.

```bash
python -m unittest Q2_accuracy_detectability.test_q2_pipeline -v
```

The analysis refuses to overwrite an existing results directory. This prevents a later run from silently changing a locked result set.

## Outputs

On a complete run, all artifacts remain under the selected Q2 output directory: the copied analysis plan, run audit, canonical sample predictions, per-run and frequency-stratified metrics, paired contrasts, A-D factorial effects, error-transition analysis, bootstrap intervals, optional threshold results, risk curves, three figures in PNG/PDF, environment record, and `analysis_report.md`.

Because only seed 42 is available, the report explicitly limits conclusions to within-seed paired effects. Seeds 43 and 44 should be added later without replacing or selectively filtering seed 42.

## Fine-grained Q2 experiments

The fine-grained command executes all four components in one leakage-checked run:

1. taxonomy mapping audit;
2. same-genus / same-family / different-family error decomposition;
3. within-genus species classification and within-genus error detectability;
4. one frozen list of hard species pairs shared by every model and seed.

Taxonomy is parsed from the repository class name format
`taxonId_kingdom_phylum_class_order_family_genus_species`. The core fine-grained
positive class is a wrong species prediction within the correct genus. Its
negative class is a correct prediction from the same eligible multi-species
genus population. Cross-genus errors are excluded from that detector metric.

### Install and test

Install the CUDA-matched PyTorch build first, then:

```bash
python -m pip install -r Q2_accuracy_detectability/requirements.txt
python -m unittest \
  Q2_accuracy_detectability.test_q2_pipeline \
  Q2_accuracy_detectability.test_finegrained -v
```

### Freeze hard pairs without official-val leakage

Preferred protocol: extract one PlantCLEF-MAE feature prototype per species from
`classifier_train`, then choose the 50 highest-cosine same-genus pairs. This is
run once, not once per classifier.

```bash
python -m Q2_accuracy_detectability.prototype_export \
  --config Classifier/config.json \
  --device cuda \
  --output Q2_accuracy_detectability/frozen_plantclef_train_prototypes.npz
```

The formal analysis can instead consume a previously frozen `fixed_hard_pairs.csv`.
If prototype extraction is unavailable, the documented fallback is a fixed
baseline export on `classifier_val`; `finegrained.py` rejects an official-val
export as a pair-selection source.

```bash
python -m Classifier.experiment export --group A --seed 42 \
  --split-dir MisD/data/classifier_val \
  --name classifier_val_export --expected-samples 42710
```

### Formal fine-grained run

The command requires `official_val_export/logits.npy`, already produced by the
unified classifier exporter. Result directories are never overwritten.

```bash
bash Q2_accuracy_detectability/run_finegrained.sh
```

Equivalent explicit command:

```bash
python -m Q2_accuracy_detectability.finegrained \
  --classifier-root Classifier/outputs \
  --official-export-name official_val_export \
  --seeds 42 43 44 \
  --prototypes Q2_accuracy_detectability/frozen_plantclef_train_prototypes.npz \
  --pair-count 50 \
  --bootstrap-replicates 10000 \
  --random-seed 20261201 \
  --output Q2_accuracy_detectability/results_finegrained
```

For a code-only smoke run, use `--seeds 42 --pair-count 2
--bootstrap-replicates 10` and a disposable output directory. Do not use smoke
settings in the paper.

### Fine-grained outputs

- `taxonomy_mapping_audit.csv`
- `taxonomic_error_samples.csv` and `taxonomic_error_summary.csv`
- `within_genus_metrics.csv` and `within_genus_by_genus.csv`
- `finegrained_error_metrics.csv`
- `fixed_hard_pairs.csv` and `hard_pair_metrics.csv`
- `finegrained_contrasts.csv` and `finegrained_bootstrap.csv`
- three figures in PNG/PDF, `finegrained_report.md`, provenance, and `complete.json`

## Complete four-experiment supplementary workflow

The complete supplementary package now contains:

1. four-way transition/confidence mechanism analysis;
2. review workload at 80%, 90%, and 95% error recall;
3. scalar temperature scaling and pre/post calibration evaluation;
4. taxonomy-distance, within-genus, and frozen hard-pair analysis.

### Required execution order

1. Complete all A/B/C/D/G/H/I checkpoints for seeds 42/43/44.
2. Export `official_val` and `detector_calibration` logits.
3. Freeze PlantCLEF-MAE `classifier_train` prototypes before official-val analysis.
4. Fit temperatures and freeze 80/90/95% error-recall thresholds on
   `detector_calibration` before producing official-val results.
5. Run experiment 1 (four-way transition analysis) on `official_val`.
6. Run experiment 2 by applying the frozen review thresholds to `official_val`.
7. Run experiment 3 by evaluating calibration before/after temperature scaling
   on `official_val`.
8. Run experiment 4 with the already frozen hard-pair source.

Prepare all required exports:

```bash
bash Q2_accuracy_detectability/prepare_supplementary_exports.sh
```

Run the complete ordered workflow:

```bash
OUTPUT=Q2_accuracy_detectability/results_supplementary_$(date +%Y%m%d_%H%M%S) \
bash Q2_accuracy_detectability/run_all_supplementary.sh
```

For CPU-only temperature fitting, add `TEMPERATURE_DEVICE=cpu`. CUDA is strongly
recommended for the 4,271-class probability calculations.

### Experiments 1-3 outputs

- Experiment 1: `transition_samples.csv`, `transition_summary.csv`,
  `transition_bootstrap.csv`, and `figures/transition_confidence.*`.
- Experiment 2: `temperature_parameters.csv`, `review_thresholds.csv`,
  `review_workload.csv`, `review_workload_contrasts.csv`, and
  `figures/review_workload.*`.
- Experiment 3: `calibration_metrics.csv`, `calibration_bins.csv`,
  `calibration_contrasts.csv`, and `figures/reliability_diagrams.*`.

The root `complete.json` is written only after both the experiments 1-3 component
and the fine-grained experiment 4 component report successful completion.

