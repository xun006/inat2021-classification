# Q2 accuracy and misclassification detectability

This folder contains the standalone Q2 experiment for the currently available seed 42 classifiers A, B, C, D, G, H, and I. It does not train a detector or modify Q1 checkpoints.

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

