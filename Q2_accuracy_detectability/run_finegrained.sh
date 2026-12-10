#!/usr/bin/env bash
set -euo pipefail

CLASSIFIER_ROOT=${CLASSIFIER_ROOT:-Classifier/outputs}
PROTOTYPES=${PROTOTYPES:-Q2_accuracy_detectability/frozen_plantclef_train_prototypes.npz}
OUTPUT=${OUTPUT:-Q2_accuracy_detectability/results_finegrained}

python -m Q2_accuracy_detectability.finegrained \
  --classifier-root "$CLASSIFIER_ROOT" \
  --official-export-name official_val_export \
  --seeds 42 43 44 \
  --prototypes "$PROTOTYPES" \
  --pair-count 50 \
  --bootstrap-replicates 10000 \
  --random-seed 20261201 \
  --output "$OUTPUT"
