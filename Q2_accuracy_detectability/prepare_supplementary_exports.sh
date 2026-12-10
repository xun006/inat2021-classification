#!/usr/bin/env bash
set -euo pipefail

CLASSIFIER_ROOT=${CLASSIFIER_ROOT:-Classifier/outputs}

for seed in 42 43 44; do
  for group in A B C D G H I; do
    run_dir="$CLASSIFIER_ROOT/$group/seed_$seed"
    if [[ ! -f "$run_dir/official_val_export/complete.json" ]]; then
      python -m Classifier.experiment export \
        --group "$group" --seed "$seed" --output-root "$CLASSIFIER_ROOT" \
        --split-dir MisD/data/official_val \
        --name official_val_export --expected-samples 42710
    fi
    if [[ ! -f "$run_dir/detector_calibration_export/complete.json" ]]; then
      python -m Classifier.experiment export \
        --group "$group" --seed "$seed" --output-root "$CLASSIFIER_ROOT" \
        --split-dir MisD/data/detector_calibration \
        --name detector_calibration_export --expected-samples 21355
    fi
  done
done
