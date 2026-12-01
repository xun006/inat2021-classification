#!/usr/bin/env bash
set -euo pipefail

python -m Q2_accuracy_detectability.q2_pipeline analyze \
  --classifier-root Classifier/outputs \
  --official-export-name official_val_export \
  --calibration-export-name detector_calibration_export \
  --output Q2_accuracy_detectability/results
