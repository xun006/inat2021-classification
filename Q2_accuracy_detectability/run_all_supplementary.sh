#!/usr/bin/env bash
set -euo pipefail

CLASSIFIER_ROOT=${CLASSIFIER_ROOT:-Classifier/outputs}
PROTOTYPES=${PROTOTYPES:-Q2_accuracy_detectability/frozen_plantclef_train_prototypes.npz}
OUTPUT=${OUTPUT:-Q2_accuracy_detectability/results_supplementary_full}
TEMPERATURE_DEVICE=${TEMPERATURE_DEVICE:-cuda}
PROTOTYPE_DEVICE=${PROTOTYPE_DEVICE:-cuda}

if [[ -e "$OUTPUT" ]]; then
  echo "Refusing to overwrite existing output: $OUTPUT" >&2
  exit 2
fi

# Stage 0: freeze the shared hard-pair source before reading official_val results.
if [[ ! -f "$PROTOTYPES" || ! -f "${PROTOTYPES%.npz}.json" ]]; then
  python -m Q2_accuracy_detectability.prototype_export \
    --config Classifier/config.json --device "$PROTOTYPE_DEVICE" --output "$PROTOTYPES"
fi

mkdir -p "$OUTPUT"

# Stages 1-3: freeze calibration parameters/thresholds, then run transition,
# review-workload, and probability-calibration evaluations on official_val.
python -m Q2_accuracy_detectability.supplemental \
  --classifier-root "$CLASSIFIER_ROOT" \
  --official-export-name official_val_export \
  --calibration-export-name detector_calibration_export \
  --seeds 42 43 44 \
  --bootstrap-replicates 10000 \
  --random-seed 20261201 \
  --temperature-device "$TEMPERATURE_DEVICE" \
  --output "$OUTPUT/experiments_1_to_3"

# Stage 4: taxonomy-distance, within-genus, and frozen hard-pair analysis.
python -m Q2_accuracy_detectability.finegrained \
  --classifier-root "$CLASSIFIER_ROOT" \
  --official-export-name official_val_export \
  --seeds 42 43 44 \
  --prototypes "$PROTOTYPES" \
  --pair-count 50 \
  --bootstrap-replicates 10000 \
  --random-seed 20261201 \
  --output "$OUTPUT/experiment_4_finegrained"

python - "$OUTPUT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
parts = [
    root / "experiments_1_to_3" / "complete.json",
    root / "experiment_4_finegrained" / "complete.json",
]
payloads = [json.loads(path.read_text(encoding="utf-8")) for path in parts]
if any(value.get("status") != "complete" for value in payloads):
    raise SystemExit("supplementary experiment completion check failed")
(root / "complete.json").write_text(json.dumps({
    "status": "complete",
    "experiments": [
        "four_way_transition_confidence",
        "fixed_recall_review_workload",
        "probability_calibration",
        "finegrained_taxonomic_analysis",
    ],
    "component_manifests": [str(path) for path in parts],
}, indent=2) + "\n", encoding="utf-8")
PY
