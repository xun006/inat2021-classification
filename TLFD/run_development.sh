#!/usr/bin/env bash
set -euo pipefail
# Run from any directory. Existing output folders are deliberately not overwritten.
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PYTHON="${PYTHON:-python}"
CFG="${CFG:-TLFD/config_c.json}"
OUT="${OUT:-TLFD/outputs/classifier_c_seed42}"
DEVICE="${DEVICE:-cuda}"
BATCH="${BATCH:-16}"
WORKERS="${WORKERS:-8}"
"$PYTHON" -B -m TLFD doctor --config "$CFG"
"$PYTHON" -B -m TLFD audit --config "$CFG" --out "$OUT/audit"
"$PYTHON" -B -m TLFD prototypes --config "$CFG" --audit "$OUT/audit/audit.json" --out "$OUT/prototypes" --device "$DEVICE" --batch-size "$BATCH" --workers "$WORKERS"
for SPLIT in detector_train detector_calibration; do
  "$PYTHON" -B -m TLFD export --config "$CFG" --audit "$OUT/audit/audit.json" --prototypes "$OUT/prototypes" --split "$SPLIT" --out "$OUT/cache/$SPLIT" --device "$DEVICE" --batch-size "$BATCH" --workers "$WORKERS"
done
# Only the requested TLFD method; no external detector or score baseline is run.
"$PYTHON" -B -m TLFD fit --config "$CFG" --train-cache "$OUT/cache/detector_train" --calibration-cache "$OUT/cache/detector_calibration" --variant full --detector logistic --seed 0 --out "$OUT/full_logistic_seed0"
