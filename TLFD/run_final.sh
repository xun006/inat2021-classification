#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PYTHON="${PYTHON:-python}"
CFG="${CFG:-TLFD/config_c.json}"
OUT="${OUT:-TLFD/outputs/classifier_c_seed42}"
DEVICE="${DEVICE:-cuda}"
# Lock the model using calibration data before running this script.
MODEL="${MODEL:-$OUT/full_logistic_seed0/model.json}"
"$PYTHON" -B -m TLFD export --config "$CFG" --audit "$OUT/audit/audit.json" --prototypes "$OUT/prototypes" --split official_val --out "$OUT/cache/official_val" --model "$MODEL" --allow-official-val --device "$DEVICE" --batch-size "${BATCH:-16}" --workers "${WORKERS:-8}"
"$PYTHON" -B -m TLFD evaluate --cache "$OUT/cache/official_val" --model "$MODEL" --out "$OUT/final" --allow-official-val
