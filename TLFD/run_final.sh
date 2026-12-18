#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PYTHON="${PYTHON:-python}"
CFG="${CFG:-TLFD/config_c.json}"
OUT="${OUT:-$("$PYTHON" -B -c 'from TLFD.common import config; import sys; print(config(sys.argv[1])["output_root"])' "$CFG")}"
PROTOTYPES="${PROTOTYPES:-$OUT/prototypes}"
DEVICE="${DEVICE:-cuda}"
# Lock the model using calibration data before running this script.
if [[ "${SUITE:-0}" == 1 ]]; then
  MODEL="${MODEL:-$OUT/ablation_seed42/model.json}"
else
  MODEL="${MODEL:-$OUT/full_logistic_seed0/model.json}"
fi
"$PYTHON" -B -m TLFD export --config "$CFG" --audit "$OUT/audit/audit.json" --prototypes "$PROTOTYPES" --split official_val --out "$OUT/cache/official_val" --model "$MODEL" --allow-official-val --device "$DEVICE" --batch-size "${BATCH:-16}" --workers "${WORKERS:-8}"
if [[ "${SUITE:-0}" == 1 ]]; then
  "$PYTHON" -B -m TLFD.q3_ablation test "$OUT/cache/official_val" "$MODEL" "$OUT/final" --allow-official-val
else
  "$PYTHON" -B -m TLFD evaluate --cache "$OUT/cache/official_val" --model "$MODEL" --out "$OUT/final" --allow-official-val
fi
