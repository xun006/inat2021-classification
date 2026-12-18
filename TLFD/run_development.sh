#!/usr/bin/env bash
set -euo pipefail
# Run from any directory. Existing output folders are deliberately not overwritten.
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PYTHON="${PYTHON:-python}"
CFG="${CFG:-TLFD/config_c.json}"
OUT="${OUT:-$("$PYTHON" -B -c 'from TLFD.common import config; import sys; print(config(sys.argv[1])["output_root"])' "$CFG")}"
if [[ "${SUITE:-0}" == 1 && -n "${PAIRS:-}" && ! -f "$PAIRS" ]]; then
  echo "Cannot find Q2 pair file: $PAIRS" >&2
  exit 2
fi
DEVICE="${DEVICE:-cuda}"
BATCH="${BATCH:-16}"
WORKERS="${WORKERS:-8}"
"$PYTHON" -B -m TLFD doctor --config "$CFG"
if [[ "${RESUME_AFTER_AUDIT:-0}" == 1 ]]; then
  if [[ ! -s "$OUT/audit/audit.json" ]]; then
    echo "Cannot resume: missing or empty $OUT/audit/audit.json" >&2
    exit 2
  fi
  echo "Reusing $OUT/audit/audit.json (split fingerprints checked on load)"
else
  "$PYTHON" -B -m TLFD audit --config "$CFG" --out "$OUT/audit"
fi
if [[ -z "${PROTOTYPES:-}" ]]; then
  PROTOTYPES="$OUT/prototypes"
  "$PYTHON" -B -m TLFD prototypes --config "$CFG" --audit "$OUT/audit/audit.json" --out "$PROTOTYPES" --device "$DEVICE" --batch-size "$BATCH" --workers "$WORKERS"
fi
for SPLIT in detector_train detector_calibration; do
  "$PYTHON" -B -m TLFD export --config "$CFG" --audit "$OUT/audit/audit.json" --prototypes "$PROTOTYPES" --split "$SPLIT" --out "$OUT/cache/$SPLIT" --device "$DEVICE" --batch-size "$BATCH" --workers "$WORKERS"
done
# Only the requested TLFD method; no external detector or score baseline is run.
if [[ "${SUITE:-0}" == 1 ]]; then
  pair_args=()
  suite_out="$OUT/ablation_seed42"
  if [[ -n "${PAIRS:-}" ]]; then
    pair_args=(--pairs "$PAIRS")
  else
    echo "Development only. Refit with frozen Q2 pairs before official evaluation."
    suite_out="$OUT/ablation_dev_only"
  fi
  "$PYTHON" -B -m TLFD.q3_ablation fit "$OUT/cache/detector_train" "$OUT/cache/detector_calibration" "$suite_out" --config "$CFG" "${pair_args[@]}" --seed 42
else
  "$PYTHON" -B -m TLFD fit --config "$CFG" --train-cache "$OUT/cache/detector_train" --calibration-cache "$OUT/cache/detector_calibration" --variant full --detector logistic --seed 0 --out "$OUT/full_logistic_seed0"
fi
