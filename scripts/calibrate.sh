#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export HF_HUB_OFFLINE=1
OUT="${1:?supply new calibration path}"
finish() {
    local code=$?
    printf '%s\n' "$code" > "${OUT}.exit"
    exit "$code"
}
trap finish EXIT
.venv/bin/python -m qwenbench run --specs configs/calibration.json --split calibration --out "$OUT"
.venv/bin/python -m qwenbench select --summary "$OUT/summary.jsonl" --out "$OUT/selected.json"
.venv/bin/python -m qwenbench summarize --inputs "$OUT/summary.jsonl" --out "$OUT/report"
