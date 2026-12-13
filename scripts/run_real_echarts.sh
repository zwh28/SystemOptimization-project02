#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export HF_HUB_OFFLINE=1
run_name="${1:-real-echarts-$(date -u +%Y%m%dT%H%M%S)}"
if [[ ! "$run_name" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo 'Use a simple run name under results/.' >&2
    exit 2
fi
out="results/$run_name"
if [[ ! -f "$out/data/prepared_manifest.json" ]]; then
    .venv/bin/python -m scripts.prepare_real_echarts "$out"
fi
for mode in performance quality; do
    .venv-kernels/bin/python -m qwenbench --config "$out/experiment.json" run \
        --specs configs/real-echarts-cross.json --split formal --mode "$mode" \
        --resume --out "$out/$mode"
done
.venv/bin/python -m scripts.summarize_real_echarts "$out"
.venv/bin/python -m scripts.verify_real_echarts "$out" --csv "$out/issue-predictions.csv"
