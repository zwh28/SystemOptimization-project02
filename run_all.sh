#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE PYTHONPATH PYTHONHOME
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
mode=${1:---full}
if (( $# > 1 )); then echo "Expected at most one mode" >&2; exit 2; fi
case "$mode" in
    --audit|--smoke|--full) ;;
    *) echo 'Usage: bash run_all.sh [--audit|--smoke|--full]' >&2; exit 2 ;;
esac

python3 -m unittest discover -s tests
python3 -m scripts.check_archive
if [[ "$mode" == --audit ]]; then exit 0; fi
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Requires Linux x86_64 or WSL2"; exit 1; }
for cmd in python3.12 gcc nvidia-smi; do
    command -v "$cmd" >/dev/null || { echo "Missing $cmd. See README.md"; exit 1; }
done
source scripts/env.sh
id="run-$(date -u +%Y%m%dT%H%M%S)-$$"
out="results/$id"
cal="$out-calibration"
real="$out-real"
mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
trap 'echo "Failed at line $LINENO. See $out/run.log" >&2' ERR
echo "Starting $mode in $out"
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv

setup_env() {
    if [[ ! -x "$1/bin/python" ]]; then python3.12 -m venv "$1"; fi
    "$1/bin/python" -m scripts.bootstrap "$2"
}

setup_env .venv base
.venv/bin/python -m qwenbench doctor --require-gpu --out "$out/environment.json" >/dev/null
setup_env .venv-kernels kernels
.venv/bin/python -m scripts.ensure_model
export HF_HUB_OFFLINE=1

if [[ "$mode" == --smoke ]]; then
    .venv/bin/python -m qwenbench run --specs configs/smoke.json --split formal \
        --limit 2 --repeats 1 --out "$out/synthetic"
    .venv/bin/python -m scripts.prepare_real_echarts "$real"
    .venv-kernels/bin/python -m qwenbench --config "$real/experiment.json" run \
        --specs configs/real-echarts-cross.json --split formal --limit 2 \
        --repeats 1 --out "$real/smoke"
    .venv/bin/python - "$out/synthetic" "$real/smoke" <<'PY'
from pathlib import Path
import sys
from qwenbench.audit import audit_suite
from qwenbench.common import read_json, read_jsonl
for folder in sys.argv[1:]:
    audit = audit_suite(folder)
    assert audit["status"] == "ok", audit
    for trial in read_jsonl(Path(folder) / "summary.jsonl"):
        runtime = read_json(Path(trial["artifact"]) / "runtime.json")
        prefix = "fla.ops." if trial["spec"]["delta"] == "fla" else "transformers.models."
        for kind in ("chunk", "recurrent"):
            key = f"torch_{kind}_gated_delta_rule"
            paths = runtime["delta_after"][key]
            assert runtime["calls"]["generate:" + key] > 0
            assert paths and all(path.startswith(prefix) for path in paths), paths
        print("PASS", trial["name"], prefix)
PY
    echo "GPU smoke passed. Outputs: $out and $real"
    exit 0
fi

setup_env .venv-repro base
bash scripts/calibrate.sh "$cal"
bash scripts/finish_study.sh "$cal" "$out"
.venv/bin/python -m scripts.audit_study "$out" "$cal"
.venv/bin/python -m scripts.plot_final "$out"
bash scripts/run_real_echarts.sh "$id-real"
TRITON_CACHE_DIR="$PWD/.cache/cold-$id" .venv-kernels/bin/python \
    -m scripts.cold_kernel_probe "$out/cold-kernel-probe.json"

repro="$PWD/.repro/$id"
.venv/bin/python -m scripts.prepare_repro "$repro"
rpy="$PWD/.venv-repro/bin/python"
(
    cd "$repro"
    "$rpy" -m unittest discover -s tests
    "$rpy" -m qwenbench run --specs configs/smoke.json --split formal \
        --limit 2 --repeats 1 --out results/reproduction
)
.venv/bin/python -m scripts.compare_reproduction "$out" "$repro"
echo "Full run passed: $out/audit.json, $out/reproduction.json and $real/audit-and-effects.json"
