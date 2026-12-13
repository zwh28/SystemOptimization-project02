#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export HF_HUB_OFFLINE=1
CAL="${1:?supply new calibration path}"
OUT="${2:?supply new study path}"
mkdir -p "$OUT"
stage() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" | tee -a "$OUT/stages.log"; }
finish() {
    local code=$?
    printf '%s\n' "$code" > "$OUT/exit-code.txt"
    exit "$code"
}
trap finish EXIT
stage 'waiting-for-calibration'
while [[ ! -f "${CAL}.exit" ]]; do sleep 5; done
if [[ "$(cat "${CAL}.exit")" != 0 ]]; then stage 'calibration-failed'; exit 1; fi
cp "$CAL/selected.json" "$OUT/selected.json"
stage 'bucket-calibration'
.venv/bin/python - "$OUT" <<'PY'
import sys
from pathlib import Path
from qwenbench.common import read_json, write_json
out = Path(sys.argv[1])
specs = read_json(out / 'selected.json')
write_json(out / 'bucket-specs.json', specs[1:])
PY
.venv/bin/python -m qwenbench run --specs "$OUT/bucket-specs.json" --split calibration --out "$OUT/bucket-calibration"
.venv/bin/python - "$OUT" <<'PY'
import sys
from pathlib import Path
from qwenbench.common import describe, read_json, read_jsonl, write_json
out = Path(sys.argv[1]); specs=read_json(out/'selected.json')
rows=read_jsonl(out/'bucket-calibration/summary.jsonl')
stats={s['name']: describe(r['tokens_per_s'] for r in rows if r['name']==s['name'] and r['status']=='ok') for s in specs[1:]}
plain, bucket = stats['V1'], stats['V2']
# Default to no sort if the one-SD ranges overlap; freeze before formal tests.
chosen = specs[2] if bucket['n']==5 and plain['n']==5 and bucket['mean']-bucket['std'] > plain['mean']+plain['std'] else specs[1]
write_json(out/'application-selection.json', {'source':'calibration only', 'stats':stats, 'chosen':chosen})
PY
stage 'formal-application-performance'
.venv/bin/python -m qwenbench run --specs "$OUT/selected.json" --split formal --out "$OUT/application"
stage 'formal-application-quality'
.venv/bin/python -m qwenbench run --specs "$OUT/selected.json" --split formal --mode quality --out "$OUT/quality"
stage 'profile-application-selected'
.venv/bin/python - "$OUT" <<'PY'
import sys
from pathlib import Path
from qwenbench.common import read_json, write_json
out=Path(sys.argv[1]); chosen=read_json(out/'application-selection.json')['chosen']
write_json(out/'profile-spec.json',[chosen])
PY
.venv/bin/python -m qwenbench profile --specs "$OUT/profile-spec.json" --out "$OUT/profile"
.venv/bin/python -m qwenbench recommend --profile "$OUT/profile" --out "$OUT/candidate.json"
.venv/bin/python - "$OUT" <<'PY'
import sys
from pathlib import Path
from qwenbench.common import read_json, write_json
out=Path(sys.argv[1]); evidence=read_json(out/'candidate.json')
if evidence['candidate']!='fla':
    print('Local profiling did not select FLA. Continuing the original fixed comparison only.', file=sys.stderr)
app=read_json(out/'application-selection.json')['chosen']
ref={**app,'delta':'reference'}; opt={**app,'delta':'fla'}
cross=[{**ref,'name':'cross-base','batch_size':1,'bucket':False},
       {**ref,'name':'cross-app'},
       {**opt,'name':'cross-kernel','batch_size':1,'bucket':False},
       {**opt,'name':'V3'}]
write_json(out/'cross.json',cross)
write_json(out/'verify.json',[{**ref,'name':'reference'},{**opt,'name':'fla'}])
write_json(out/'kernel-profile.json',[cross[-1]])
PY
stage 'kernel-numerical-verification'
.venv-kernels/bin/python -m qwenbench verify --specs "$OUT/verify.json" --out "$OUT/verification"
stage 'formal-cross-performance'
.venv-kernels/bin/python -m qwenbench run --specs "$OUT/cross.json" --split formal --out "$OUT/cross-performance"
stage 'formal-cross-quality'
.venv-kernels/bin/python -m qwenbench run --specs "$OUT/cross.json" --split formal --mode quality --out "$OUT/cross-quality"
stage 'profile-kernel'
.venv-kernels/bin/python -m qwenbench profile --specs "$OUT/kernel-profile.json" --out "$OUT/kernel-profile"
for TARGET in 128 512 1024; do
    stage "formal-length-$TARGET"
    .venv/bin/python -m qwenbench run --specs "$OUT/selected.json" --split formal --target "$TARGET" --out "$OUT/length-$TARGET"
    .venv-kernels/bin/python -m qwenbench run --specs "$OUT/kernel-profile.json" --split formal --target "$TARGET" --out "$OUT/kernel-length-$TARGET"
done
stage 'aggregate'
INPUTS=("$CAL/summary.jsonl" "$OUT/bucket-calibration/summary.jsonl" "$OUT/application/summary.jsonl" "$OUT/quality/summary.jsonl" "$OUT/cross-performance/summary.jsonl" "$OUT/cross-quality/summary.jsonl")
for TARGET in 128 512 1024; do INPUTS+=("$OUT/length-$TARGET/summary.jsonl" "$OUT/kernel-length-$TARGET/summary.jsonl"); done
.venv/bin/python -m qwenbench summarize --inputs "${INPUTS[@]}" --out "$OUT/report"
stage 'measurement-complete-await-report-and-acceptance'
