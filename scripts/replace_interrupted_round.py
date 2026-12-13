"""Transparent logical-block replacement; keep every original measured artifact."""
import shutil
import sys
from pathlib import Path
from qwenbench.common import read_jsonl, write_json

study=Path(sys.argv[1])
index=int(sys.argv[2])
original=study/'cross-performance/summary.jsonl'
backup=original.with_name('summary.before-sleep-replacement.jsonl')
replacement=study/'cross-performance-replacement/summary.jsonl'
if backup.exists():
    raise FileExistsError('Never replace a block twice silently')
rows=read_jsonl(original)
new=read_jsonl(replacement)
old=[r for r in rows if r['repeat']==index]
if len(old)!=4 or len(new)!=4 or any(r['status']!='ok' for r in new):
    raise RuntimeError('Require a complete four-configuration paired block')
if {r['name'] for r in old}!={r['name'] for r in new}:
    raise RuntimeError('Replacement configuration identities changed')
shutil.copy2(original,backup)
for row in new:
    row['replacement_provenance']={'logical_block':index,'raw_repeat':row['repeat'],
        'raw_summary':str(replacement),'reason':'Externally logged Windows idle sleep during original paired block; rerun all four configurations, independent of observed speed.'}
    row['repeat']=index
composite=[r for r in rows if r['repeat']!=index]+new
composite.sort(key=lambda r:(r['repeat'],r['name']))
import json
temporary=original.with_suffix('.jsonl.tmp')
temporary.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in composite),encoding='utf-8')
temporary.replace(original)
write_json(study/'measurement-replacement.json',{'logical_block':index,
    'reason':'Windows Power-Troubleshooter recorded sleep 2026-11-10T10:23:20Z to 11:21:40Z; cross-kernel repeat 2 interrupted. Entire paired block rerun after original measurements.',
    'original_summary':str(backup),'replacement_summary':str(replacement),
    'original_artifacts_preserved':[r['artifact'] for r in old],
    'policy':'No throughput-based exclusion. Original raw rows and all artifacts remain available.'})
print('Composite five-block analysis written; all original artifacts preserved.')
