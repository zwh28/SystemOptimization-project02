import sys
from pathlib import Path

from qwenbench.common import read_jsonl,write_json

study=Path(sys.argv[1])
repro=Path(sys.argv[2])
original={r['id']:r for r in read_jsonl(study/'application/V0-r00/requests.jsonl')}
new=read_jsonl(repro/'results/reproduction/smoke-default-r00/requests.jsonl')
total,matched=0,0
items=[]
for row in new:
    expected=original[row['id']]['output_ids']
    actual=row['output_ids']
    total+=max(len(expected),len(actual))
    matched+=sum(a==b for a,b in zip(expected,actual))
    items.append({'id':row['id'],'exact_tokens':actual==expected,'expected_length':len(expected),'actual_length':len(actual)})
result={'status':'functional_pass' if len(new)==2 and matched==total else 'mismatch','requests':len(new),'token_match_fraction':matched/total,
        'items':items,'source_copy':str(repro),
        'interpretation':'Separate pinned dependency environment and source copy; shared immutable model. Two-request functional replay, not a fresh five-round performance replication.'}
write_json(study/'reproduction.json',result)
print(result)

if result['status'] != 'functional_pass': raise SystemExit('Replay output mismatch')
