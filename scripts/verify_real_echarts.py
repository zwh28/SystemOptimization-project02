"""Validate frozen ECharts inputs, execution paths and quality scores without a GPU."""
import argparse
import csv
import math
from pathlib import Path
from qwenbench.audit import audit_suite, paired_speedup
from qwenbench.common import read_json, read_jsonl, sha256

def check(out, csv_file=None):
    snap = Path('data/real-echarts/issues.json')
    frozen = read_json(out / "data/prepared_manifest.json")
    assert sha256(snap) == frozen["source_snapshot_sha256"]
    source = {f"echarts-{s['number']}": s for s in read_json(snap)}
    prompts = read_jsonl(out / "data/formal.prepared.jsonl")
    assert len(source) == len(prompts) == len({p["id"] for p in prompts}) == 24
    assert sha256(out/'data/formal.jsonl') == frozen['source_sha256']['formal']
    token_hash = sha256(out/'data/formal.prepared.jsonl')
    assert token_hash == frozen['sha256']['formal.prepared.jsonl']
    for row in prompts:
        s = source[row["id"]]
        text = f"Title: {s['title']}\nDescription:\n{s['excerpt']}"
        assert row['body']==row['natural_text']==row['controlled_text']==text
        # The Qwen chat template trims trailing spaces at the message boundary.
        user_message = "<|im_start|>user\n" + text.rstrip() + "<|im_end|>"
        assert user_message in row['natural_prompt'] == row['controlled_prompt']
        assert len(row['natural_ids']) == row['target_tokens']
        assert row['controlled_ids']==row['natural_ids']
        assert s['url']==row["source_url"]==f"https://github.com/apache/echarts/issues/{s['number']}"
        assert row['answer']=={'category':{'bug':'bug','new-feature':'feature'}[s['label']]}
    report = read_json(out/'audit-and-effects.json')
    for pair in report['effects']:
        result = paired_speedup(out/'performance/summary.jsonl', pair['before'], pair['after'])
        assert math.isclose(pair['geometric_mean'], result['geometric_mean'])
        assert all(math.isclose(x,y) for x,y in zip(pair['bootstrap95'],result['bootstrap95']))
    details = []
    for mode, count in [('performance',20),('quality',12)]:
        base = out/mode
        audit = audit_suite(base)
        assert audit['status']=='ok' and audit['runs']==count
        assert audit['summary_sha256']==next(a['summary_sha256'] for a in report['audits'] if a['mode']==mode)
        manifest = read_json(base/'manifest.json')
        assert manifest['model']==frozen['model'] and manifest['data_sha256']==token_hash
        assert manifest['specs']==read_json('configs/real-echarts-cross.json')
        trials=read_jsonl(base/'summary.jsonl')
        for trial in trials:
            run = Path(trial['artifact'])
            rt = read_json(run/'runtime.json')
            assert rt['spec']==trial['spec'] and trial['spec'] in manifest['specs']
            assert trial['data_sha256']==token_hash and rt['attention_resolved']=='sdpa'
            assert not any(rt['loading'].values())
            prefix = 'fla.ops.' if trial['spec']['delta']=='fla' else 'transformers.models.'
            for key in ['torch_chunk_gated_delta_rule','torch_recurrent_gated_delta_rule']:
                assert rt['calls']['generate:'+key] > 0
                assert rt['delta_after'][key] and all(v.startswith(prefix) for v in rt['delta_after'][key])
            if mode == 'quality':
                seed=manifest['config']['quality_seeds'][trial['repeat']]
                requests=read_jsonl(run/'requests.jsonl')
                for item in requests:
                    origin=source[item['id']]
                    details.append([origin['url'],origin['label'],trial['name'],seed,item['text'],int(item['score']['exact'])])
                assert math.isclose(sum(x['score']['exact'] for x in requests)/24,trial['quality']['exact_match'])
        for name,stats in report[mode].items():
            rows=[r for r in trials if r['name']==name]
            for key in ['tokens_per_s','requests_per_s','request_p95_s','peak_allocated_bytes']:
                assert math.isclose(sum(r[key] for r in rows)/len(rows),stats[key]['mean'])
    assert len(details)==288
    if csv_file:
        with csv_file.open('w', encoding='utf-8-sig',newline='') as fp:
            writer=csv.writer(fp)
            writer.writerow(['issue_url','project_label','config','seed','generated_text','strict_match'])
            writer.writerows(details)
    print('PASS: 24 unique sources, 20 performance runs, 12 quality runs, 768 requests, 32 backend checks.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--csv',type=Path)
    args=parser.parse_args()
    check(args.out,args.csv)
