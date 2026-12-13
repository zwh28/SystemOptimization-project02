"""Final figures use measured formal suites only; labels distinguish timing scopes."""
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from qwenbench.audit import paired_quality
from qwenbench.common import read_json, read_jsonl

root=Path(sys.argv[1] if len(sys.argv)>1 else 'results/study-v2-01')
out=root/'final-report/figures'
out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200})
names=['cross-base','cross-app','cross-kernel','V3']
labels=['Serial / reference','Batch / reference','Serial / FLA','Batch / FLA']
colors=['#6b7785','#4477aa','#cc9955','#228866']


def groups(path):
    rows=read_jsonl(path)
    return {name:[r for r in rows if r['name']==name and r['status']=='ok'] for name in {r['name'] for r in rows}}


def values(rows,key,scale=1):
    data=[r[key]/scale for r in rows]
    return statistics.mean(data),statistics.stdev(data) if len(data)>1 else 0


def save(fig,name):
    fig.tight_layout()
    fig.savefig(out/f'{name}.png')
    fig.savefig(out/f'{name}.svg')
    plt.close(fig)


cross=groups(root/'cross-performance/summary.jsonl')
fig,axes=plt.subplots(1,2,figsize=(10,4))
for axis,key,ylabel,scale in [(axes[0],'tokens_per_s','Output tokens / s',1),(axes[1],'peak_allocated_bytes','Peak allocated memory (GiB)',1024**3)]:
    stats=[values(cross[n],key,scale) for n in names]
    axis.bar(range(4),[x[0] for x in stats],yerr=[x[1] for x in stats],color=colors,capsize=3)
    axis.set_xticks(range(4),labels,rotation=22,ha='right')
    axis.set_ylabel(ylabel)
    axis.grid(axis='y',alpha=.2)
save(fig,'cross-overview')

app=groups(root/'application/summary.jsonl')
fig,axes=plt.subplots(1,2,figsize=(9,3.7))
for axis,key,ylabel in [(axes[0],'tokens_per_s','Output tokens / s'),(axes[1],'padding_ratio','Input padding ratio')]:
    stats=[values(app[n],key) for n in ['V0','V1','V2']]
    axis.bar(range(3),[x[0] for x in stats],yerr=[x[1] for x in stats],color=colors[:3],capsize=3)
    axis.set_xticks(range(3),['V0: serial','V1: batch','V2: bucket'])
    axis.set_ylabel(ylabel); axis.grid(axis='y',alpha=.2)
save(fig,'application')

lengths={target:{**groups(root/f'length-{target}/summary.jsonl'),**groups(root/f'kernel-length-{target}/summary.jsonl')} for target in [128,512,1024]}
fig,axes=plt.subplots(1,2,figsize=(10,4))
for i,name in enumerate(['V0','V1','V2','V3']):
    for axis,key,scale,ylabel in [(axes[0],'tokens_per_s',1,'Output tokens / s'),(axes[1],'peak_allocated_bytes',1024**3,'Peak allocated memory (GiB)')]:
        stats=[values(lengths[t][name],key,scale) for t in [128,512,1024]]
        axis.errorbar([128,512,1024],[s[0] for s in stats],yerr=[s[1] for s in stats],marker='o',capsize=3,label=name,color=colors[i])
        axis.set_xscale('log',base=2); axis.set_xticks([128,512,1024],['128','512','1024'])
        axis.set(xlabel='Input token target',ylabel=ylabel); axis.grid(alpha=.2); axis.legend()
save(fig,'length-scaling')

fig,ax=plt.subplots(figsize=(7,4))
for name,label,color in zip(names,labels,colors):
    x,xerr=values(cross[name],'request_p95_s'); y,yerr=values(cross[name],'tokens_per_s')
    ax.errorbar(x,y,xerr=xerr,yerr=yerr,fmt='o',color=color,capsize=3,label=label)
ax.set(xlabel='Offline request completion p95 (s)',ylabel='Output tokens / s')
ax.grid(alpha=.2); ax.legend()
save(fig,'latency-throughput')

quality=groups(root/'cross-quality/summary.jsonl')
fig,ax=plt.subplots(figsize=(9,4))
for index,(name,label,color) in enumerate(zip(names,labels,colors)):
    stats=[]
    for key in ['json_parse_rate','field_accuracy','exact_match']:
        d=[r['quality'][key]*100 for r in quality[name]]
        stats.append((statistics.mean(d),statistics.stdev(d)))
    ax.bar(np.arange(3)+(index-1.5)*.18,[s[0] for s in stats],.18,yerr=[s[1] for s in stats],capsize=2,color=color,label=label)
ax.set_xticks(range(3),['JSON parse','Field exact value','Whole-object exact'])
ax.set(ylabel='Rate (%)',ylim=(0,105)); ax.grid(axis='y',alpha=.2); ax.legend(loc='lower left')
save(fig,'quality')

delta=paired_quality(root/'cross-quality/summary.jsonl','cross-app','V3')['metrics']
fig,ax=plt.subplots(figsize=(7,3.5))
for y,(metric,label) in enumerate([('parse_ok','JSON parse'),('correct_fields','Field exact value'),('exact','Whole object')]):
    d=delta[metric]; mean=d['mean_delta']*100; low,high=[x*100 for x in d['bootstrap95']]
    ax.errorbar(mean,y,xerr=[[max(0,mean-low)],[max(0,high-mean)]],fmt='o',capsize=4,color=colors[-1])
ax.set_yticks(range(3),['JSON parse','Field exact value','Whole object'])
ax.axvline(0,color='#777777',linestyle='--',linewidth=1)
ax.set_xlabel('FLA minus reference (percentage points), paired bootstrap 95%')
ax.grid(axis='x',alpha=.2)
save(fig,'quality-delta')

before=read_json(root/'profile/cuda_events.json')['ranges']
after=read_json(root/'kernel-profile/cuda_events.json')['ranges']
fig,axes=plt.subplots(1,2,figsize=(9,3.5))
for axis,keys,labels_ in [(axes[0],['prefill','decode'],['Prefill','Decode (15 steps)']),
                         (axes[1],['torch_chunk_gated_delta_rule','torch_recurrent_gated_delta_rule'],['DeltaNet prefill','DeltaNet decode'])]:
    x=np.arange(2)
    axis.bar(x-.18,[before[k]['cuda_event_s']*1000 for k in keys],.36,label='Reference',color=colors[0])
    axis.bar(x+.18,[after[k]['cuda_event_s']*1000 for k in keys],.36,label='FLA',color=colors[-1])
    axis.set_xticks(x,labels_); axis.set_ylabel('Diagnostic CUDA Event range (ms)')
    axis.grid(axis='y',alpha=.2); axis.legend()
save(fig,'diagnostic-ranges')
print(out)
