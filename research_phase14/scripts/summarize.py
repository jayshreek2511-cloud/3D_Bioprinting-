from common import *
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=R/'limitation5'
timing=rows(W/'research_phase10/results/timing_trials.csv')
series=defaultdict(list)
for r in timing:
    if r['budget']=='full' and r['policy'] in ['Swin','R18','Mobile','R18/entropy/20/replace']:
        series[r['panel'],r['policy']].append((int(r['routed']),float(r['ms'])))
stats=[]
for (panel,policy),values in series.items():
    route=np.array([a for a,b in values]);t=np.array([b for a,b in values])
    for subset,mask in [('all',np.ones(len(t),bool)),('routed',route==1),('local',route==0)]:
        if not mask.any():continue
        v=t[mask]
        stats.append(dict(panel=panel,policy=policy,subset=subset,n=len(v),route_rate=float(route.mean()),mean_ms=float(v.mean()),median_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),p99_ms=float(np.quantile(v,.99))))
table(out/'historical_cascade_tails.csv',stats)
bench=list(rows(out/'benchmark.csv'))
fig,ax=plt.subplots(figsize=(7,4))
for r in bench:
    ax.scatter(float(r['p95_ms']),float(r['macro_f1'])*100)
    ax.annotate(r['model']+' '+r['mode'],(float(r['p95_ms']),float(r['macro_f1'])*100),fontsize=7,xytext=(3,3),textcoords='offset points')
ax.set(xlabel='P95 model-forward latency (ms)',ylabel='Development macro F1 (%)',title='120-image development panel')
ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'accuracy_latency.png',dpi=160);plt.close(fig)
a=list(rows(R/'limitation4/perceptual_metrics.csv'))
fig,ax=plt.subplots(figsize=(7,4))
ax.plot([int(r['retained']) for r in a],[100*float(r['macro_f1']) for r in a],marker='o')
ax.set(xlabel='Retained official-test images',ylabel='Frozen macro F1 (%)',title='Prespecified similarity sensitivity')
ax.grid(alpha=.2);fig.tight_layout();fig.savefig(R/'limitation4/similarity_sensitivity.png',dpi=160);plt.close(fig)
print('Historical timing summaries and figures saved')
