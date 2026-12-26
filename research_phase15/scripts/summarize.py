from common import *
from collections import defaultdict
import torch,time
from models import Mixer
from torchvision.models import mobilenet_v3_large
from torch import nn
for folder in ['limitation1','limitation2']:
    p=R/folder
    records=rows(p/'results.csv')
    buckets=defaultdict(list)
    for r in records:
        if folder=='limitation2' and r['method'] not in ['dann','auxiliary']:r['domain_accuracy']=''
        key=tuple(r.get(k,'') for k in ['method','grid','split','group'])
        buckets[key].append(r)
    summary=[]
    for key,rs in sorted(buckets.items()):
        vals=np.array([float(r['macro_f1']) for r in rs])
        summary.append(dict(zip(['method','grid','split','group'],key),seeds=len(vals),mean_macro_f1=float(vals.mean()),sample_sd=float(vals.std(ddof=1)),minimum=float(vals.min()),maximum=float(vals.max()),seed_scores='|'.join(r['seed']+':'+r['macro_f1'] for r in rs)))
    table(p/'seed_summary.csv',summary)
    if folder=='limitation2':
        # Domain heads in ordinary supervised arms receive no domain loss.
        j=json.loads((p/'results.json').read_text(encoding='utf-8'))
        for r in j:
            if r['method'] not in ['dann','auxiliary']:r['domain_accuracy']=None
        dump(p/'results.json',j)
        table(p/'results.csv',records)
# Historical fixed-model reference on the exact development roster.
ref=[]
for name in ['Swin','Mobile','R18']:
    rs=rows(W/f'research_phase10/results/{name}_full_51_s7512_evaluation.csv')
    y=np.array([LABELS.index(r['label']) for r in rs])
    pred=np.array([LABELS.index(r['predicted']) for r in rs])
    m=metrics(y,pred)
    ref.append(dict(model=name,protocol='Frozen full mixed fit, 7512 updates; unmatched to new heads',n=m['n'],accuracy=m['accuracy'],macro_f1=m['macro_f1'],balanced_accuracy=m['balanced_accuracy']))
table(R/'frozen_development_reference.csv',ref)
# Architecture-only latency, including the frozen feature extractor.
torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
base=mobilenet_v3_large()
weight=W/'research_phase8c/weights/mobile.pth'
assert sha(weight)=='8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04'
base.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
base=base.features.to(device).eval()
x=torch.zeros(1,3,224,224,device=device)
bench=[]
with torch.inference_mode():
    for kind,grid in [('pooled',0),('static',4),('attention',4),('static',7),('attention',7)]:
        head=(nn.Sequential(nn.LayerNorm(960),nn.Linear(960,3)) if kind=='pooled' else Mixer(grid,kind)).to(device).eval()
        def forward():
            z=base(x)
            return head(z.mean((2,3)) if kind=='pooled' else z)
        for _ in range(20):forward()
        times=[]
        for _ in range(100):
            if device=='cuda':torch.cuda.synchronize()
            t=time.perf_counter();forward()
            if device=='cuda':torch.cuda.synchronize()
            times.append((time.perf_counter()-t)*1000)
        bench.append(dict(method=kind,grid=grid,device=device,head_parameters=sum(p.numel() for p in head.parameters()),total_parameters=sum(p.numel() for p in head.parameters())+sum(p.numel() for p in base.parameters()),mean_ms=float(np.mean(times)),p95_ms=float(np.quantile(times,.95))))
table(R/'limitation1/architecture_latency.csv',bench)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
for folder,group in [('limitation1','all'),('limitation2','real_infill')]:
    p=R/folder
    rs=[r for r in rows(p/'seed_summary.csv') if r['group']==group and r['split']=='evaluation']
    fig,ax=plt.subplots(figsize=(8,4))
    ax.bar([r['method']+' '+r['grid'] for r in rs],[100*float(r['mean_macro_f1']) for r in rs],yerr=[100*float(r['sample_sd']) for r in rs],capsize=3)
    ax.set(ylabel='Development macro F1 (%)',title=group+' · mean and seed SD');ax.tick_params(axis='x',rotation=25)
    fig.tight_layout();fig.savefig(p/'comparison.png',dpi=150);plt.close(fig)
print('Summaries, reference metrics, latency and figures complete')
