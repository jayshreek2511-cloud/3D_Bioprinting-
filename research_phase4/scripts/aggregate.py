"""Aggregate controlled Phase 4 results, seed-paired deltas, curves and confusion matrices."""
import csv,json,re
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parents[1]
D=R/'results'
U=R/'figures'
baseline=defaultdict(list)
learned=defaultdict(list)
prior={}
for f in sorted(D.glob('*.json')):
    r=json.loads(f.read_text())
    if re.fullmatch(r'B0[1-6]_[0-9]{2}',f.stem):
        baseline[r['mode']].append(r)
    if 'code' in r and 'scores' in r and '_smoke' not in f.stem:
        name='|'.join((r['code'],r['mix'],str(r['weight']), 'equal_total' if 'equal_total' in f.stem else 'main'))
        learned[name].append(r)
    if f.name.startswith('G_') and 'synthetic_dev' in r:
        prior[f.stem]=r
def describe(values):
    vs=[v for v in values if v is not None]
    return None if not vs else dict(mean=float(np.mean(vs)),sd=float(np.std(vs,ddof=1)) if len(vs)>1 else None,n=len(vs))
def metric_stats(records,fun): return describe([fun(r) for r in records])
B={}
for name,rs in baseline.items():
    B[name]=dict(seeds=[r['seed'] for r in rs], f1=metric_stats(rs,lambda r:r['metrics']['macro_f1']),
                 acc=metric_stats(rs,lambda r:r['metrics']['accuracy']),
                 balanced=metric_stats(rs,lambda r:r['metrics']['balanced_accuracy']),
                 real=metric_stats(rs,lambda r:r['subgroups']['real']['macro_f1']),
                 seconds=metric_stats(rs,lambda r:r['seconds']),epochs=metric_stats(rs,lambda r:len(r['history'])),
                 inference_seconds=metric_stats(rs,lambda r:r['inference_seconds']),
                 updates=metric_stats(rs,lambda r:r['updates']),trainable=rs[0]['trainable'])
if baseline.get('B06'):
    B['B02']=dict(B['B06'],alias_of='B06',note='longer full fine-tuning is the same condition')
S={}
for group,rs in learned.items():
    section={}
    for k in sorted({x for r in rs for x in r['scores']}):
        sub=[r['scores'][k] for r in rs if k in r['scores']]
        section[k]={m:metric_stats(sub,lambda r:r.get(m)) for m in ('macro_f1','accuracy','balanced_accuracy',
                  'good_to_over','defective_to_good','inference_seconds','width_mae_mask_px','coverage_mae_fraction',
                  'area_mae_fraction','mask_iou','mask_n')}
    embedding={k:metric_stats(rs,lambda r:r['embedding'].get(k)) for k in ('appearance_distance','geometry_distance',
                   'geometry_rank_fraction','mean_dimension_std','effective_rank','class_center_separation_ratio')}
    S[group]=dict(seeds=[r['seed'] for r in rs],scores=section,embedding=embedding,
                  seconds=metric_stats(rs,lambda r:r['seconds']),
                  steps=rs[0]['optimizer_updates'],eligible_fit=rs[0]['eligible_first'],
                  head=rs[0]['primary_head_parameters'],width=metric_stats(rs,lambda r:r['held_width_probe_mae_px']),
                  exposures=rs[0]['exposures'],aux_exposures=metric_stats(rs,lambda r:sum(r.get('auxiliary_exposures',{}).values())))
out=dict(baselines=B,controlled=S,baseline_runs=sum(map(len,baseline.values()))-len(baseline.get('B01',[])),
         controlled_runs=sum(map(len,learned.values())),replication_runs=len(prior),
         cumulative_seconds=sum(r['seconds'] for k,rs in baseline.items() if k!='B01' for r in rs)+
                            sum(r['seconds'] for rs in learned.values() for r in rs)+sum(r['seconds'] for r in prior.values()))
(D/'aggregate.json').write_text(json.dumps(out,indent=2))
pairs=[]
for stage,policy,qual in [('C','synthetic','main'),('C','synthetic','equal_total'),('E','mixed','main'),
                          ('E','synthetic','main'),('F','synthetic','main'),('G','mixed','main'),('H','synthetic','main')]:
    control={'C':'C01','E':'E01','F':'F01','G':'G01','H':'H01'}[stage]
    reference={r['seed']:r for r in learned.get(f'{control}|{policy}|0.1|main',[])}
    for g,rs in learned.items():
        if not g.startswith(stage) or g.split('|')[1]!=policy or g.split('|')[3]!=qual: continue
        for q in ('real','trajectory_base','palette_base','palette_held_palette'):
            shared=[(r,reference[r['seed']]) for r in rs if r['seed'] in reference and q in r['scores'] and q in reference[r['seed']]['scores']]
            if shared:
                d=[r['scores'][q]['macro_f1']-a['scores'][q]['macro_f1'] for r,a in shared]
                pairs.append(dict(arm=g,comparison=control,cohort=q,n=len(d),paired_mean=float(np.mean(d)),
                                  sample_sd=float(np.std(d,ddof=1)) if len(d)>1 else '',individual_deltas=d))
if pairs:
    with (D/'paired_deltas.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=pairs[0].keys()); w.writeheader(); w.writerows(pairs)
if baseline:
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for ax,(code,rs) in zip(axes.flat,sorted(baseline.items())):
        for r in rs:
            ax.plot([h['epoch'] for h in r['history']],[h['macro_f1'] for h in r['history']],'.-',label=r['seed'])
        ax.set_title(code)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Development macro F1')
        ax.legend()
    fig.savefig(U/'baseline_learning_curves.png',dpi=135); plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(10,7),layout='constrained')
    for ax,(code,rs) in zip(axes.flat,sorted(baseline.items())):
        m=np.array(rs[0]['metrics']['confusion'])
        ax.imshow(m,cmap='Blues',vmin=0,vmax=400)
        ax.set_xticks(range(3),['Good','Under','Over'])
        ax.set_yticks(range(3),['Good','Under','Over'])
        ax.set_title(code+' seed 42')
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
        for i in range(3):
            for j in range(3):
                ax.text(j,i,str(m[i,j]),ha='center',va='center',color='white' if m[i,j]>220 else 'black')
    fig.savefig(U/'baseline_confusion.png',dpi=135); plt.close(fig)
if prior:
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    for name,r in prior.items():
        if '_ep36_' not in name: continue
        x=[e['epoch']*8 for e in r['history']]
        ax.plot(x,[e['macro_f1'] for e in r['history']],label=r['task'])
    ax.axvline(96,ls='--',color='black')
    ax.set_xlabel('Optimizer updates'); ax.set_ylabel('Held Phase 3 macro F1'); ax.legend()
    fig.savefig(U/'phase3_convergence.png',dpi=130); plt.close(fig)
if any(k.startswith('F') for k in S):
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    for k,v in S.items():
        if not k.startswith('F') or not v['embedding']['geometry_distance']: continue
        a=v['embedding']['appearance_distance']['mean']
        g=v['embedding']['geometry_distance']['mean']
        ax.scatter(a,g)
        ax.annotate(k.split('|')[0]+'/'+k.split('|')[2],(a,g),xytext=(3,3),textcoords='offset points',fontsize=8)
    ax.set_xlabel('Same-geometry color cosine distance')
    ax.set_ylabel('Different-geometry cosine distance')
    fig.savefig(U/'counterfactual_embeddings.png',dpi=130); plt.close(fig)
for group in ('C','E','F','G','H'):
    items=[(k,v) for k,v in S.items() if k.startswith(group)]
    if not items: continue
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    real=[v['scores']['real']['macro_f1']['mean'] for _,v in items]
    ax.plot(range(len(items)),real,'.-',label='Provisional real')
    if any('trajectory_base' in v['scores'] for _,v in items):
        ax.plot(range(len(items)),[v['scores']['trajectory_base']['macro_f1']['mean'] for _,v in items],'.-',label='Held trajectory')
    ax.set_xticks(range(len(items)),[k.replace('|main','').replace('|synthetic','') for k,_ in items],rotation=60,ha='right',fontsize=7)
    ax.set_ylim(0,1); ax.set_ylabel('Macro F1'); ax.legend()
    fig.savefig(U/f'{group}_comparisons.png',dpi=130); plt.close(fig)
for k,v in S.items():
    print(k,','.join(f'{x}:{y["macro_f1"]["mean"]:.3f}' for x,y in v['scores'].items()
        if x in ('real','trajectory_base','palette_base','palette_held_palette','trajectory_steady','trajectory_post_step')),
        'n',len(v['seeds']))
print('Measured run seconds:',out['cumulative_seconds'])
