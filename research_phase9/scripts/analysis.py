"""Analyze locked architecture, calibration, simulator and cascaded-inference outputs."""
from collections import defaultdict
import json
import numpy as np
from scipy.special import softmax
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from metrics_local import LABELS,scores,paired,temp,reliability,referral,intervention
from pathlib import Path
import csv,gzip
R=Path(__file__).resolve().parents[1]
def j(p):return json.loads((R/p).read_text(encoding='utf-8-sig'))
def csv_read(p):
    path=R/p
    op=gzip.open if path.suffix=='.gz' else open
    with op(path,'rt',newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,v):
    (R/p).write_text(json.dumps(v,indent=2),encoding='utf-8')
def tab(p,x):
    with (R/p).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(x[0]));w.writeheader();w.writerows(x)
def read(t,c='evaluation'):
    v=csv_read(f'results/{t}_{c}.csv')
    return v,np.array([[float(r[k]) for k in LABELS] for r in v])
def values(rr):
    return np.array([LABELS.index(r['label']) for r in rr]),np.array([r['pattern'] for r in rr])
def f1(y,p):
    f=[]
    for c in range(3):
        f.append(2*((y==c)&(p==c)).sum(-1)/(((y==c).sum(-1)+(p==c).sum(-1)).clip(1)))
    return np.mean(f,axis=0)
def safe_pair(d):
    return paired(d) if len(d)>1 else dict(mean=float(np.mean(d)),deltas=d,interval=None)

def adaptive():
    data=j('results/adaptive.json')['policies']; timing=j('results/latency.json')
    candidates={a:b for a,b in data.items() if a in timing}
    pareto=[]
    for a,d in candidates.items():
        s=d['metrics']['all']['f1']; t=timing[a]['mean_ms']
        dominates=lambda k: timing[k]['mean_ms']<=t and candidates[k]['metrics']['all']['f1']>=s
        if not any(dominates(k) and (timing[k]['mean_ms']<t or candidates[k]['metrics']['all']['f1']>s) for k in candidates if k!=a):
            pareto.append(a)
    base=data['Swin']['metrics']
    chosen=[a for a in pareto if candidates[a]['type']=='cascade' and
                timing[a]['mean_ms']<=timing['Swin']['mean_ms']*.8 and
                all(candidates[a]['metrics'][k]['f1']>=base[k]['f1']-.005 for k in ('all','infill')) and
                candidates[a]['metrics']['all']['defect_accept']<=base['all']['defect_accept']+.01]
    rr=csv_read('results/routing_predictions.csv.gz')
    by=defaultdict(list)
    for r in rr:by[r['policy']].append(r)
    y,p=values(by['Swin'])
    order=[r['image_id'] for r in by['Swin']]
    rng=np.random.default_rng(93013)
    idx=np.concatenate([rng.choice(x,(500,len(x))) for k in ('line','infill') for c in range(3)
                        for x in [np.flatnonzero((p==k)&(y==c))]],axis=1)
    b=np.array([LABELS.index(r['predicted']) for r in by['Swin']])
    intervals={}
    for k in candidates:
        if data[k]['type']!='cascade':continue
        assert [r['image_id'] for r in by[k]]==order
        a=np.array([LABELS.index(r['predicted']) for r in by[k]])
        intervals[k]={}
        for g in ('all','infill'):
            iv=idx if g=='all' else idx[:,p[idx[0]]=='infill']
            v=f1(y[iv],a[iv])-f1(y[iv],b[iv])
            intervals[k][g]=np.quantile(v,[.025,.975]).tolist()
    write('results/pareto.json',dict(frontier=pareto,operating_candidates=chosen,paired_image_intervals=intervals))
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    for a,v in candidates.items():
        color={'standalone':'#305f85','cascade':'#2a846c','ensemble':'#b16d36','random':'#8b8c90'}[v['type']]
        x=timing[a]['mean_ms'];y=v['metrics']['all']['f1']
        marker='x' if v['type']=='random' else ('o' if a in pareto else '.')
        ax.scatter(x,y,c=color,marker=marker,s=48 if a in pareto else 23)
        if a in pareto or v['type'] in ('standalone','ensemble'):
            ax.annotate(a.replace('_',' '),(x,y),xytext=(4,-12 if v['type']=='random' else 4),
                        textcoords='offset points',fontsize=8)
    ax.set(xlabel='Mean sequential batch-1 end-to-end latency (ms)',ylabel='Nominal macro F1')
    ax.margins(.18,.13)
    fig.savefig(R/'figures/accuracy_latency.png',dpi=180)
    plt.close(fig)

def false_curve(cal,p,cy,ey):
    thresholds=[float(np.quantile(cal[cy==0,0],x,method='lower')) for x in (0,.05,.1,.2,.3,.5,.75,.9,.95)]
    return [dict(threshold=t,false_accept=float((p[ey!=0,0]>=t).mean()),false_reject=float((p[ey==0,0]<t).mean()))
            for t in thresholds]

def main():
    adaptive()
    lock=j('configs/evaluation_lock.json')
    cfg=j('configs/protocol.json')
    models=list(cfg['models'])
    o={}
    probs={}
    sheet=[]
    ids=None
    for tag,meta in lock['entries'].items():
        rr,z=read(tag)
        order=[r['image_id'] for r in rr]
        if ids is None:ids=order
        assert ids==order and len(ids)==2000
        y,p=values(rr)
        o[tag]=scores(y,z.argmax(1),p)
        probs[tag]=z
        for k,v in o[tag].items():
            sheet.append(dict(checkpoint=tag,cohort=k,**{t:v[t] for t in ('n','accuracy','f1','good_flag','defect_accept','good_over')},
                    **{f'{a}_{m}':v['class_f1' if m=='f1' else m][i] for m in ('f1','precision','recall')
                        for i,a in enumerate(LABELS)}))
    tab('results/cohort_metrics.csv',sheet)
    hist=[]
    for tag,meta in lock['runs'].items():
        for step in meta['history']:
            hist.append(dict(run=tag,model=meta['model'],seed=meta['seed'],fit_images=meta['budget'],
                 selected=int(step['step']==meta['selection']),step=step['step'],loss=step['loss'],
                 **{f'validation_{k}_f1':step['validation'][k]['f1'] for k in ('all','infill','line')},
                 seconds=meta['seconds'],peak_mib=meta['peak_mib'],archived=int(meta['archive'])))
    tab('results/training_histories.csv',hist)
    scale={}
    sensitivities={}
    train=csv_read('manifests/nested_balanced.csv.gz')
    froz=csv_read('manifests/evaluation.csv')
    assert [r['image_id'] for r in froz]==ids
    hh=np.array([int(r['dhash'],16) for r in froz],np.uint64)
    for n in cfg['budgets']:
        if not all(f'{a}_scale_{n}_{s}' in lock['runs'] for a in models for s in cfg['seeds']):continue
        selected={a:[f'{a}_scale_{n}_{s}_s{lock["runs"][f"{a}_scale_{n}_{s}"]["selection"]}' for s in cfg['seeds']] for a in models}
        hist=lock['runs'][f'R18_scale_{n}_51']['history']
        modes={'selected':selected}
        for r in hist:
            u=r['step']
            modes[str(u)]={a:[f'{a}_scale_{n}_{s}_s{u}' for s in cfg['seeds']] for a in models}
        scale[str(n)]={}
        for mode,keys in modes.items():
            def samples(a,k,v):return [o[z][k][v] for z in keys[a]]
            scale[str(n)][mode]=dict(by_model={a:{k:{m:float(np.mean(samples(a,k,m))) for m in
                   ('f1','accuracy','defect_accept','good_flag')} for k in ('all','line','infill')} for a in models},
               paired={a:{g:safe_pair([x-y0 for x,y0 in zip(samples('Swin',g,'f1'),samples(a,g,'f1'))])
                         for g in ('all','line','infill')} for a in ('R18','Mobile')})
        th=np.array([int(r['dhash'],16) for r in train[:n]],np.uint64)
        dist=np.concatenate([np.bitwise_count(hh[i:i+48,None]^th[None,:]).min(1) for i in range(0,len(hh),48)])
        sens={}
        for lim in (3,4,6):
            use=dist>lim
            result=dict(n=int(use.sum()),cohorts={k:int(np.sum(use&(p==k))) for k in ('line','infill')})
            if all(np.sum(use&(p==g)&(y==c))>=5 for g in ('line','infill') for c in range(3)):
                result['by_model']={a:{g:float(np.mean([scores(y[use],probs[z][use].argmax(1),p[use])[g]['f1']
                          for z in selected[a]])) for g in ('all','line','infill')} for a in models}
            sens[str(lim)]=result
        sensitivities[str(n)]=sens
    source={}
    source_contrasts={
       'equal_total_mixed6_vs_real6':('mixed6','real6'),
       'add_synthetic_0_to_3k_fixed_real3':('mixed6','real3'),
       'add_synthetic_3k_to_6k_fixed_real3':('syn9','mixed6'),
       'double_real_fixed_synthetic0':('real6','real3'),
       'double_real_fixed_synthetic3':('real9','mixed6')}
    if any('_source_' in k for k in o):
        source={a:dict(arms={},contrasts={}) for a in ('R18','Swin')}
        for a in source:
            vals={arm:{g:np.array([[o[f'{a}_source_{d}_{arm}_{s}_s720'][g]['f1'] for s in (51,52)]
                       for d in (1,2)]) for g in ('all','line','infill')} for arm in ('real3','real6','mixed6','syn9','real9')}
            source[a]['arms']={arm:{g:dict(mean=float(x.mean()),subset_means=x.mean(1).tolist(),
                           optimization_sd_mean=float(x.std(1,ddof=1).mean())) for g,x in q.items()} for arm,q in vals.items()}
            source[a]['contrasts']={k:{g:(vals[b][g]-vals[c][g]).tolist() for g in ('all','infill','line')}
                                     for k,(b,c) in source_contrasts.items()}
        source['cross_reference']={arm:{g:np.subtract(source['Swin']['arms'][arm][g]['subset_means'],
                         source['R18']['arms'][arm][g]['subset_means']).tolist() for g in ('all','infill','line')}
                                      for arm in ('real3','real6','mixed6','syn9','real9')}
    d={};sim=j('configs/simulation_roster.json');groups=defaultdict(dict);sim_records=[]
    full_natural={}
    if all(f'{a}_scale_full_{s}' in lock['runs'] for a in models for s in cfg['seeds']):
        for a in models:
            z=[lock['runs'][f'{a}_scale_full_{s}']['selection'] for s in cfg['seeds']]
            full_natural[a]={k:float(np.mean([o[f'{a}_scale_full_{s}_s{u}'][k]['f1']
                  for s,u in zip(cfg['seeds'],z,strict=True)])) for k in ('all','line','infill')}
    for i,r in enumerate(sim):groups[r['geometry_id']][r['appearance_id']]=i
    assert len(groups)==107
    collect=defaultdict(lambda:[[],[],[],[]])
    for tag in lock['diagnostics']:
        a,_,n,s,u=tag.split('_')
        rr,z=read(tag,'calibration')
        cy,cp=values(rr)
        assert len(cy)==600 and not set(r['image_id'] for r in rr)&set(ids)
        t=temp(z,cy)
        matrices=[softmax(w/t0,axis=1) for t0 in (1.,t) for w in (z,probs[tag])]
        for dest,v in zip(collect[a,n],matrices,strict=True):dest.append(v)
        c,r,cc,rp=matrices
        d[tag]=dict(temperature=t,raw=reliability(r,y),scaled=reliability(rp,y),
                   referral=referral(cc,rp,y,p),false_curve=false_curve(cc,rp,cy,y))
        sr,sz=read(tag,'simulation')
        assert [r['image_id'] for r in sr]==[r['image_id'] for r in sim]
        sv=softmax(sz,axis=1)
        for g,v in groups.items():
            k=v['base'];base=sim[k]
            for view in ('held_palette','zoom'):
                i=v[view]
                sim_records.append(dict(model=a,budget=int(n),seed=int(s),mesh=g,bake=base['bake_id'],pattern=base['pattern'],
                       view=view,**intervention(sv[k],sv[i],LABELS.index(base['nominal_class']))))
    for (a,n),matrices in collect.items():
        c,r,cc,rp=[np.mean(x,axis=0) for x in matrices]
        d[f'{a}_{n}_ensemble']=dict(raw=reliability(r,y),scaled=reliability(rp,y),referral=referral(cc,rp,y,p),
                                  false_curve=false_curve(cc,rp,cy,y),scores=scores(y,rp.argmax(1),p))
    tab('results/simulator_pairs.csv',sim_records)
    sets=defaultdict(list)
    for r in sim_records:sets[r['model'],r['budget'],r['pattern'],r['view']].append(r)
    sim_table=[dict(model=a,budget=b,pattern=p0,view=v,n=len(x),
                    **{f:float(np.mean([r[f] for r in x])) for f in ('flip','js','agreement','base_agreement','conf_delta')})
                for (a,b,p0,v),x in sets.items()]
    write('results/study.json',dict(scaling=scale,full_natural=full_natural,duplicate_sensitivity=sensitivities,source=source,
          reliability=d,simulation=sim_table,confusions=o))
    plots(cfg,scale,d,lock)
    print('Phase 9 analysis finished')

def plots(cfg,scale,d,lock):
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    budgets=sorted(map(int,scale))
    for a in cfg['models']:
        for ax,k in zip(axes,('all','infill')):
            ax.plot(budgets,[scale[str(n)]['selected']['by_model'][a][k]['f1'] for n in budgets],'o-',label=a)
            ax.set(xscale='log',xlabel='Balanced fit images (half real)',ylabel='Nominal macro F1',title=k.title())
            ax.set_xticks(budgets,[f'{n//1000}K' for n in budgets])
    axes[0].legend()
    fig.savefig(R/'figures/scaling.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,k in zip(axes,('all','infill')):
        ax.axhline(0,ls=':',lw=1,color='gray')
        for name,mult in [('R18',.98),('Mobile',1.02)]:
            q=[scale[str(n)]['selected']['paired'][name][k] for n in budgets]
            effects=np.array([a['mean'] for a in q])*100
            bounds=np.array([a['interval'] for a in q])*100
            ax.errorbar(np.array(budgets)*mult,effects,
                        yerr=np.vstack([effects-bounds[:,0],bounds[:,1]-effects]),
                        marker='o',capsize=3,label=f'Swin vs {name}')
        ax.set(xscale='log',xlabel='Balanced fit images',ylabel='Paired macro-F1 difference (pp)',title=k.title())
        ax.set_xticks(budgets,[f'{n//1000}K' for n in budgets])
    axes[0].legend()
    fig.savefig(R/'figures/scaling_effects.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for a in cfg['models']:
        p=d[f'{a}_{lock["largest_complete"]}_ensemble']
        axes[0].plot(np.arange(1,2001)/2000,p['scaled']['risk'],label=a)
        axes[1].plot([q['false_reject'] for q in p['false_curve']],[q['false_accept'] for q in p['false_curve']],'o-',label=a)
    axes[0].set(xlabel='Retrospective coverage',ylabel='Nominal error among acted')
    axes[1].set(xlabel='Nominal Good false rejection',ylabel='Nominal defective false acceptance')
    axes[0].legend()
    fig.savefig(R/'figures/reliability.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
