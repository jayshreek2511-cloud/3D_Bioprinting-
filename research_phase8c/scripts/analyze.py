"""Analyze sealed Phase 8C exports without loading data pixels or model weights."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from metrics import R,LABELS,load,tab,write,parts,read,scores,paired,temp,reliability,referral,intervention

def main():
    cfg=load(R/'configs/protocol.json')
    lock=load(R/'configs/lock.json')
    rec=load(R/'configs/recipes.json')
    selection=load(R/'configs/selection.json')
    data=[r for r in tab(R/'configs/roster.csv') if r['partition']=='evaluation']
    ids=[r['image_id'] for r in data]
    assert len(ids)==len(set(ids))==2000
    outcome={}
    all_metrics=[]
    for tag in lock['files']:
        rr,z=read(tag)
        assert [r['image_id'] for r in rr]==ids
        assert all(r['label']==q['extrusion_class'] and r['pattern']==q['pattern'] for r,q in zip(rr,data,strict=True))
        y,p=parts(rr)
        s=scores(y,z.argmax(1),p)
        outcome[tag]=s
        a,arm,pool,budget,seed,u=tag.split('_')
        all_metrics.extend(dict(model=a,recipe=arm,pool=pool,budget=budget,seed=seed,step=u,cohort=k,
            f1=v['f1'],accuracy=v['accuracy'],defect_accept=v['defect_accept'],good_flag=v['good_flag'],
            good_f1=v['class_f1'][0],under_f1=v['class_f1'][1],over_f1=v['class_f1'][2]) for k,v in s.items())
    write(R/'results/cohort_metrics.csv',all_metrics)
    histories=[]
    replays=[]
    for path in sorted((R/'results').glob('*.json')):
        record=load(path)
        if not isinstance(record,dict) or 'history' not in record:continue
        if record['schedule']=='replay':
            replays.append(dict(model=record['model'],seed=record['seed'],matches=record['replay_agreement'],
                                max_logit_delta=record['replay_max_logit_delta']))
        for h in record['history']:
            histories.append(dict(model=record['model'],recipe=record['schedule'],seed=record['seed'],
                           pool=record['pool'],budget=record['budget'],step=h['step'],loss=h['loss'],
                           **{k:h['validation'][k]['f1'] for k in ('all','line','infill')},
                           seconds=record['seconds'],peak_mib=record['peak_mib']))
    write(R/'results/training_histories.csv',histories)
    write(R/'results/replay_parity.csv',replays)
    result={}
    def key(a,s):return f'{a}_{rec[a]}_82001_2000_{s}'
    def get(a,s,h):
        k=key(a,s)
        return outcome[f"{k}_{lock['best'][k] if h=='best' else h}"]
    for h in [*cfg['horizons'],'best']:
        keyh=str(h)
        result[keyh]={}
        for a in rec:
            records=[get(a,s,h) for s in cfg['seeds']]
            means={k:{f:float(np.mean([x[k][f] for x in records])) for f in
                      ('f1','accuracy','defect_accept','good_flag','good_over')} for k in ('all','line','infill')}
            compare={base:{k:paired([get(a,s,h)[k]['f1']-get(base,s,h)[k]['f1'] for s in cfg['seeds']])
                          for k in ('all','line','infill')} for base in ('R18','Mobile') if base in rec and base!=a}
            result[keyh][a]=dict(means=means,paired=compare)
    convergence={}
    for a in rec:
        convergence[a]={k:paired([get(a,s,1440)[k]['f1']-get(a,s,360)[k]['f1']
                            for s in cfg['seeds']]) for k in ('all','line','infill')}
    efficient={}
    for n in cfg['budgets']:
        ef={}
        for a in selection['efficiency']:
            ef[a]={}
            for k in ('all','line','infill'):
                v=np.array([[outcome[f'{a}_{rec[a]}_{p}_{n}_{s}_1440'][k]['f1']
                               for s in cfg['eff_seeds']] for p in cfg['eff_subsets']])
                ef[a][k]=dict(mean=float(v.mean()),subset_means=v.mean(1).tolist(),
                         subset_sd=float(v.mean(1).std(ddof=1)),optimizer_sd=float(v.std(1,ddof=1).mean()))
        efficient[n]=ef
        if len(ef)==2:
            other=selection['efficiency'][1]
            ef['paired_difference']={k:paired([a-b for a,b in zip(ef[other][k]['subset_means'],ef['R18'][k]['subset_means'],strict=True)])
                  for k in ('all','line','infill')}
    diagnostics={}
    sim=load(R/'configs/simulation_roster.json')
    inter=[]
    pairs=defaultdict(dict)
    for j,s in enumerate(sim):pairs[s['geometry_id']][s['appearance_id']]=j
    assert len(pairs)==107
    for a in lock['diagnostics_models']:
        collectors=[[],[],[],[]]
        for seed in cfg['seeds']:
            k=key(a,seed)
            tag=f"{k}_{lock['best'][k]}"
            rc,c=read(tag,'calibration')
            re,e=read(tag)
            rs,v=read(tag,'simulation')
            assert [r['image_id'] for r in rc]==[r['image_id'] for r in tab(R/'configs/roster.csv') if r['partition']=='calibration']
            y,pat=parts(re)
            t=temp(c,parts(rc)[0])
            pr=[softmax(z/t0,axis=1) for t0 in (1,t) for z in (c,e)]
            diagnostics[f'{a}/{seed}']=dict(temperature=t,raw=reliability(pr[1],y),scaled=reliability(pr[3],y),
                                      policy=referral(pr[2],pr[3],y,pat),raw_policy=referral(pr[0],pr[1],y,pat))
            for dst,x in zip(collectors,pr,strict=True):dst.append(x)
            assert [r['image_id'] for r in rs]==[r['image_id'] for r in sim]
            sv=softmax(v,axis=1)
            for gid,idx in pairs.items():
                base=idx['base']
                for condition in ('held_palette','zoom'):
                    i=idx[condition]
                    assert sim[base]['nominal_class']==sim[i]['nominal_class']
                    inter.append(dict(model=a,seed=seed,geometry=gid,bake=sim[base]['bake_id'],
                             pattern=sim[base]['pattern'],intervention=condition,
                             **intervention(sv[base],sv[i],LABELS.index(sim[base]['nominal_class']))))
        pr=[np.mean(v,axis=0) for v in collectors]
        diagnostics[f'{a}/ensemble']=dict(raw=reliability(pr[1],y),scaled=reliability(pr[3],y),
                                     policy=referral(pr[2],pr[3],y,pat),raw_policy=referral(pr[0],pr[1],y,pat),
                                     scores=scores(y,pr[3].argmax(1),pat))
    write(R/'results/simulator_pairs.csv',inter)
    grouped=defaultdict(list)
    for record in inter:grouped[record['model'],record['intervention'],record['pattern']].append(record)
    simulation=[dict(model=a,intervention=view,pattern=pattern,n=len(v),
                  **{k:float(np.mean([r[k] for r in v])) for k in ('flip','conf_delta','js','base_agreement','agreement')})
                for (a,view,pattern),v in grouped.items()]
    (R/'results/study.json').write_text(json.dumps(dict(matched=result,convergence=convergence,efficiency=efficient,
        diagnostics=diagnostics,simulation=simulation,evaluation_by_checkpoint=outcome),indent=2))
    figure,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for a in rec:
        v=[[r[k] for r in histories if r['model']==a and r['recipe']==rec[a] and r['pool']==82001
           and r['budget']==2000 and r['step']==n] for n in cfg['horizons'] for k in ('all','infill')]
        for j,axis in enumerate(axes):
            axis.plot(cfg['horizons'],[np.mean(x) for x in v[j::2]],'o-',label=a)
            axis.set(xlabel='Matched optimizer updates',ylabel='Validation macro F1',title=('Overall','Infill')[j])
    axes[0].legend()
    figure.savefig(R/'figures/convergence.png',dpi=160)
    plt.close(figure)
    figure,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ai,k in enumerate(('all','infill')):
        for a in selection['efficiency']:
            x=cfg['budgets'];v=[efficient[n][a][k] for n in x]
            axes[ai].errorbar(x,[r['mean'] for r in v],[r['subset_sd'] for r in v],marker='o',capsize=3,label=a)
            axes[ai].set(xscale='log',xlabel='Task-fit images (half real)',ylabel='Macro F1',title=k.title())
            axes[ai].set_xticks(x,[str(n) for n in x])
    axes[0].legend()
    figure.savefig(R/'figures/efficiency.png',dpi=160)
    plt.close(figure)
    figure,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    axes[0].plot([0,1],[0,1],':',color='gray')
    for a in lock['diagnostics_models']:
        v=diagnostics[f'{a}/ensemble']['scaled']
        axes[0].plot([b['score'] for b in v['bins']],[b['observed'] for b in v['bins']],'o-',label=a)
        axes[1].plot(np.arange(1,2001)/2000,v['risk'],label=a)
    axes[0].set(xlabel='Mean confidence',ylabel='Observed nominal agreement')
    axes[1].set(xlabel='Retrospective coverage',ylabel='Nominal classification risk')
    axes[0].legend()
    figure.savefig(R/'figures/reliability.png',dpi=160)
    print('Reproducible paired statistics and reliability metrics complete')

if __name__=='__main__':main()
