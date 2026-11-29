"""Analyze held render interventions and calibration-locked classifier reliability."""
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax, rel_entr
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train import R,W,CFG,LABELS,table,dump,csvwrite
from lock import load

def open_logits(tag,cohort):
    rows=table(R/'results'/f'{tag}_{cohort}.csv')
    z=np.array([[float(r[k]) for k in LABELS] for r in rows])
    return rows,z

def yfit(rows):
    return np.array([LABELS.index(r['label']) for r in rows])

def temp(z,y):
    trial=minimize_scalar(lambda v:-np.log(softmax(z/np.exp(v),axis=1)[np.arange(len(y)),y].clip(1e-15)).mean(),
                          bounds=(-3,3),method='bounded')
    assert trial.success
    return float(np.exp(trial.x))

def reliability(p,y):
    pred=p.argmax(1)
    confidence=p.max(1)
    correct=pred==y
    group=np.minimum((10*confidence).astype(int),9)
    bins=[dict(n=int((group==i).sum()),score=float(confidence[group==i].mean()),observed=float(correct[group==i].mean()))
          for i in range(10) if (group==i).any()]
    index=np.argsort(-confidence,kind='stable')
    curve=(np.cumsum(~correct[index])/np.arange(1,len(y)+1)).tolist()
    return dict(nll=float(-np.log(p[np.arange(len(p)),y].clip(1e-15)).mean()),
                brier=float(((p-np.eye(3)[y])**2).sum(1).mean()),accuracy=float(correct.mean()),
                ece=sum(r['n']*abs(r['score']-r['observed']) for r in bins)/len(y),
                bins=bins,aurc=float(np.mean(curve)),curve=curve)

def decision(pc,p,rows):
    y=yfit(rows)
    patterns=np.array([r['pattern'] for r in rows])
    pred=p.argmax(1)
    out={}
    for q in (.5,.7,.8,.9,.95,1.0):
        threshold=float(np.sort(pc.max(1))[-int(np.ceil(q*len(pc)))]) if q<1.0 else 0.
        active=p.max(1)>=threshold
        out[str(q)]=dict(cutoff=threshold,coverage=float(active.mean()),acted_error=float((y[active]!=pred[active]).mean()),
                         defect_accept=float((active[y!=0]&(pred[y!=0]==0)).mean()),
                         good_flag=float((active[y==0]&(pred[y==0]!=0)).mean()),
                         referral_by_class={k:float((~active[y==i]).mean()) for i,k in enumerate(LABELS)},
                         referral_by_pattern={k:float((~active[patterns==k]).mean()) for k in ('line','infill')})
    return out

def sim_result(model,seed,p,config,ratios):
    idx=defaultdict(dict)
    for i,r in enumerate(config):
        idx[r['geometry_id']][r['appearance_id']]=i
    assert len(idx)==107 and all(set(v)=={'base','held_palette','zoom'} for v in idx.values())
    pairs=[]
    for key,g in idx.items():
        bi=g['base']
        base=config[bi]
        for view in ('held_palette','zoom'):
            i=g[view]
            assert config[i]['nominal_class']==base['nominal_class'] and config[i]['bake_id']==base['bake_id']
            a,b=p[bi],p[i]
            m=(a+b)/2
            y=LABELS.index(base['nominal_class'])
            pairs.append(dict(model=model,seed=seed,geometry=key,bake=base['bake_id'],trajectory=base['trajectory'],
               pattern=base['pattern'],intervention=view,baseline_agree=int(a.argmax()==y),view_agree=int(b.argmax()==y),
               flip=int(a.argmax()!=b.argmax()),js=float((rel_entr(a,m).sum()+rel_entr(b,m).sum())/2),
               confidence_delta=float(b.max()-a.max())))
    measured=[(k,g['base'],g['zoom']) for k,g in idx.items() if k in ratios]
    assert len(measured)==56
    w=np.array([ratios[k]['base_width_over_bore'] for k,_,_ in measured])
    ww=np.array([ratios[k]['zoom_width_over_bore']-ratios[k]['base_width_over_bore'] for k,_,_ in measured])
    expectation=lambda a:a[2]-a[1]
    b=np.array([expectation(p[i]) for _,i,_ in measured])
    d=np.array([expectation(p[j])-expectation(p[i]) for _,i,j in measured])
    summary=dict(n=len(w),bakes=len({config[i]['bake_id'] for _,i,_ in measured}),
                 spearman_base_ratio_and_ordinal_score=float(spearmanr(w,b).statistic),
                 spearman_zoom_ratio_delta_and_ordinal_delta=float(spearmanr(ww,d).statistic))
    return pairs,summary

def main():
    selection=load(R/'configs/selection.json')
    sim=load(R/'manifests/simulation_roster.json')
    ratios={r['geometry']:r for r in load(R/'manifests/simulation_measurements.json')}
    report={}
    interventions=[]
    geometry=[]
    for model in selection['selected_models']:
        ensemble=[[],[],[],[]]
        for seed in CFG['primary_seed']:
            tag=f'{model}_82001_2000_{seed}'
            cal,c=open_logits(tag,'calibration')
            evals,z=open_logits(tag,'evaluation')
            simulations,l=open_logits(tag,'simulation')
            assert [r['image_id'] for r in simulations]==[r['image_id'] for r in sim]
            c_y=yfit(cal)
            y=yfit(evals)
            t=temp(c,c_y)
            raw=softmax(z,axis=1)
            scaled=softmax(z/t,axis=1)
            pc=softmax(c,axis=1)
            pct=softmax(c/t,axis=1)
            record=dict(temperature=t,raw=reliability(raw,y),scaled=reliability(scaled,y),
                        raw_policy=decision(pc,raw,evals),scaled_policy=decision(pct,scaled,evals))
            report[f'{model}/{seed}']=record
            for scores,v in zip(ensemble,(pc,raw,pct,scaled),strict=True):scores.append(v)
            d,e=sim_result(model,seed,softmax(l,axis=1),sim,ratios)
            interventions.extend(d)
            geometry.append(dict(model=model,seed=seed,**e))
        ec,ez,ect,ezt=[np.mean(v,axis=0) for v in ensemble]
        report[f'{model}/ensemble']=dict(raw=reliability(ez,y),scaled=reliability(ezt,y),
                             raw_policy=decision(ec,ez,evals),scaled_policy=decision(ect,ezt,evals))
    csvwrite(R/'results/simulator_interventions.csv',interventions)
    csvwrite(R/'results/simulator_geometry.csv',geometry)
    groups=defaultdict(list)
    baked=defaultdict(list)
    for r in interventions:
        groups[r['model'],r['pattern'],r['intervention']].append(r)
        baked[r['model'],r['seed'],r['bake'],r['trajectory'],r['pattern'],r['intervention']].append(r)
    def stats(v):
        return {k:float(np.mean([r[k] for r in v])) for k in ('baseline_agree','view_agree','flip','js','confidence_delta')}
    dump(R/'results/diagnostics.json',dict(reliability=report,geometry=geometry,
          simulation=[dict(model=m,pattern=p,intervention=i,n=len(v),**stats(v)) for (m,p,i),v in groups.items()]))
    csvwrite(R/'results/simulator_bake_summary.csv',[dict(model=m,seed=s,bake=b,trajectory=t,pattern=p,
             intervention=i,n=len(v),**stats(v)) for (m,s,b,t,p,i),v in baked.items()])
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    axes[0].plot([0,1],[0,1],':',color='gray')
    for name in selection['selected_models']:
        v=report[f'{name}/ensemble']
        for treatment,sty in [('raw','--'),('scaled','-')]:
            k=v[treatment]
            l=f'{name} {treatment}'
            axes[0].plot([w['score'] for w in k['bins']],[w['observed'] for w in k['bins']],sty,marker='.',label=l)
            axes[1].plot(np.arange(1,2001)/2000,k['curve'],sty,label=l)
    axes[0].set(xlabel='Mean confidence',ylabel='Observed nominal agreement')
    axes[1].set(xlabel='Retrospective coverage',ylabel='Risk among acted images')
    axes[0].legend(fontsize=7)
    fig.savefig(R/'figures/reliability_and_risk.png',dpi=160)
    print('Held simulation and locked reliability completed')

if __name__=='__main__':
    main()
