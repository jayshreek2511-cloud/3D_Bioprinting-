"""Calibrate and evaluate compatible saved predictions and three reference seeds."""
import json
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from infer import R, CLASSES, frozen_source, table

TARGETS = (.5,.7,.8,.9,.95)
BINS = np.linspace(0,1,11)

def read_logits(path, ids):
    rows = {r['image_id']:r for r in table(path) if r['image_id'] in ids}
    assert set(rows)==set(ids)
    return np.array([[float(rows[i][k]) for k in CLASSES] for i in ids])

def temperature(z, y):
    result = minimize_scalar(lambda x: -np.log(softmax(z/np.exp(x),axis=1)[np.arange(len(y)),y]).mean(),
                             bounds=(-3,3),method='bounded')
    assert result.success
    return float(np.exp(result.x))

def rates(y, p):
    pred = p.argmax(1)
    return dict(n=len(y),accuracy=accuracy_score(y,pred),
                macro_f1=f1_score(y,pred,average='macro',labels=[0,1,2],zero_division=0),
                nll=float(-np.log(p[np.arange(len(y)),y].clip(1e-15)).mean()),
                brier=float(np.square(p-np.eye(3)[y]).sum(axis=1).mean()))

def reliability(p, y):
    buckets = np.searchsorted(BINS[1:-1],p,side='right')
    rows = [dict(bin=i,n=int((buckets==i).sum()),predicted=float(p[buckets==i].mean()),
                 observed=float(y[buckets==i].mean())) for i in range(10) if np.any(buckets==i)]
    return dict(ece=sum(r['n']*abs(r['predicted']-r['observed']) for r in rows)/len(y), bins=rows)

def score(p, kind):
    if kind=='entropy':
        return -(p*np.log(p.clip(1e-15))).sum(axis=1)
    if kind=='margin':
        ranked=np.sort(p,axis=1)
        return 1-(ranked[:,-1]-ranked[:,-2])
    return 1-p.max(1)

def curve(error, uncertainty):
    order=np.argsort(uncertainty,kind='stable')
    ranks=np.arange(1,len(error)+1)
    return ranks/len(error), np.cumsum(error[order])/ranks

def evaluate(y, p, u):
    error=(p.argmax(1)!=y)
    x, risk=curve(error,u)
    return dict(**rates(y,p),top=reliability(p.max(1),~error),
                confidence_quantiles={k:np.quantile(p[mask].max(1),[.1,.5,.9]).tolist()
                                      for k,mask in [('correct',~error),('incorrect',error)]},
                classwise={k:reliability(p[:,i],y==i) for i,k in enumerate(CLASSES)},
                error_auroc=float(roc_auc_score(error,u)),error_ap=float(average_precision_score(error,u)),
                aurc=float(risk.mean()),curve={'coverage':x.tolist(),'risk':risk.tolist()})

def binary_actions(p, uncertainty, cutoff):
    return np.where(uncertainty<=cutoff,(p.argmax(1)!=0).astype(int),-1)

def asym(p, good, defect):
    return np.where(p[:,0]>=good,0,np.where(p[:,0]<=defect,1,-1))

def observations(y, p, actions, pattern):
    acted=actions>=0
    is_defect=(y!=0)
    referral=~acted
    subtype=np.where(actions==0,0,p[:,1:].argmax(1)+1)
    return dict(coverage=float(acted.mean()),referred=float(referral.mean()),
                acted_binary_error=float((actions[acted]!=is_defect[acted]).mean()) if acted.any() else None,
                acted_multiclass_error=float((subtype[acted]!=y[acted]).mean()) if acted.any() else None,
                defective_accepted=float((actions[is_defect]==0).mean()),
                good_flagged=float((actions[~is_defect]==1).mean()),
                class_coverage={k:float(acted[y==i].mean()) for i,k in enumerate(CLASSES)},
                pattern_coverage={k:float(acted[pattern==k].mean()) for k in sorted(set(pattern))},
                pattern_acted_risk={k:float((subtype[acted & (pattern==k)]!=y[acted & (pattern==k)]).mean())
                                    if (acted & (pattern==k)).any() else None for k in sorted(set(pattern))})

def fit_asymmetric(p,y,target):
    values=p[:,0]
    best=None
    ordered=np.unique(np.r_[0.,1.,values])
    good=(values>=ordered[:,None])
    defect=(values<=ordered[:,None])
    gc=good.sum(1)
    dc=defect.sum(1)
    costs_good=(good & (y!=0)).sum(1)*5
    costs_defect=(defect & (y==0)).sum(1)
    counts=gc[:,None]+dc
    cost=(costs_good[:,None]+costs_defect)/len(y)
    finite=(ordered[:,None]>ordered)&(counts>=np.ceil(target*len(y)))
    # Target coverage takes precedence. Among equal deviations minimize illustrative error cost.
    for i,j in zip(*np.where(finite & (counts==counts[finite].min()))):
        key=(cost[i,j], i, j)
        if best is None or key<best: best=key
    return float(ordered[best[1]]),float(ordered[best[2]])

def decision(yc,ye,pc,pe,patterns,cal_patterns):
    result={}
    for tgt in TARGETS:
        cutoff=np.sort(score(pc,'max'))[int(np.ceil(tgt*len(pc)))-1]
        good,defect=fit_asymmetric(pc,yc,tgt)
        pattern_cut=np.array([np.sort(score(pc[cal_patterns==k],'max'))[
            int(np.ceil(tgt*(cal_patterns==k).sum()))-1] for k in patterns])
        result[str(tgt)]={
          'confidence':dict(cutoff=float(cutoff),**observations(ye,pe,binary_actions(pe,score(pe,'max'),cutoff),patterns)),
          'asymmetric':dict(good=good,defect=defect,**observations(ye,pe,asym(pe,good,defect),patterns)),
          'pattern_threshold':{**observations(ye,pe,binary_actions(pe,score(pe,'max'),pattern_cut),patterns),
                               'cutoffs':{k:float(pattern_cut[patterns==k][0]) for k in sorted(set(patterns))}}}
    cutoffs=np.unique(np.r_[0.,pc[:,0],1.])
    cost=[5*((pc[:,0]>=c)&(yc!=0)).sum()+((pc[:,0]<c)&(yc==0)).sum() for c in cutoffs]
    cutoff=cutoffs[np.argmin(cost)]
    result['binary_no_referral']=dict(cutoff=float(cutoff),**observations(ye,pe,(pe[:,0]<cutoff).astype(int),patterns))
    result['argmax_no_referral']=observations(ye,pe,(pe.argmax(1)!=0).astype(int),patterns)
    return result

def main():
    rows=table(frozen_source('manifests/frozen_real_risk.csv'))
    ids=[r['image_id'] for r in rows]
    y=np.array([CLASSES.index(r['extrusion_class']) for r in rows])
    pattern=np.array([r['pattern'] for r in rows])
    cal=np.array([r['partition']=='calibration' for r in rows])
    z=np.stack([read_logits(R/'results'/f'B06_{s}_logits.csv',ids) for s in (42,43,44)])
    member=softmax(z,axis=2)
    ref=z[0]
    frozen=softmax(ref,axis=1)
    temp=temperature(ref[cal],y[cal])
    pooled=softmax(ref/temp,axis=1)
    ensemble=member.mean(axis=0)
    temps={k:temperature(ref[cal & (pattern==k)],y[cal & (pattern==k)]) for k in ('line','infill')}
    partitioned=softmax(ref/np.array([temps[k] for k in pattern])[:,None],axis=1)
    disagreement=np.mean(np.sum(member*np.log(member.clip(1e-15)/ensemble),axis=2),axis=0)
    methods={'C01_max':(frozen,score(frozen,'max')),'C02_entropy':(frozen,score(frozen,'entropy')),
             'C03_margin':(frozen,score(frozen,'margin')),'C04_temperature':(pooled,score(pooled,'max')),
             'C05_ensemble':(ensemble,score(ensemble,'max')),
             'ensemble_disagreement':(ensemble,disagreement),'pattern_temperature':(partitioned,score(partitioned,'max'))}
    out={'temperature':temp,'pattern_temperatures':temps,'models':{},'decisions':{}}
    for name,(p,u) in methods.items():
        out['models'][name]={}
        for group in ('all','line','infill'):
            mask=~cal if group=='all' else ~cal & (pattern==group)
            out['models'][name][group]=evaluate(y[mask],p[mask],u[mask])
    out['each_seed']={str(seed):{k:evaluate(y[mask],p[mask],score(p[mask],'max'))
                    for k,mask in [('all',~cal),('line',~cal & (pattern=='line')),('infill',~cal & (pattern=='infill'))]}
                    for seed,p in zip((42,43,44),member)}
    out['decisions']=decision(y[cal],y[~cal],pooled[cal],pooled[~cal],pattern[~cal],pattern[cal])
    out['decisions_raw']=decision(y[cal],y[~cal],frozen[cal],frozen[~cal],pattern[~cal],pattern[cal])
    out['matched_phase5_targets']={}
    prior=json.loads(frozen_source('results/risk_results.json').read_text())
    for q in (.05,.10,.20):
        points=[]
        for prob in member:
            cutoff=np.quantile(prob[cal & (y==0),0],q,method='lower')
            points.append(observations(y[~cal],prob[~cal],(prob[~cal,0]<cutoff).astype(int),pattern[~cal]))
        baseline=[point['evaluation'] for run in prior if run['code']=='D05'
                  for point in run['fr_targets'] if point['target']==q]
        out['matched_phase5_targets'][str(q)]=dict(
            strong_false_accept=[p['defective_accepted'] for p in points],
            strong_false_reject=[p['good_flagged'] for p in points],low_data_D05=baseline)
    (R/'results/reliability.json').write_text(json.dumps(out,indent=2))
    fig, axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,group in zip(axes,('all','line','infill')):
        ax.plot([0,1],[0,1],':',color='black')
        for name in ('C01_max','C04_temperature','C05_ensemble','pattern_temperature'):
            r=out['models'][name][group]['top']['bins']
            ax.plot([v['predicted'] for v in r],[v['observed'] for v in r],'o-',label=name)
        ax.set(title=group,xlabel='Mean confidence',ylabel='Observed agreement',xlim=(.25,1.02),ylim=(0,1.02))
    axes[0].legend(fontsize=7)
    fig.savefig(R/'figures/reliability.png',dpi=150)
    plt.close(fig)
    fig, axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained',sharey=True)
    for ax,group in zip(axes,('all','line','infill')):
        for name in ('C01_max','C02_entropy','C03_margin','C04_temperature','C05_ensemble'):
            points=out['models'][name][group]['curve']
            ax.plot(points['coverage'],points['risk'],label=name)
        ax.set(title=group,xlabel='Coverage',ylabel='Nominal-label error')
    axes[0].legend(fontsize=7)
    fig.savefig(R/'figures/risk_coverage.png',dpi=150)
    print('Reliability and decision thresholds complete')

if __name__=='__main__':
    main()
